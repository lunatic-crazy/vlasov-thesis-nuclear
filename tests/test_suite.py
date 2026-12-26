"""Standalone unit and integration test suite for the Classical 1D1V Vlasov-Poisson Solver."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
from numba import set_num_threads

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import ClassicalConfig, ClassicalVPSolver, run_classical
from src.benchmarks import (
    analyze_plasma_echo,
    analyze_vortex_merging,
    compare_classical_trajectories,
    fit_traveling_mode,
    multi_maxwellian_dielectric,
    penrose_stability_analysis,
    solve_kinetic_dispersion,
)
from src.splitting import (
    SPLITTING_SCHEMES,
    apply_echo_second_pulse,
    build_fv_initial_condition,
    extract_fourier_mode,
    get_splitting,
    poisson_residual_rms,
    run_aba_step,
    solve_poisson_rfft,
)
from src.transport import (
    advect_v_inplace,
    advect_x_inplace,
    advect_x_with_current,
    fast_diagnostics_kernel,
    high_order_fv_diagnostics,
    translate_1d,
)


class TransportTests(unittest.TestCase):
    def test_exact_discrete_continuity_with_current(self):
        rng = np.random.default_rng(99)
        nx, nv = 64, 128
        dx, dv = 0.2, 0.15
        f = rng.lognormal(-2.0, 1.0, (nx, nv))
        shifts_v = rng.uniform(-150.0, 150.0, nv)
        dst = np.empty_like(f)
        j_int = advect_x_with_current(f, dst, shifts_v, dv, dx, scheme="mp7")
        n_old = np.sum(f, axis=1) * dv
        n_new = np.sum(dst, axis=1) * dv
        div_j = (j_int - np.roll(j_int, 1)) / dx
        np.testing.assert_allclose(n_new - n_old, -div_j, rtol=1e-13, atol=1e-13)

    def test_smooth_convergence_orders_weno5_and_mp7(self):
        for scheme, min_order in (("weno5", 4.8), ("mp7", 6.5)):
            errors = []
            for n in (17, 33, 65, 129):
                dx = 2.0 * np.pi / n
                x = np.arange(n) * dx
                q = (1.0 + 0.3 * (np.cos(x - 0.5 * dx) - np.cos(x + 0.5 * dx)) / dx)[None, :]
                out = translate_1d(q, np.array([0.37]), periodic=True, scheme=scheme)
                xs = x + 0.37 * dx
                exact = 1.0 + 0.3 * (np.cos(xs - 0.5 * dx) - np.cos(xs + 0.5 * dx)) / dx
                errors.append(float(np.linalg.norm(out[0] - exact) / np.sqrt(n)))
            orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
            self.assertTrue(np.all(orders > min_order), (scheme, errors, orders))

    def test_composite_discontinuous_advection_nonoscillatory_and_positive(self):
        n = 200
        x = np.linspace(0.0, 1.0, n, endpoint=False)
        q0 = np.full(n, 0.1)
        q0[(x >= 0.1) & (x < 0.3)] = 1.1
        q0 += np.maximum(1.0 - np.abs(x - 0.5) / 0.1, 0.0)
        q0 += np.exp(-((x - 0.8) / 0.04) ** 2)
        q0 = q0[None, :]
        shift = np.array([2.0 / 3.0])
        results = {}
        for scheme in ("bernstein6", "weno5", "mp7"):
            q = q0.copy()
            for _ in range(600):
                q = translate_1d(q, shift, periodic=True, scheme=scheme)
            self.assertGreaterEqual(float(q.min()), 0.0)
            np.testing.assert_allclose(q.sum(), q0.sum(), rtol=1e-13, atol=1e-13)
            results[scheme] = q[0]
        tv_b6 = float(np.sum(np.abs(np.diff(results["bernstein6"], append=results["bernstein6"][0]))))
        tv_mp7 = float(np.sum(np.abs(np.diff(results["mp7"], append=results["mp7"][0]))))
        tv_w5 = float(np.sum(np.abs(np.diff(results["weno5"], append=results["weno5"][0]))))
        self.assertLess(tv_mp7, tv_b6)
        self.assertLess(tv_w5, tv_b6)


class SplittingAndPoissonTests(unittest.TestCase):
    def test_splitting_symmetry_and_pendulum_orders(self):
        for name in SPLITTING_SCHEMES:
            a, b = get_splitting(name)
            self.assertEqual(len(a), len(b) + 1)
            self.assertAlmostEqual(sum(a), 1.0, delta=1e-14)
            self.assertAlmostEqual(sum(b), 1.0, delta=1e-14)
            np.testing.assert_allclose(a, a[::-1], atol=1e-15, rtol=0)
            np.testing.assert_allclose(b, b[::-1], atol=1e-15, rtol=0)

        def integrate(scheme, dt, T=1.0):
            n = int(round(T / dt))
            state = [1.1, 0.7]
            for _ in range(n):
                run_aba_step(
                    scheme,
                    dt,
                    lambda h: state.__setitem__(0, state[0] + h * state[1]),
                    lambda: np.array([-np.sin(state[0])]),
                    lambda fld, h: state.__setitem__(1, state[1] + h * fld[0]),
                )
            return np.array(state)

        ref = integrate("rkn6", 0.005, 1.0)
        for scheme, expected_order, dts in (
            ("strang2", 2.0, (0.1, 0.05, 0.025)),
            ("yoshida4", 4.0, (0.1, 0.05, 0.025)),
            ("rkn4", 4.0, (0.1, 0.05, 0.025)),
            ("rkn6", 6.0, (0.2, 0.1, 0.05)),
        ):
            errs = [float(np.linalg.norm(integrate(scheme, dt, 1.0) - ref)) for dt in dts]
            orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
            self.assertTrue(np.all(np.abs(orders - expected_order) < 0.25), (scheme, errs, orders))

    def test_solve_poisson_rfft_odd_and_even_grids(self):
        k, alpha = 0.5, 0.02
        for mode in (1, 2):
            L = 2.0 * np.pi * mode / k
            for nx in (32, 33, 64, 65, 128, 256):
                x = np.arange(nx) * (L / nx)
                density = 1.0 + alpha * np.cos(k * x + 0.3)
                field = solve_poisson_rfft(density, L)
                np.testing.assert_allclose(field, -(alpha / k) * np.sin(k * x + 0.3), atol=2e-14, rtol=0)
                self.assertLess(poisson_residual_rms(field, density, L), 2e-14)
                self.assertAlmostEqual(abs(extract_fourier_mode(field, mode)), alpha / (2.0 * k), delta=2e-15)
        with self.assertRaises(RuntimeError):
            solve_poisson_rfft(np.full(64, 1.001), 4.0 * np.pi)


class KineticTheoryAndSolverTests(unittest.TestCase):
    def test_dispersion_roots_and_penrose_cutoffs(self):
        comps_m = ((1.0, 0.0, 1.0),)
        w = solve_kinetic_dispersion(0.5, comps_m)
        self.assertLess(abs(w - (1.4156618886 - 0.1533594669j)), 2e-6)
        comps_ts = ((0.5, -2.0, 0.5), (0.5, 2.0, 0.5))
        pen = penrose_stability_analysis(comps_ts)
        self.assertAlmostEqual(pen["k_cutoff"], 0.5713, delta=6e-5)
        self.assertLess(abs(solve_kinetic_dispersion(0.3, comps_ts) - 0.3199905884j), 2e-6)

    def test_coupled_physics_and_ampere_consistency(self):
        cfg = ClassicalConfig(
            case="weak_landau",
            nx=64,
            nv=256,
            vmax=8.0,
            alpha=0.01,
            k=0.5,
            dt=0.05,
            t_end=4.0,
            save_dt=4.0,
            remap_scheme="mp7",
            splitting="rkn4",
            track_ampere=True,
            high_order_moments=True,
        )
        _, f, h, _, _ = run_classical(cfg, keep_snapshots=False)
        self.assertGreaterEqual(float(h["min_f"].min()), 0.0)
        self.assertLess(float(np.max(h["ampere_poisson_rms_diff"])), 5e-5)
        self.assertLess(float(np.max(np.abs(h["mass"] / h["mass"][0] - 1.0))), 1e-13)


if __name__ == "__main__":
    set_num_threads(4)
    unittest.main(verbosity=2)

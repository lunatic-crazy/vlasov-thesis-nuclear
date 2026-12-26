"""Classical kinetic plasma theory, dispersion/Penrose solvers, and benchmark analyzers."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares, root
from scipy.signal import find_peaks
from scipy.special import wofz


def _zfun(z: complex | np.ndarray) -> complex | np.ndarray:
    with np.errstate(invalid="ignore", over="ignore"):
        return 1j * np.sqrt(np.pi) * wofz(z)


def multi_maxwellian_dielectric(
    k: float,
    omega: complex,
    components: Sequence[tuple[float, float, float]],
) -> complex:
    """Kinetic dielectric eps(k, omega) for sum_s w_s * M_{sigma_s}(v - v0_s)."""
    total = 1.0 + 0.0j
    inv_sqrt2_k = 1.0 / (np.sqrt(2.0) * k)
    with np.errstate(invalid="ignore", over="ignore"):
        for weight, v0, sigma in components:
            z = (omega - k * v0) * inv_sqrt2_k / sigma
            total += (weight / (k * k * sigma * sigma)) * (1.0 + z * _zfun(z))
    return complex(total)


def solve_kinetic_dispersion(
    k: float,
    components: Sequence[tuple[float, float, float]],
    guess: complex | None = None,
) -> complex:
    """Find the dominant kinetic dispersion root (fastest-growing or least-damped)."""
    if not np.isfinite(k) or k <= 0.0:
        raise ValueError("k must be finite and positive")

    def eq(xy):
        if abs(xy[1]) > 25.0 or abs(xy[0]) > 100.0:
            return [1e6, 1e6]
        val = multi_maxwellian_dielectric(k, complex(xy[0], xy[1]), components)
        if not (np.isfinite(val.real) and np.isfinite(val.imag)):
            return [1e6, 1e6]
        return [val.real, val.imag]

    if guess is not None:
        sol = root(eq, [guess.real, guess.imag], tol=1e-13)
        w = complex(sol.x[0], sol.x[1])
        if sol.success and abs(multi_maxwellian_dielectric(k, w, components)) < 1e-10:
            return w
        raise RuntimeError(f"dispersion root did not converge from guess={guess}")

    guesses: list[tuple[float, float]] = []
    if len(components) == 1 and abs(components[0][1]) < 1e-12:
        sig = components[0][2]
        guesses.extend(
            [
                (np.sqrt(1.0 + 3.0 * (k * sig) ** 2), -0.05),
                (np.sqrt(1.0 + 3.0 * (k * sig) ** 2), -0.15),
                (1.0 + 1.2 * k * sig, -0.35),
                (1.0 + 1.0 * k * sig, -0.6),
            ]
        )
    else:
        guesses.extend([(0.0, 0.35), (0.0, 0.15), (0.0, 0.03), (0.0, 0.005), (0.0, 0.001)])
        for _, v0, sig in components:
            guesses.append((k * v0, 0.25))
            guesses.append((k * v0, 0.05))
            guesses.append((k * v0 - 0.3 * k * sig, 0.15))
            guesses.append((k * v0 + 0.3 * k * sig, 0.15))
            guesses.append((np.sqrt(1.0 + 3.0 * k * k), -0.05))

    roots: list[complex] = []
    for gr, gi in guesses:
        sol = root(eq, [gr, gi], tol=1e-13)
        if not sol.success:
            continue
        w = complex(sol.x[0], sol.x[1])
        if w.real < -1e-6:
            continue
        if abs(multi_maxwellian_dielectric(k, w, components)) < 1e-10:
            if not any(abs(w - prev) < 1e-6 for prev in roots):
                roots.append(w)

    if not roots:
        raise RuntimeError(f"no kinetic dispersion root found for k={k}")
    # Return root with largest imaginary part (fastest growing or least damped)
    return max(roots, key=lambda r: r.imag)


def _eval_f0_and_derivs(v: float | np.ndarray, components: Sequence[tuple[float, float, float]]):
    f0 = np.zeros_like(v, dtype=np.float64)
    df0 = np.zeros_like(v, dtype=np.float64)
    d2f0 = np.zeros_like(v, dtype=np.float64)
    for weight, v0, sigma in components:
        z = (v - v0) / sigma
        g = weight * np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * sigma)
        f0 += g
        df0 += g * (-z / sigma)
        d2f0 += g * ((z * z - 1.0) / (sigma * sigma))
    return f0, df0, d2f0


def penrose_stability_analysis(
    components: Sequence[tuple[float, float, float]],
    v_bounds: tuple[float, float] = (-14.0, 14.0),
) -> dict:
    """Evaluate Penrose criterion K = int (f0(v) - f0(v_m))/(v - v_m)^2 dv at local minima."""
    v_grid = np.linspace(v_bounds[0], v_bounds[1], 4001)
    _, df_grid, _ = _eval_f0_and_derivs(v_grid, components)
    minima_results = []
    for idx in range(len(v_grid) - 1):
        # Local minimum: f0' crosses from nonpositive to positive
        if df_grid[idx] <= 0.0 and df_grid[idx + 1] > 0.0:
            vm = float(brentq(lambda x: _eval_f0_and_derivs(x, components)[1], v_grid[idx], v_grid[idx + 1], xtol=1e-13))
            if any(abs(vm - prev["v_min"]) < 1e-8 for prev in minima_results):
                continue
            fm, _, d2fm = _eval_f0_and_derivs(vm, components)
            if d2fm <= 0.0:
                continue
            eps = 1e-4

            def integrand(v_val):
                if abs(v_val - vm) < eps:
                    return 0.5 * d2fm
                fv, _, _ = _eval_f0_and_derivs(v_val, components)
                return (fv - fm) / ((v_val - vm) ** 2)

            k_left, _ = quad(integrand, v_bounds[0], vm - eps, limit=200, epsabs=1e-12, epsrel=1e-11)
            k_mid = 2.0 * eps * 0.5 * d2fm
            k_right, _ = quad(integrand, vm + eps, v_bounds[1], limit=200, epsabs=1e-12, epsrel=1e-11)
            k_val = float(k_left + k_mid + k_right)
            minima_results.append(
                {
                    "v_min": vm,
                    "f0_min": float(fm),
                    "K": k_val,
                    "k_cutoff": float(np.sqrt(max(k_val, 0.0))),
                }
            )

    max_k = max((m["K"] for m in minima_results), default=0.0)
    return {
        "unstable": bool(max_k > 0.0),
        "k_cutoff": float(np.sqrt(max(max_k, 0.0))),
        "minima": minima_results,
    }


def fit_traveling_mode(
    t: np.ndarray,
    mode_complex: np.ndarray,
    start: float,
    end: float,
    *,
    standing_wave: bool = False,
) -> dict:
    """Fit complex Fourier mode E_hat_m(t) ~ exp(gamma*tau) * C * exp(-i*omega_r*tau).

    With standing_wave=True, fits (c_pos * exp(-i*omega_r*tau) + c_neg * exp(+i*omega_r*tau)) * exp(gamma*tau),
    appropriate when a real cosine IC excites a traveling unstable mode alongside a damped counter-wave.
    """
    t = np.asarray(t, dtype=np.float64)
    z = np.asarray(mode_complex, dtype=np.complex128)
    mask = (t >= start) & (t <= end) & (np.abs(z) > 0.0)
    if np.count_nonzero(mask) < 20:
        raise ValueError("fit_traveling_mode needs at least 20 nonzero samples inside [start, end]")
    tt = t[mask] - t[mask][0]
    zz = z[mask]
    scale = float(np.max(np.abs(zz)))
    zz_norm = zz / scale

    gamma0 = float(np.polyfit(tt, np.log(np.abs(zz_norm)), 1)[0])
    phases = np.unwrap(np.angle(zz_norm))
    omega0 = float(-np.polyfit(tt, phases, 1)[0])
    if omega0 < 0.0:
        omega0 = abs(omega0)

    if not standing_wave:
        c0 = zz_norm[0]

        def res_single(par):
            g, w, cr, ci = par
            pred = (cr + 1j * ci) * np.exp((g - 1j * w) * tt)
            diff = pred - zz_norm
            return np.concatenate([diff.real, diff.imag])

        ans = least_squares(res_single, [gamma0, omega0, c0.real, c0.imag], xtol=1e-12, ftol=1e-12, gtol=1e-12)
        if not ans.success:
            raise RuntimeError("traveling mode fit did not converge")
        return {
            "gamma": float(ans.x[0]),
            "omega": float(ans.x[1]),
            "start": float(t[mask][0]),
            "end": float(t[mask][-1]),
            "normalized_fit_rms": float(np.sqrt(np.mean(ans.fun ** 2))),
        }

    c_pos0 = zz_norm[0]

    def res_standing(par):
        g, w, pr, pi, nr, ni = par
        pred = np.exp(g * tt) * (
            (pr + 1j * pi) * np.exp(-1j * w * tt) + (nr + 1j * ni) * np.exp(1j * w * tt)
        )
        diff = pred - zz_norm
        return np.concatenate([diff.real, diff.imag])

    ans = least_squares(
        res_standing,
        [gamma0, omega0, c_pos0.real, c_pos0.imag, 0.0, 0.0],
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
        max_nfev=4000,
    )
    if not ans.success:
        raise RuntimeError("standing-traveling mode fit did not converge")
    return {
        "gamma": float(ans.x[0]),
        "omega": float(abs(ans.x[1])),
        "start": float(t[mask][0]),
        "end": float(t[mask][-1]),
        "normalized_fit_rms": float(np.sqrt(np.mean(ans.fun ** 2))),
    }


def analyze_plasma_echo(
    t: np.ndarray,
    e_hat_history: np.ndarray,
    *,
    m1: int,
    m2: int,
    tau: float,
    length: float,
    dv: float,
) -> dict:
    """Measure nonlinear spatial plasma echo at m_echo = |m2 - m1| and t_echo = k2/(k2-k1)*tau."""
    t = np.asarray(t, dtype=np.float64)
    e_hat = np.asarray(e_hat_history, dtype=np.complex128)
    m_echo = abs(m2 - m1)
    if m_echo == 0 or m2 <= m1:
        raise ValueError("plasma echo requires m2 > m1 >= 1")
    k1 = 2.0 * np.pi * m1 / length
    k2 = 2.0 * np.pi * m2 / length
    k_echo = 2.0 * np.pi * m_echo / length
    t_echo_theory = (k2 / (k2 - k1)) * tau
    t_rec_echo = 2.0 * np.pi / (k_echo * dv)
    t_rec_max = 2.0 * np.pi / (max(k1, k2) * dv)

    amp_echo = np.abs(e_hat[:, m_echo])
    search_end = min(float(t[-1]), 0.8 * t_rec_echo)
    window = (t >= tau + 1.5) & (t <= search_end)
    if np.count_nonzero(window) < 5:
        raise ValueError("time range too short to resolve echo window")

    idx_local = int(np.argmax(amp_echo[window]))
    t_win = t[window]
    a_win = amp_echo[window]
    t_echo_measured = float(t_win[idx_local])
    echo_peak = float(a_win[idx_local])

    pre_window = (t >= tau + 0.5) & (t <= 0.5 * (tau + t_echo_theory))
    pre_floor = float(np.median(amp_echo[pre_window])) if np.any(pre_window) else float(np.min(a_win))
    prominence = echo_peak / max(pre_floor, 1e-300)

    return {
        "m1": int(m1),
        "m2": int(m2),
        "m_echo": int(m_echo),
        "k1": float(k1),
        "k2": float(k2),
        "k_echo": float(k_echo),
        "tau": float(tau),
        "t_echo_theory": float(t_echo_theory),
        "t_echo_measured": t_echo_measured,
        "relative_timing_error": float(abs(t_echo_measured - t_echo_theory) / t_echo_theory),
        "echo_peak_amplitude": echo_peak,
        "pre_echo_floor": pre_floor,
        "prominence_ratio": float(prominence),
        "recurrence_time_echo_mode": float(t_rec_echo),
        "recurrence_time_max_mode": float(t_rec_max),
        "echo_before_recurrence": bool(t_echo_measured < 0.8 * t_rec_max),
    }


def analyze_vortex_merging(
    t: np.ndarray,
    e_hat_history: np.ndarray,
    *,
    primary_mode: int = 2,
    subharmonic_mode: int = 1,
) -> dict:
    """Track primary multi-hole saturation and subharmonic BGK vortex coalescence."""
    t = np.asarray(t, dtype=np.float64)
    e_hat = np.asarray(e_hat_history, dtype=np.complex128)
    amp_prim = np.abs(e_hat[:, primary_mode])
    amp_sub = np.abs(e_hat[:, subharmonic_mode])

    peaks_p, _ = find_peaks(amp_prim, prominence=0.05 * float(np.max(amp_prim)))
    first_sat_t = float(t[peaks_p[0]]) if len(peaks_p) else float(t[np.argmax(amp_prim)])
    first_sat_amp = float(amp_prim[peaks_p[0]]) if len(peaks_p) else float(np.max(amp_prim))

    crossover = np.where((t > first_sat_t) & (amp_sub > amp_prim))[0]
    crossover_t = float(t[crossover[0]]) if len(crossover) else None

    return {
        "primary_mode": int(primary_mode),
        "subharmonic_mode": int(subharmonic_mode),
        "primary_saturation_time": first_sat_t,
        "primary_saturation_amplitude": first_sat_amp,
        "subharmonic_peak_amplitude": float(np.max(amp_sub)),
        "subharmonic_peak_time": float(t[np.argmax(amp_sub)]),
        "subharmonic_crossover_time": crossover_t,
        "coalescence_observed": bool(crossover_t is not None or np.max(amp_sub) > 0.5 * first_sat_amp),
    }


def _fourier_resample_x(arr: np.ndarray, target_nx: int, axis: int) -> np.ndarray:
    """Exact periodic Fourier resampling along `axis` supporting both odd and even grid sizes."""
    src_nx = arr.shape[axis]
    if src_nx == target_nx:
        return arr
    arr_moved = np.moveaxis(arr, axis, 0)
    spec = np.fft.rfft(arr_moved, axis=0)
    out_spec = np.zeros((target_nx // 2 + 1,) + arr_moved.shape[1:], dtype=np.complex128)
    n_copy = min(src_nx // 2 + 1, target_nx // 2 + 1)
    out_spec[:n_copy] = spec[:n_copy] * (target_nx / src_nx)
    # Zero ambiguous Nyquist mode when resizing even grids
    if src_nx % 2 == 0 and target_nx > src_nx:
        out_spec[src_nx // 2] = 0.0
    if target_nx % 2 == 0 and target_nx < src_nx:
        out_spec[target_nx // 2] = 0.0
    out_moved = np.fft.irfft(out_spec, n=target_nx, axis=0)
    return np.moveaxis(out_moved, 0, axis)


def compare_classical_trajectories(
    candidate: dict,
    reference: dict,
    *,
    equilibrium_components: Sequence[tuple[float, float, float]],
    dt_cand: float,
    dt_ref: float,
    energy_tol: float = 1e-3,
    c2_tol: float = 1e-3,
) -> dict:
    """Compare candidate against finer reference using pure classical numerical criteria."""
    time_mask = np.rint(candidate["t"] / dt_ref).astype(int)
    am = candidate["mode_real"] + 1j * candidate["mode_imag"]
    bm = reference["mode_real"][time_mask] + 1j * reference["mode_imag"][time_mask]
    mode_rel_diff = float(np.max(np.abs(am - bm)) / max(float(np.max(np.abs(bm))), 1e-300))

    mapped_f = _fourier_resample_x(candidate["f"], reference["f"].shape[1], axis=1)
    mapped_f = CubicSpline(candidate["v"], mapped_f, axis=2, bc_type="natural", extrapolate=False)(reference["v"])
    outside = (reference["v"] < candidate["v"][0]) | (reference["v"] > candidate["v"][-1])
    mapped_f[..., outside] = 0.0

    ref_v = reference["v"]
    ref_w = reference["weights"]
    base_m = np.zeros_like(ref_v, dtype=np.float64)
    for weight, v0, sigma in equilibrium_components:
        z = (ref_v - v0) / sigma
        base_m += weight * np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * sigma)
    base_m /= np.dot(base_m, ref_w)

    init_pert_norm = float(np.sqrt(np.sum((reference["f"][0] - base_m) ** 2 * ref_w)))
    abs_diff = np.sqrt(np.sum((reference["f"] - mapped_f) ** 2 * ref_w, axis=(1, 2)))
    d0_series = abs_diff / max(init_pert_norm, 1e-300)
    inst_pert_norm = np.sqrt(np.sum((reference["f"] - base_m) ** 2 * ref_w, axis=(1, 2)))
    dg_series = abs_diff / np.maximum(inst_pert_norm, 1e-300)

    mapped_e = _fourier_resample_x(candidate["E"], reference["E"].shape[1], axis=1)
    e_rms_ref_max = float(np.max(np.sqrt(np.mean(reference["E"] ** 2, axis=1))))
    e_rms_diff = np.sqrt(np.mean((reference["E"] - mapped_e) ** 2, axis=1))
    field_rms_rel_diff = float(np.max(e_rms_diff) / max(e_rms_ref_max, 1e-300))

    prefix_checks = []
    for si, end_t in enumerate(candidate["snapshot_t"]):
        mask_c = candidate["t"] <= end_t + 1e-12
        mask_r = reference["t"] <= end_t + 1e-12

        def _max_drift(arr, mask):
            return float(np.max(np.abs(arr[mask] / arr[0] - 1.0)))

        invariants_ok = (
            _max_drift(candidate["mass"], mask_c) < 1e-7
            and _max_drift(reference["mass"], mask_r) < 1e-7
            and _max_drift(candidate["total_energy"], mask_c) < energy_tol
            and _max_drift(reference["total_energy"], mask_r) < energy_tol
            and _max_drift(candidate["c2"], mask_c) < c2_tol
            and _max_drift(reference["c2"], mask_r) < c2_tol
            and float(candidate["negative_mass_fraction"][mask_c].max()) < 1e-8
            and float(reference["negative_mass_fraction"][mask_r].max()) < 1e-8
            and float(candidate["tail_mass_fraction"][mask_c].max()) < 1e-7
            and float(reference["tail_mass_fraction"][mask_r].max()) < 1e-7
        )
        t_idx = np.rint(candidate["t"][mask_c] / dt_ref).astype(int)
        m_diff = float(
            np.max(np.abs(am[: len(t_idx)] - (reference["mode_real"][t_idx] + 1j * reference["mode_imag"][t_idx])))
            / max(float(np.max(np.abs(reference["mode_real"][t_idx] + 1j * reference["mode_imag"][t_idx]))), 1e-300)
        )
        e_norm = float(np.max(np.sqrt(np.mean(reference["E"][: si + 1] ** 2, axis=1))))
        e_diff = float(np.max(e_rms_diff[: si + 1]) / max(e_norm, 1e-300))
        field_ok = m_diff < 0.01 and e_diff < 0.01
        d0_ok = float(np.max(d0_series[: si + 1])) < 0.01
        dg_ok = float(np.max(dg_series[: si + 1])) < 0.01
        prefix_checks.append(
            {
                "t": float(end_t),
                "field_converged": bool(field_ok),
                "invariants_and_positivity_ok": bool(invariants_ok),
                "classical_strict_d0_converged": bool(field_ok and invariants_ok and d0_ok),
                "classical_relative_dg_converged": bool(field_ok and invariants_ok and dg_ok),
            }
        )

    return {
        "max_complex_mode_rel_diff": mode_rel_diff,
        "max_field_rms_rel_diff": field_rms_rel_diff,
        "initial_mapping_floor_d0": float(d0_series[0]),
        "snapshot_d0": d0_series.tolist(),
        "max_d0": float(np.max(d0_series)),
        "snapshot_dg": dg_series.tolist(),
        "max_dg": float(np.max(dg_series)),
        "prefix_checks": prefix_checks,
    }

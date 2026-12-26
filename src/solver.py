"""Unified high-order, positivity-preserving, zero-transpose classical 1D1V Vlasov-Poisson solver."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np

from .splitting import (
    SPLITTING_SCHEMES,
    apply_echo_second_pulse,
    build_fv_initial_condition,
    equilibrium_components,
    extract_fourier_mode,
    poisson_residual_rms,
    run_aba_step,
    solve_poisson_rfft,
    update_ampere_field,
)
from .transport import (
    SCHEMES,
    advect_v_inplace,
    advect_x_inplace,
    advect_x_with_current,
    fast_diagnostics_kernel,
    high_order_fv_diagnostics,
)

CLASSICAL_VERSION = "1.0.0"
CLASSICAL_CASES = (
    "equilibrium",
    "free_streaming",
    "weak_landau",
    "nonlinear_landau",
    "two_stream",
    "bump_on_tail",
    "vortex_merging",
    "plasma_echo",
)


def integer_ratio(a: float, b: float, label: str) -> int:
    ratio = a / b
    n = int(round(ratio))
    if n < 1 or not np.isclose(ratio, n, rtol=1e-11, atol=1e-11):
        raise ValueError(f"{label} must be a positive integer; got {ratio:g}")
    return n


@dataclass(frozen=True)
class ClassicalConfig:
    case: str = "nonlinear_landau"
    nx: int = 256
    nv: int = 2048
    k: float = 0.5
    mode: int = 1
    vmax: float = 9.0
    dt: float = 0.05
    t_end: float = 20.0
    save_dt: float = 1.0
    diag_dt: float | None = None
    alpha: float = 0.5
    phase: float = 0.0
    beam_speed: float = 2.0
    beam_sigma: float = 0.5
    bump_fraction: float = 0.1
    bump_speed: float = 4.5
    bump_sigma: float = 0.5
    subharmonic_alpha: float = 1e-4
    echo_m1: int = 1
    echo_m2: int = 3
    echo_tau: float = 10.0
    echo_alpha2: float = 0.002
    echo_phase2: float = 0.0
    remap_scheme: str = "mp7"
    splitting: str = "rkn4"
    high_order_moments: bool = True
    track_ampere: bool = False
    neutrality_tolerance: float = 5e-9

    @property
    def length(self) -> float:
        return 2.0 * np.pi * self.mode / self.k

    def validate(self) -> None:
        if self.case not in CLASSICAL_CASES:
            raise ValueError(f"case must be one of {CLASSICAL_CASES}")
        for name in ("nx", "nv", "mode", "echo_m1", "echo_m2"):
            val = getattr(self, name)
            if not isinstance(val, (int, np.integer)) or isinstance(val, bool):
                raise ValueError(f"{name} must be an integer")
        if self.nx < 8 or self.nv < 8:
            raise ValueError("nx and nv must be >= 8")
        if not 1 <= self.mode <= (self.nx - 1) // 2:
            raise ValueError("requested mode must be resolved on the spatial grid")
        for name in ("k", "vmax", "dt", "t_end", "save_dt", "beam_sigma", "bump_sigma", "neutrality_tolerance"):
            val = getattr(self, name)
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("alpha", "phase", "beam_speed", "bump_speed", "subharmonic_alpha", "echo_alpha2", "echo_phase2"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if abs(self.alpha) >= 1.0:
            raise ValueError("abs(alpha) must be < 1")
        if not 0.0 < self.bump_fraction < 1.0:
            raise ValueError("bump_fraction must be in (0, 1)")
        if self.remap_scheme not in SCHEMES:
            raise ValueError(f"remap_scheme must be one of {SCHEMES}")
        if self.splitting not in SPLITTING_SCHEMES:
            raise ValueError(f"splitting must be one of {tuple(SPLITTING_SCHEMES)}")
        integer_ratio(self.t_end, self.dt, "t_end / dt")
        integer_ratio(self.save_dt, self.dt, "save_dt / dt")
        if self.diag_dt is not None:
            integer_ratio(self.diag_dt, self.dt, "diag_dt / dt")
        if self.case == "plasma_echo":
            if self.echo_m2 <= self.echo_m1 or self.echo_m1 < 1:
                raise ValueError("plasma_echo requires echo_m2 > echo_m1 >= 1")
            if self.echo_m2 > (self.nx - 1) // 2:
                raise ValueError("echo_m2 exceeds spatial grid resolution")
            integer_ratio(self.echo_tau, self.dt, "echo_tau / dt")


class ClassicalVPSolver:
    """High-order, positivity-preserving, zero-transpose 1D1V Vlasov-Poisson solver."""

    def __init__(self, config: ClassicalConfig):
        config.validate()
        self.config = config
        self.dx = config.length / config.nx
        self.dv = 2.0 * config.vmax / config.nv
        self.x = np.arange(config.nx, dtype=np.float64) * self.dx
        self.v = -config.vmax + (np.arange(config.nv, dtype=np.float64) + 0.5) * self.dv
        self.wv = np.full(config.nv, self.dv, dtype=np.float64)
        self._strip = max(2, int(np.ceil(0.05 * config.nv)))
        self._buf_a = np.empty((config.nx, config.nv), dtype=np.float64)
        self._buf_b = np.empty((config.nx, config.nv), dtype=np.float64)
        self._f0_bar: np.ndarray | None = None

    def check_state(self, f: np.ndarray) -> None:
        if f.shape != (self.config.nx, self.config.nv):
            raise ValueError(f"f must have shape {(self.config.nx, self.config.nv)}")
        if not np.isrealobj(f) or not np.all(np.isfinite(f)):
            raise FloatingPointError("f must be real and finite")

    def integrate_v(self, f: np.ndarray) -> np.ndarray:
        return np.sum(f, axis=1) * self.dv

    def equilibrium_components(self) -> tuple[tuple[float, float, float], ...]:
        c = self.config
        return equilibrium_components(
            c.case,
            beam_speed=c.beam_speed,
            beam_sigma=c.beam_sigma,
            bump_fraction=c.bump_fraction,
            bump_speed=c.bump_speed,
            bump_sigma=c.bump_sigma,
        )

    def initial_condition(self) -> np.ndarray:
        c = self.config
        x, v, f0_bar, f_init = build_fv_initial_condition(
            c.nx,
            c.nv,
            c.length,
            c.vmax,
            case=c.case,
            k=c.k,
            mode=c.mode,
            alpha=c.alpha,
            phase=c.phase,
            beam_speed=c.beam_speed,
            beam_sigma=c.beam_sigma,
            bump_fraction=c.bump_fraction,
            bump_speed=c.bump_speed,
            bump_sigma=c.bump_sigma,
            subharmonic_alpha=c.subharmonic_alpha,
            echo_m1=c.echo_m1,
        )
        self.x = x
        self.v = v
        self._f0_bar = f0_bar
        return f_init

    def field(self, f: np.ndarray) -> np.ndarray:
        density = self.integrate_v(f)
        return solve_poisson_rfft(density, self.config.length, self.config.neutrality_tolerance)

    def x_advect(self, f: np.ndarray, duration: float) -> np.ndarray:
        dst = np.empty_like(f)
        shifts = -self.v * duration / self.dx
        advect_x_inplace(f, dst, shifts, scheme=self.config.remap_scheme)
        return dst

    def v_advect(self, f: np.ndarray, field: np.ndarray, duration: float) -> np.ndarray:
        if np.shape(field) != (self.config.nx,) or not np.all(np.isfinite(field)):
            raise ValueError("field must be a finite vector with shape (nx,)")
        dst = np.empty_like(f)
        shifts = field * duration / self.dv
        advect_v_inplace(f, dst, shifts, scheme=self.config.remap_scheme)
        return dst

    def step(self, f: np.ndarray, *, ampere_field: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        """Advance one full step using merged ABA symplectic splitting with ping-pong buffers."""
        self.check_state(f)
        np.copyto(self._buf_a, f)
        state = {"active": self._buf_a, "scratch": self._buf_b}
        e_amp = None if ampere_field is None else ampere_field.copy()

        def ax(duration: float) -> None:
            shifts = -self.v * duration / self.dx
            if e_amp is None:
                advect_x_inplace(state["active"], state["scratch"], shifts, scheme=self.config.remap_scheme)
            else:
                j_int = advect_x_with_current(
                    state["active"], state["scratch"], shifts, self.dv, self.dx, scheme=self.config.remap_scheme
                )
                e_amp[:] = update_ampere_field(e_amp, j_int)
            state["active"], state["scratch"] = state["scratch"], state["active"]

        def sf() -> np.ndarray:
            return self.field(state["active"])

        def av(field: np.ndarray, duration: float) -> None:
            shifts = field * duration / self.dv
            advect_v_inplace(state["active"], state["scratch"], shifts, scheme=self.config.remap_scheme)
            state["active"], state["scratch"] = state["scratch"], state["active"]

        run_aba_step(self.config.splitting, self.config.dt, ax, sf, av)
        return state["active"].copy(), e_amp

    def moments(self, f: np.ndarray) -> dict[str, np.ndarray]:
        if self.config.high_order_moments:
            ho = high_order_fv_diagnostics(f, np.zeros(self.config.nx, dtype=np.float64), self.v, self.dx, self.dv)
            return {"n": ho["n"], "u": ho["u"], "p": ho["p"], "q": ho["q"]}
        density = self.integrate_v(f)
        if np.any(density <= 0.0):
            raise FloatingPointError("nonpositive density: moments are undefined")
        velocity = np.sum(f * self.v[None, :], axis=1) * self.dv / density
        centered = self.v[None, :] - velocity[:, None]
        return {
            "n": density,
            "u": velocity,
            "p": np.sum(f * centered ** 2, axis=1) * self.dv,
            "q": np.sum(f * centered ** 3, axis=1) * self.dv,
        }

    def diagnostics(self, f: np.ndarray, field: np.ndarray) -> dict[str, float]:
        self.check_state(f)
        (
            density,
            mass,
            momentum,
            kinetic,
            electric,
            c2,
            neg_mass,
            tail_mass,
            entropy,
            min_f,
            max_f,
            neg_frac,
            mat_neg_frac,
            bmax,
        ) = fast_diagnostics_kernel(f, field, self.v, self.wv, self.dx, self._strip)
        res_rms = poisson_residual_rms(field, density, self.config.length)
        mode = extract_fourier_mode(field, self.config.mode)
        out = {
            "mass": float(mass),
            "momentum": float(momentum),
            "kinetic_energy": float(kinetic),
            "electric_energy": float(electric),
            "total_energy": float(kinetic + electric),
            "c2": float(c2),
            "min_f": float(min_f),
            "max_f": float(max_f),
            "negative_fraction": float(neg_frac),
            "material_negative_fraction": float(mat_neg_frac),
            "negative_mass_fraction": float(neg_mass / max(abs(mass), 1e-300)),
            "tail_mass_fraction": float(tail_mass / max(abs(mass), 1e-300)),
            "boundary_max": float(bmax),
            "neutrality": float(abs(np.mean(density) - 1.0)),
            "mean_field": float(np.mean(field)),
            "poisson_residual_rms": float(res_rms),
            "mode_real": float(mode.real),
            "mode_imag": float(mode.imag),
            "mode_abs": float(abs(mode)),
            "entropy": float(entropy),
        }
        if self.config.high_order_moments:
            ho = high_order_fv_diagnostics(f, field, self.v, self.dx, self.dv)
            out["fv_c2"] = ho["c2"]
            out["fv_total_energy"] = ho["total_energy"]
            out["fv_entropy"] = ho["entropy"]
        return out


def run_classical(config: ClassicalConfig, keep_snapshots: bool = True, progress: bool = False):
    """Evolve ClassicalVPSolver, recording diagnostics and phase-space snapshots."""
    solver = ClassicalVPSolver(config)
    f = solver.initial_condition()
    nsteps = integer_ratio(config.t_end, config.dt, "t_end / dt")
    save_stride = integer_ratio(config.save_dt, config.dt, "save_dt / dt")
    diag_stride = 1 if config.diag_dt is None else integer_ratio(config.diag_dt, config.dt, "diag_dt / dt")
    echo_step = integer_ratio(config.echo_tau, config.dt, "echo_tau / dt") if config.case == "plasma_echo" else -1

    n_tracked_modes = min(6, (config.nx - 1) // 2) + 1
    diagnostics = []
    mode_spectra = []
    ampere_diffs = []
    snapshots = {key: [] for key in ("snapshot_t", "f", "E", "E_hat", "n", "u", "p", "q")}

    e_amp = np.zeros(config.nx, dtype=np.float64) if config.track_ampere else None
    if config.track_ampere and config.case != "free_streaming":
        e_amp = solver.field(f).copy()

    started = time.perf_counter()
    for index in range(nsteps + 1):
        t = index * config.dt
        if index == echo_step and config.case == "plasma_echo":
            k2 = 2.0 * np.pi * config.echo_m2 / config.length
            f = apply_echo_second_pulse(
                f, solver.x, solver.dx, solver._f0_bar, k2, config.echo_alpha2, config.echo_phase2
            )
            if e_amp is not None:
                e_amp = solver.field(f).copy()

        need_diag = index % diag_stride == 0 or index == nsteps
        need_snap = keep_snapshots and (index % save_stride == 0 or index == nsteps)
        if need_diag or need_snap:
            field = np.zeros(config.nx, dtype=np.float64) if config.case == "free_streaming" else solver.field(f)
            if need_diag:
                row = solver.diagnostics(f, field)
                row["t"] = float(t)
                diagnostics.append(row)
                e_hat_full = np.fft.fft(field, norm="forward")
                mode_spectra.append(e_hat_full[:n_tracked_modes])
                if e_amp is not None:
                    ampere_diffs.append(float(np.sqrt(np.mean((field - e_amp) ** 2))))
                if progress and (index == 0 or index == nsteps or index % max(1, nsteps // 10) == 0):
                    print(
                        f"t={t:7.3f}  |E_mode|={row['mode_abs']:.6e}  neutrality={row['neutrality']:.2e}",
                        flush=True,
                    )
            if need_snap:
                snapshots["snapshot_t"].append(t)
                snapshots["f"].append(f.copy())
                snapshots["E"].append(field.copy())
                snapshots["E_hat"].append(np.fft.fft(field, norm="forward"))
                for name, value in solver.moments(f).items():
                    snapshots[name].append(value)

        if index < nsteps:
            if config.case == "free_streaming":
                f = solver.x_advect(f, config.dt)
            else:
                f, e_amp = solver.step(f, ampere_field=e_amp)

    history = {name: np.array([row[name] for row in diagnostics]) for name in diagnostics[0]}
    history["E_hat_modes"] = np.asarray(mode_spectra, dtype=np.complex128)
    if ampere_diffs:
        history["ampere_poisson_rms_diff"] = np.asarray(ampere_diffs, dtype=np.float64)
    snapshots = {name: np.asarray(values) for name, values in snapshots.items()}
    return solver, f, history, snapshots, time.perf_counter() - started


def summarize_classical(config: ClassicalConfig, solver: ClassicalVPSolver, history: dict, elapsed: float) -> dict:
    def max_rel(name: str) -> float:
        vals = history[name]
        return float(np.max(np.abs(vals - vals[0])) / max(abs(vals[0]), 1e-300))

    report = {
        "solver_version": CLASSICAL_VERSION,
        "solver_backend": "ClassicalVPSolver",
        "config": asdict(config),
        "length": config.length,
        "dx": solver.dx,
        "dv": solver.dv,
        "runtime_seconds": float(elapsed),
        "max_mass_relative_drift": max_rel("mass"),
        "max_momentum_absolute_drift": float(np.max(np.abs(history["momentum"] - history["momentum"][0]))),
        "max_total_energy_relative_drift": max_rel("total_energy"),
        "max_c2_relative_drift": max_rel("c2"),
        "minimum_f": float(np.min(history["min_f"])),
        "max_negative_mass_fraction": float(np.max(history["negative_mass_fraction"])),
        "max_material_negative_fraction": float(np.max(history["material_negative_fraction"])),
        "max_neutrality_defect": float(np.max(history["neutrality"])),
        "max_tail_mass_fraction": float(np.max(history["tail_mass_fraction"])),
        "max_poisson_residual_rms": float(np.max(history["poisson_residual_rms"])),
        "estimated_fundamental_resolution_time": float(np.pi / (config.k * solver.dv)),
        "estimated_fundamental_recurrence_time": float(2.0 * np.pi / (config.k * solver.dv)),
        "convergence_certified": False,
    }
    if "fv_c2" in history:
        report["max_fv_c2_relative_drift"] = max_rel("fv_c2")
        report["max_fv_total_energy_relative_drift"] = max_rel("fv_total_energy")
    if "ampere_poisson_rms_diff" in history:
        report["max_ampere_poisson_rms_diff"] = float(np.max(history["ampere_poisson_rms_diff"]))
    return report


def make_plot(output: Path, solver: ClassicalVPSolver, history: dict, snapshots: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    t = history["t"]
    axes[0, 0].semilogy(t, np.maximum(history["mode_abs"], 1e-18))
    axes[0, 0].set(xlabel="Normalized time", ylabel="|E mode|", title="Electric-field mode")
    axes[0, 1].plot(t, history["electric_energy"], label="Electric energy")
    axes[0, 1].set(xlabel="Normalized time", ylabel="Energy", title="Field energy")
    for name, label in (("mass", "Mass"), ("total_energy", "Total energy"), ("c2", "Integral f^2")):
        y = history[name]
        drift = np.abs(y - y[0]) / max(abs(y[0]), 1e-300)
        axes[1, 0].semilogy(t, np.maximum(drift, 1e-17), label=label)
    axes[1, 0].set(xlabel="Normalized time", ylabel="Absolute relative drift", title="Raw conservation errors")
    axes[1, 0].legend()
    if snapshots["f"].size:
        shown = snapshots["f"][-1]
        weak = solver.config.case in ("weak_landau", "free_streaming")
        if weak:
            shown = shown - shown.mean(axis=0, keepdims=True)
        artist = axes[1, 1].pcolormesh(solver.x, solver.v, shown.T, shading="auto", cmap="RdBu_r" if weak else "viridis")
        fig.colorbar(artist, ax=axes[1, 1], label="delta f" if weak else "f")
        label = "Perturbation" if weak else "Distribution"
        axes[1, 1].set(xlabel="x", ylabel="v", title=f"{label} at t={t[-1]:g}")
    else:
        axes[1, 1].axis("off")
    fig.savefig(output / "diagnostics.png", dpi=160)
    plt.close(fig)

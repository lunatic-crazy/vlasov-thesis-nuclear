"""Symplectic ABA time splittings, even/odd rFFT Poisson solve, and 4-point GL FV initial conditions."""
from __future__ import annotations

from typing import Callable

import numpy as np


def _compose_aba(a: tuple[float, ...], b: tuple[float, ...], weights: tuple[float, ...]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compose an ABA scheme with given weights, merging adjacent X substeps."""
    merged_a: list[float] = []
    merged_b: list[float] = []
    for idx, w in enumerate(weights):
        sa = [w * x for x in a]
        sb = [w * x for x in b]
        if idx == 0:
            merged_a.extend(sa)
        else:
            merged_a[-1] += sa[0]
            merged_a.extend(sa[1:])
        merged_b.extend(sb)
    return tuple(merged_a), tuple(merged_b)


# 2nd-order Strang: X(0.5) V(1.0) X(0.5)
_STRANG2_A = (0.5, 0.5)
_STRANG2_B = (1.0,)

# 4th-order merged Yoshida triple-Strang
_W1_4 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_W0_4 = 1.0 - 2.0 * _W1_4
_YOSHIDA4_A, _YOSHIDA4_B = _compose_aba(_STRANG2_A, _STRANG2_B, (_W1_4, _W0_4, _W1_4))

# 4th-order Blanes & Moan (2002) SRKN6b (6-stage ABA, J. Comput. Appl. Math. 142, Table 2)
# Exploits [B, [B, [A, B]]] = 0 for separable Vlasov-Poisson transport.
_BM_A1 = 0.0829844064174052
_BM_A2 = 0.3963098014983680
_BM_A3 = -0.0390563049223486
_BM_A4 = 1.0 - 2.0 * (_BM_A1 + _BM_A2 + _BM_A3)
_BM_B1 = 0.2452989571842710
_BM_B2 = 0.6048726657110800
_BM_B3 = 0.5 - (_BM_B1 + _BM_B2)
_RKN4_A = (_BM_A1, _BM_A2, _BM_A3, _BM_A4, _BM_A3, _BM_A2, _BM_A1)
_RKN4_B = (_BM_B1, _BM_B2, _BM_B3, _BM_B3, _BM_B2, _BM_B1)

# 6th-order merged symmetric composition of SRKN6b
_W1_6 = 1.0 / (2.0 - 2.0 ** (1.0 / 5.0))
_W0_6 = 1.0 - 2.0 * _W1_6
_RKN6_A, _RKN6_B = _compose_aba(_RKN4_A, _RKN4_B, (_W1_6, _W0_6, _W1_6))

SPLITTING_SCHEMES: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "strang2": (_STRANG2_A, _STRANG2_B),
    "yoshida4": (_YOSHIDA4_A, _YOSHIDA4_B),
    "rkn4": (_RKN4_A, _RKN4_B),
    "rkn6": (_RKN6_A, _RKN6_B),
}

# 4-point Gauss-Legendre quadrature on [-0.5, 0.5] (weights sum to 1.0)
_GL4_NODES = np.array(
    [
        -0.5 * np.sqrt(3.0 / 7.0 + 2.0 / 7.0 * np.sqrt(6.0 / 5.0)),
        -0.5 * np.sqrt(3.0 / 7.0 - 2.0 / 7.0 * np.sqrt(6.0 / 5.0)),
        0.5 * np.sqrt(3.0 / 7.0 - 2.0 / 7.0 * np.sqrt(6.0 / 5.0)),
        0.5 * np.sqrt(3.0 / 7.0 + 2.0 / 7.0 * np.sqrt(6.0 / 5.0)),
    ],
    dtype=np.float64,
)
_GL4_WEIGHTS = np.array(
    [
        (18.0 - np.sqrt(30.0)) / 72.0,
        (18.0 + np.sqrt(30.0)) / 72.0,
        (18.0 + np.sqrt(30.0)) / 72.0,
        (18.0 - np.sqrt(30.0)) / 72.0,
    ],
    dtype=np.float64,
)


def get_splitting(name: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if name not in SPLITTING_SCHEMES:
        raise ValueError(f"splitting must be one of {tuple(SPLITTING_SCHEMES)}, got {name!r}")
    return SPLITTING_SCHEMES[name]


def run_aba_step(
    splitting: str,
    dt: float,
    advect_x: Callable[[float], None],
    solve_field: Callable[[], np.ndarray],
    advect_v: Callable[[np.ndarray, float], None],
) -> None:
    """Execute one symmetric ABA step using merged X drifts and V kicks."""
    a_weights, b_weights = get_splitting(splitting)
    if abs(a_weights[0] * dt) >= 1e-16:
        advect_x(a_weights[0] * dt)
    for b_w, a_w in zip(b_weights, a_weights[1:]):
        if abs(b_w * dt) >= 1e-16:
            field = solve_field()
            advect_v(field, b_w * dt)
        if abs(a_w * dt) >= 1e-16:
            advect_x(a_w * dt)


def solve_poisson_rfft(
    density: np.ndarray,
    length: float,
    neutrality_tolerance: float = 5e-9,
) -> np.ndarray:
    """Solve dE/dx = 1 - n on periodic [0, L) with <E> = 0 for odd or even nx >= 4."""
    nx = len(density)
    if nx < 4:
        raise ValueError("nx must be >= 4")
    defect = abs(float(np.mean(density)) - 1.0)
    if defect > neutrality_tolerance:
        raise RuntimeError(
            f"Neutrality defect {defect:.3e} exceeds {neutrality_tolerance:.3e}. "
            "Check velocity tails, remapping, and grid resolution; no renormalization was applied."
        )
    dx = length / nx
    kx = 2.0 * np.pi * np.fft.rfftfreq(nx, d=dx)
    source_hat = np.fft.rfft(1.0 - density)
    field_hat = np.zeros_like(source_hat, dtype=np.complex128)
    end_idx = nx // 2 if nx % 2 == 0 else len(kx)
    field_hat[1:end_idx] = source_hat[1:end_idx] / (1j * kx[1:end_idx])
    return np.fft.irfft(field_hat, n=nx)


def poisson_residual_rms(field: np.ndarray, density: np.ndarray, length: float) -> float:
    """Full spectral Poisson residual rms(dE/dx - (1 - n)), including neutrality defect."""
    nx = len(field)
    dx = length / nx
    kx = 2.0 * np.pi * np.fft.rfftfreq(nx, d=dx)
    f_hat = np.fft.rfft(field)
    deriv_hat = 1j * kx * f_hat
    if nx % 2 == 0:
        deriv_hat[nx // 2] = 0.0
    derivative = np.fft.irfft(deriv_hat, n=nx)
    residual = derivative - (1.0 - density)
    return float(np.sqrt(np.mean(residual * residual)))


def extract_fourier_mode(field: np.ndarray, mode: int) -> complex:
    """Extract 1/Nx-normalized Fourier coefficient at integer mode."""
    return complex(np.fft.fft(field, norm="forward")[mode])


def update_ampere_field(e_amp: np.ndarray, j_int_faces: np.ndarray) -> np.ndarray:
    """Update auxiliary Ampere field E(t+h) = E(t) + (J_int - <J_int>_x)."""
    # Cell-centered integrated current averaged from adjacent faces i-1/2 and i+1/2
    j_cell = 0.5 * (j_int_faces + np.roll(j_int_faces, 1))
    return e_amp + (j_cell - np.mean(j_cell))


def _cell_avg_cos(k: float, x: np.ndarray, dx: float, phase: float) -> np.ndarray:
    """4-point Gauss-Legendre cell average of cos(k*x + phase) over [x_i - dx/2, x_i + dx/2]."""
    xq = x[:, None] + _GL4_NODES[None, :] * dx
    return np.sum(np.cos(k * xq + phase) * _GL4_WEIGHTS[None, :], axis=1)


def _cell_avg_equilibrium(
    v_centers: np.ndarray,
    dv: float,
    components: tuple[tuple[float, float, float], ...],
) -> np.ndarray:
    """4-point Gauss-Legendre cell average of multi-Maxwellian equilibrium normalized to sum*dv == 1."""
    vq = v_centers[:, None] + _GL4_NODES[None, :] * dv
    vals = np.zeros_like(vq, dtype=np.float64)
    for weight, v0, sigma in components:
        z = (vq - v0) / sigma
        vals += weight * np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * sigma)
    f0 = np.sum(vals * _GL4_WEIGHTS[None, :], axis=1)
    integral = float(np.sum(f0) * dv)
    if not np.isfinite(integral) or integral <= 0.0:
        raise ValueError("velocity grid cannot resolve equilibrium distribution")
    f0 /= integral
    return f0


def equilibrium_components(
    case: str,
    *,
    beam_speed: float = 2.0,
    beam_sigma: float = 0.5,
    bump_fraction: float = 0.1,
    bump_speed: float = 4.5,
    bump_sigma: float = 0.5,
) -> tuple[tuple[float, float, float], ...]:
    if case in ("two_stream", "vortex_merging"):
        return ((0.5, -beam_speed, beam_sigma), (0.5, beam_speed, beam_sigma))
    if case == "bump_on_tail":
        return ((1.0 - bump_fraction, 0.0, 1.0), (bump_fraction, bump_speed, bump_sigma))
    return ((1.0, 0.0, 1.0),)


def build_fv_initial_condition(
    nx: int,
    nv: int,
    length: float,
    vmax: float,
    *,
    case: str,
    k: float,
    mode: int = 1,
    alpha: float = 0.001,
    phase: float = 0.0,
    beam_speed: float = 2.0,
    beam_sigma: float = 0.5,
    bump_fraction: float = 0.1,
    bump_speed: float = 4.5,
    bump_sigma: float = 0.5,
    subharmonic_alpha: float = 1e-4,
    echo_m1: int = 1,
    echo_alpha1: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(x, v, f0_bar, f_init)` as 4-point GL cell averages."""
    dx = length / nx
    dv = 2.0 * vmax / nv
    x = np.arange(nx, dtype=np.float64) * dx
    v = -vmax + (np.arange(nv, dtype=np.float64) + 0.5) * dv

    comps = equilibrium_components(
        case,
        beam_speed=beam_speed,
        beam_sigma=beam_sigma,
        bump_fraction=bump_fraction,
        bump_speed=bump_speed,
        bump_sigma=bump_sigma,
    )
    f0_bar = _cell_avg_equilibrium(v, dv, comps)

    if case == "equilibrium":
        spatial = np.ones(nx, dtype=np.float64)
    elif case == "vortex_merging":
        k_sub = k / mode
        spatial = 1.0 + alpha * _cell_avg_cos(k, x, dx, phase) + subharmonic_alpha * _cell_avg_cos(k_sub, x, dx, 0.0)
    elif case == "plasma_echo":
        k1 = 2.0 * np.pi * echo_m1 / length
        amp1 = alpha if echo_alpha1 is None else echo_alpha1
        spatial = 1.0 + amp1 * _cell_avg_cos(k1, x, dx, phase)
    else:
        spatial = 1.0 + alpha * _cell_avg_cos(k, x, dx, phase)

    if np.min(spatial) < 0.0:
        raise ValueError("initial spatial perturbation produces negative distribution")
    f_init = spatial[:, None] * f0_bar[None, :]
    return x, v, f0_bar, np.ascontiguousarray(f_init, dtype=np.float64)


def apply_echo_second_pulse(
    f: np.ndarray,
    x: np.ndarray,
    dx: float,
    f0_bar: np.ndarray,
    k2: float,
    alpha2: float,
    phase2: float = 0.0,
) -> np.ndarray:
    """Apply zero-mean external grid pulse `alpha2 * cos(k2*x + phase2) * f0_bar(v)`."""
    pulse_x = alpha2 * _cell_avg_cos(k2, x, dx, phase2)
    f_new = f + pulse_x[:, None] * f0_bar[None, :]
    if np.min(f_new) < 0.0:
        raise ValueError("second echo pulse amplitude too large; produced negative distribution")
    return np.ascontiguousarray(f_new, dtype=np.float64)

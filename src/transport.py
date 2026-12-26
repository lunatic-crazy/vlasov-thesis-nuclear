"""High-order, positivity-preserving, locally conservative Numba transport & diagnostics.

Implements zero-transpose ping-pong 2D advection kernels in float64 along x
(periodic) and v (open zero-inflow), supporting:
  - "bernstein6": degree-6 auxiliary-mean reconstruction (matches conservative_remap.py)
  - "weno5":      5th-order WENO-Z conservative partial-integral remapping
  - "mp7":        7th-order Suresh-Huynh monotonicity-preserving conservative remapping

All schemes limit shared donor partial-mass fluxes:
    0 <= L_i <= q_i,   R_i = q_i - L_i,   q_new[i] = R_{i+rho} + L_{i+rho+1}
guaranteeing strict nonnegativity and exact discrete mass conservation without
post-hoc clipping or renormalization.
"""
from __future__ import annotations

from functools import lru_cache
from math import comb

import numpy as np
from numba import njit, prange


SCHEMES = ("bernstein6", "weno5", "mp7")
SCHEME_IDS = {"bernstein6": 0, "weno5": 1, "mp7": 2}


@lru_cache(None)
def reconstruction_matrix(degree: int) -> np.ndarray:
    """Monomial-to-Bernstein cell-average inverse matrix for degree 2, 4, or 6."""
    if degree not in (2, 4, 6):
        raise ValueError("degree must be 2, 4, or 6")
    radius = degree // 2
    averages = np.array(
        [
            [(float(j + 1) ** (p + 1) - float(j) ** (p + 1)) / (p + 1) for p in range(degree + 1)]
            for j in range(-radius, radius + 1)
        ],
        dtype=np.float64,
    )
    to_bernstein = np.array(
        [
            [comb(k, p) / comb(degree, p) if p <= k else 0.0 for p in range(degree + 1)]
            for k in range(degree + 1)
        ],
        dtype=np.float64,
    )
    return np.ascontiguousarray(to_bernstein @ np.linalg.inv(averages))


@lru_cache(None)
def poly_integral_inverse(degree: int) -> np.ndarray:
    """Exact inverse of cell-average moment matrix for monomials s^p on [-rad, rad]."""
    radius = degree // 2
    averages = np.array(
        [
            [(float(j + 1) ** (p + 1) - float(j) ** (p + 1)) / (p + 1) for p in range(degree + 1)]
            for j in range(-radius, radius + 1)
        ],
        dtype=np.float64,
    )
    return np.ascontiguousarray(np.linalg.inv(averages))


def _build_weno5_matrices():
    """Precompute exact 3-point stencil and 5-point linear optimal weight matrices."""
    def inv_for(js):
        deg = len(js) - 1
        mat = np.array(
            [[(float(j + 1) ** (p + 1) - float(j) ** (p + 1)) / (p + 1) for p in range(deg + 1)] for j in js],
            dtype=np.float64,
        )
        return np.ascontiguousarray(np.linalg.inv(mat))

    inv_s0 = inv_for((-2, -1, 0))
    inv_s1 = inv_for((-1, 0, 1))
    inv_s2 = inv_for((0, 1, 2))
    inv_deg4 = inv_for((-2, -1, 0, 1, 2))
    return inv_s0, inv_s1, inv_s2, inv_deg4


_MAT_DEG6 = reconstruction_matrix(6)
_INV_DEG6 = poly_integral_inverse(6)
_WENO_S0, _WENO_S1, _WENO_S2, _WENO_D4 = _build_weno5_matrices()

# 4-point Gauss-Legendre nodes on [-0.5, 0.5] and weights summing to 1.0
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

# Precompute 4x7 evaluation matrix at s = 0.5 + _GL4_NODES for degree-6 cell reconstruction
_GL4_EVAL_DEG6 = np.ascontiguousarray(
    np.array([[(0.5 + node) ** p for p in range(7)] for node in _GL4_NODES], dtype=np.float64) @ _INV_DEG6
)


@njit(cache=True, inline="always")
def _minmod2(a: float, b: float) -> float:
    if a * b <= 0.0:
        return 0.0
    return a if abs(a) < abs(b) else b


@njit(cache=True, inline="always")
def _minmod4(a: float, b: float, c: float, d: float) -> float:
    if a > 0.0 and b > 0.0 and c > 0.0 and d > 0.0:
        m = a if a < b else b
        m = m if m < c else c
        return m if m < d else d
    if a < 0.0 and b < 0.0 and c < 0.0 and d < 0.0:
        m = a if a > b else b
        m = m if m > c else c
        return m if m > d else d
    return 0.0


@njit(cache=True, inline="always")
def _bernstein6_weights(fraction: float, mat6: np.ndarray, weights_out: np.ndarray) -> None:
    width = 7
    radius = 3
    binomial = np.empty(width + 1, dtype=np.float64)
    for j in range(width + 1):
        choose = 1.0
        for k in range(1, j + 1):
            choose *= (width - k + 1) / k
        binomial[j] = choose * (fraction ** j) * ((1.0 - fraction) ** (width - j))
    left = np.empty(width, dtype=np.float64)
    for k in range(width):
        lo = 0.0
        for j in range(k + 1, width + 1):
            lo += binomial[j] / width
        left[k] = lo
    weight_sum = 0.0
    for s in range(width):
        w = 0.0
        for k in range(width):
            w += left[k] * mat6[k, s]
        weights_out[s] = w
        weight_sum += w
    weights_out[radius] += fraction - weight_sum


@njit(cache=True, inline="always")
def _weno5_weights(
    fraction: float,
    inv_s0: np.ndarray,
    inv_s1: np.ndarray,
    inv_s2: np.ndarray,
    inv_d4: np.ndarray,
    w_s0: np.ndarray,
    w_s1: np.ndarray,
    w_s2: np.ndarray,
    d_opt: np.ndarray,
) -> None:
    v3 = np.empty(3, dtype=np.float64)
    v5 = np.empty(5, dtype=np.float64)
    th_p = fraction
    for p in range(3):
        v3[p] = th_p / (p + 1)
        v5[p] = v3[p]
        th_p *= fraction
    v5[3] = th_p / 4.0
    th_p *= fraction
    v5[4] = th_p / 5.0

    for j in range(3):
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        for p in range(3):
            a0 += v3[p] * inv_s0[p, j]
            a1 += v3[p] * inv_s1[p, j]
            a2 += v3[p] * inv_s2[p, j]
        w_s0[j] = a0
        w_s1[j] = a1
        w_s2[j] = a2

    w4 = np.empty(5, dtype=np.float64)
    w4_sum = 0.0
    for j in range(5):
        val = 0.0
        for p in range(5):
            val += v5[p] * inv_d4[p, j]
        w4[j] = val
        w4_sum += val
    w4[2] += fraction - w4_sum

    d0 = w4[0] / w_s0[0]
    d2 = w4[4] / w_s2[2]
    d1 = 1.0 - d0 - d2
    d_opt[0] = d0
    d_opt[1] = d1
    d_opt[2] = d2


@njit(cache=True, inline="always")
def _weno5_partial(
    qm2: float,
    qm1: float,
    q0: float,
    qp1: float,
    qp2: float,
    w_s0: np.ndarray,
    w_s1: np.ndarray,
    w_s2: np.ndarray,
    d_opt: np.ndarray,
) -> float:
    b0 = (13.0 / 12.0) * (qm2 - 2.0 * qm1 + q0) ** 2 + 0.25 * (qm2 - 4.0 * qm1 + 3.0 * q0) ** 2
    b1 = (13.0 / 12.0) * (qm1 - 2.0 * q0 + qp1) ** 2 + 0.25 * (qm1 - qp1) ** 2
    b2 = (13.0 / 12.0) * (q0 - 2.0 * qp1 + qp2) ** 2 + 0.25 * (3.0 * q0 - 4.0 * qp1 + qp2) ** 2
    tau5 = abs(b0 - b2)
    eps = 1e-14
    a0 = d_opt[0] * (1.0 + (tau5 / (b0 + eps)) ** 2)
    a1 = d_opt[1] * (1.0 + (tau5 / (b1 + eps)) ** 2)
    a2 = d_opt[2] * (1.0 + (tau5 / (b2 + eps)) ** 2)
    inv_sum = 1.0 / (a0 + a1 + a2)
    l0 = w_s0[0] * qm2 + w_s0[1] * qm1 + w_s0[2] * q0
    l1 = w_s1[0] * qm1 + w_s1[1] * q0 + w_s1[2] * qp1
    l2 = w_s2[0] * q0 + w_s2[1] * qp1 + w_s2[2] * qp2
    return (a0 * l0 + a1 * l1 + a2 * l2) * inv_sum


@njit(cache=True, inline="always")
def _mp7_limit(
    L_tilde: float,
    fraction: float,
    qm2: float,
    qm1: float,
    q0: float,
    qp1: float,
    qp2: float,
) -> float:
    """Suresh-Huynh (1997) MP7 curvature-preserving bound on partial mass L_tilde."""
    alpha_mp = 4.0
    eps_mp = 1e-14
    q_L = L_tilde / fraction

    d0 = qp1 - 2.0 * q0 + qm1
    dm1 = q0 - 2.0 * qm1 + qm2
    dp1 = qp2 - 2.0 * qp1 + q0

    d_mhalf = _minmod4(4.0 * dm1 - d0, 4.0 * d0 - dm1, dm1, d0)
    q_UL = q0 + alpha_mp * (q0 - qp1)
    q_MP = q0 + _minmod2(qm1 - q0, q_UL - q0)
    if (q_L - q0) * (q_L - q_MP) > eps_mp:
        q_AV = 0.5 * (q0 + qm1)
        q_MD = q_AV - 0.5 * d_mhalf
        q_LC = q0 + 0.5 * (q0 - qp1) + (4.0 / 3.0) * d_mhalf
        q_min = max(min(q0, qm1, q_MD), min(q0, q_UL, q_LC))
        q_max = min(max(q0, qm1, q_MD), max(q0, q_UL, q_LC))
        if q_L < q_min:
            q_L = q_min
        elif q_L > q_max:
            q_L = q_max

    q_R = (q0 - fraction * q_L) / (1.0 - fraction)
    d_phalf = _minmod4(4.0 * d0 - dp1, 4.0 * dp1 - d0, d0, dp1)
    q_UL_r = q0 + alpha_mp * (q0 - qm1)
    q_MP_r = q0 + _minmod2(qp1 - q0, q_UL_r - q0)
    if (q_R - q0) * (q_R - q_MP_r) > eps_mp:
        q_AV_r = 0.5 * (q0 + qp1)
        q_MD_r = q_AV_r - 0.5 * d_phalf
        q_LC_r = q0 + 0.5 * (q0 - qm1) + (4.0 / 3.0) * d_phalf
        q_min_r = max(min(q0, qp1, q_MD_r), min(q0, q_UL_r, q_LC_r))
        q_max_r = min(max(q0, qp1, q_MD_r), max(q0, q_UL_r, q_LC_r))
        if q_R < q_min_r:
            q_R = q_min_r
        elif q_R > q_max_r:
            q_R = q_max_r
        q_L = (q0 - (1.0 - fraction) * q_R) / fraction

    return fraction * q_L


@njit(cache=True, parallel=True)
def _translate_rows(
    q: np.ndarray,
    shifts: np.ndarray,
    periodic: bool,
    scheme_id: int,
    output: np.ndarray,
    mat6: np.ndarray,
    inv_s0: np.ndarray,
    inv_s1: np.ndarray,
    inv_s2: np.ndarray,
    inv_d4: np.ndarray,
) -> None:
    rows, size = q.shape
    for row in prange(rows):
        shift = shifts[row]
        integer = int(np.floor(shift))
        fraction = shift - integer
        if fraction < 1e-15:
            for cell in range(size):
                donor = cell + integer
                if periodic:
                    output[row, cell] = q[row, donor % size]
                elif 0 <= donor < size:
                    output[row, cell] = q[row, donor]
                else:
                    output[row, cell] = 0.0
            continue

        weights = np.empty(7, dtype=np.float64)
        w_s0 = np.empty(3, dtype=np.float64)
        w_s1 = np.empty(3, dtype=np.float64)
        w_s2 = np.empty(3, dtype=np.float64)
        d_opt = np.empty(3, dtype=np.float64)
        if scheme_id == 1:
            _weno5_weights(fraction, inv_s0, inv_s1, inv_s2, inv_d4, w_s0, w_s1, w_s2, d_opt)
        else:
            _bernstein6_weights(fraction, mat6, weights)

        outgoing_left = np.empty(size, dtype=np.float64)
        outgoing_right = np.empty(size, dtype=np.float64)
        for cell in range(size):
            mean = q[row, cell]
            if periodic:
                qm2 = q[row, (cell - 2) % size]
                qm1 = q[row, (cell - 1) % size]
                qp1 = q[row, (cell + 1) % size]
                qp2 = q[row, (cell + 2) % size]
                if scheme_id == 1:
                    partial = _weno5_partial(qm2, qm1, mean, qp1, qp2, w_s0, w_s1, w_s2, d_opt)
                else:
                    qm3 = q[row, (cell - 3) % size]
                    qp3 = q[row, (cell + 3) % size]
                    partial = (
                        weights[0] * qm3
                        + weights[1] * qm2
                        + weights[2] * qm1
                        + weights[3] * mean
                        + weights[4] * qp1
                        + weights[5] * qp2
                        + weights[6] * qp3
                    )
                    if scheme_id == 2:
                        partial = _mp7_limit(partial, fraction, qm2, qm1, mean, qp1, qp2)
            else:
                qm2 = q[row, cell - 2] if cell >= 2 else 0.0
                qm1 = q[row, cell - 1] if cell >= 1 else 0.0
                qp1 = q[row, cell + 1] if cell + 1 < size else 0.0
                qp2 = q[row, cell + 2] if cell + 2 < size else 0.0
                if scheme_id == 1:
                    partial = _weno5_partial(qm2, qm1, mean, qp1, qp2, w_s0, w_s1, w_s2, d_opt)
                else:
                    qm3 = q[row, cell - 3] if cell >= 3 else 0.0
                    qp3 = q[row, cell + 3] if cell + 3 < size else 0.0
                    partial = (
                        weights[0] * qm3
                        + weights[1] * qm2
                        + weights[2] * qm1
                        + weights[3] * mean
                        + weights[4] * qp1
                        + weights[5] * qp2
                        + weights[6] * qp3
                    )
                    if scheme_id == 2:
                        partial = _mp7_limit(partial, fraction, qm2, qm1, mean, qp1, qp2)

            if partial < 0.0:
                partial = 0.0
            elif partial > mean:
                partial = mean
            outgoing_left[cell] = partial
            outgoing_right[cell] = mean - partial

        for cell in range(size):
            donor = cell + integer
            val = 0.0
            if periodic:
                val += outgoing_right[donor % size]
                val += outgoing_left[(donor + 1) % size]
            else:
                if 0 <= donor < size:
                    val += outgoing_right[donor]
                if 0 <= donor + 1 < size:
                    val += outgoing_left[donor + 1]
            output[row, cell] = val


@njit(cache=True, parallel=True)
def _advect_x_cols(
    src: np.ndarray,
    dst: np.ndarray,
    shifts_v: np.ndarray,
    scheme_id: int,
    mat6: np.ndarray,
    inv_s0: np.ndarray,
    inv_s1: np.ndarray,
    inv_s2: np.ndarray,
    inv_d4: np.ndarray,
    track_flux: bool,
    col_fluxes: np.ndarray,
) -> None:
    nx, nv = src.shape
    for j in prange(nv):
        shift = shifts_v[j]
        integer = int(np.floor(shift))
        fraction = shift - integer
        col = np.empty(nx, dtype=np.float64)
        for i in range(nx):
            col[i] = src[i, j]

        outgoing_left = np.empty(nx, dtype=np.float64)
        outgoing_right = np.empty(nx, dtype=np.float64)

        if fraction < 1e-15:
            for i in range(nx):
                outgoing_left[i] = 0.0
                outgoing_right[i] = col[i]
                dst[i, j] = col[(i + integer) % nx]
        else:
            weights = np.empty(7, dtype=np.float64)
            w_s0 = np.empty(3, dtype=np.float64)
            w_s1 = np.empty(3, dtype=np.float64)
            w_s2 = np.empty(3, dtype=np.float64)
            d_opt = np.empty(3, dtype=np.float64)
            if scheme_id == 1:
                _weno5_weights(fraction, inv_s0, inv_s1, inv_s2, inv_d4, w_s0, w_s1, w_s2, d_opt)
            else:
                _bernstein6_weights(fraction, mat6, weights)

            for i in range(nx):
                mean = col[i]
                qm2 = col[(i - 2) % nx]
                qm1 = col[(i - 1) % nx]
                qp1 = col[(i + 1) % nx]
                qp2 = col[(i + 2) % nx]
                if scheme_id == 1:
                    partial = _weno5_partial(qm2, qm1, mean, qp1, qp2, w_s0, w_s1, w_s2, d_opt)
                else:
                    qm3 = col[(i - 3) % nx]
                    qp3 = col[(i + 3) % nx]
                    partial = (
                        weights[0] * qm3
                        + weights[1] * qm2
                        + weights[2] * qm1
                        + weights[3] * mean
                        + weights[4] * qp1
                        + weights[5] * qp2
                        + weights[6] * qp3
                    )
                    if scheme_id == 2:
                        partial = _mp7_limit(partial, fraction, qm2, qm1, mean, qp1, qp2)
                if partial < 0.0:
                    partial = 0.0
                elif partial > mean:
                    partial = mean
                outgoing_left[i] = partial
                outgoing_right[i] = mean - partial

            for i in range(nx):
                donor = i + integer
                dst[i, j] = outgoing_right[donor % nx] + outgoing_left[(donor + 1) % nx]

        if track_flux:
            # Net mass crossing face i+1/2 (from cell i to cell i+1) in units of cell width dx.
            # R[c] moves by k_R = -integer cells; L[c] moves by k_L = -(integer + 1) cells.
            diff = np.zeros(nx, dtype=np.float64)
            k_R = -integer
            k_L = -(integer + 1)

            wraps_R = k_R // nx
            rem_R = k_R - wraps_R * nx  # in [0, nx)
            sum_R = 0.0
            for c in range(nx):
                r_val = outgoing_right[c]
                sum_R += r_val
                if rem_R > 0:
                    diff[c] += r_val
                    diff[(c + rem_R) % nx] -= r_val

            wraps_L = k_L // nx
            rem_L = k_L - wraps_L * nx  # in [0, nx)
            sum_L = 0.0
            for c in range(nx):
                l_val = outgoing_left[c]
                sum_L += l_val
                if rem_L > 0:
                    diff[c] += l_val
                    diff[(c + rem_L) % nx] -= l_val

            # Compute prefix sum of difference array; determine baseline at face 0 directly.
            base_flux = wraps_R * sum_R + wraps_L * sum_L
            if rem_R > 0:
                for c in range(nx):
                    if c + rem_R >= nx and c != 0:
                        base_flux += outgoing_right[c]
                    elif c == 0:
                        base_flux += outgoing_right[0]
            if rem_L > 0:
                for c in range(nx):
                    if c + rem_L >= nx and c != 0:
                        base_flux += outgoing_left[c]
                    elif c == 0:
                        base_flux += outgoing_left[0]

            running = base_flux
            col_fluxes[0, j] = running
            for i in range(1, nx):
                running += diff[i]
                col_fluxes[i, j] = running


@njit(cache=True, parallel=True)
def fast_diagnostics_kernel(
    f: np.ndarray,
    field: np.ndarray,
    v: np.ndarray,
    wv: np.ndarray,
    dx: float,
    strip: int,
):
    """Single-pass parallel reduction over (nx, nv) with zero 2D temporary allocations."""
    nx, nv = f.shape
    density = np.empty(nx, dtype=np.float64)
    row_mom = np.empty(nx, dtype=np.float64)
    row_kin = np.empty(nx, dtype=np.float64)
    row_c2 = np.empty(nx, dtype=np.float64)
    row_neg_mass = np.empty(nx, dtype=np.float64)
    row_tail_mass = np.empty(nx, dtype=np.float64)
    row_entropy = np.empty(nx, dtype=np.float64)
    row_min = np.empty(nx, dtype=np.float64)
    row_max = np.empty(nx, dtype=np.float64)
    row_neg_count = np.empty(nx, dtype=np.int64)
    row_bmax = np.empty(nx, dtype=np.float64)

    for i in prange(nx):
        n_i = 0.0
        p_i = 0.0
        k_i = 0.0
        c2_i = 0.0
        nm_i = 0.0
        tm_i = 0.0
        s_i = 0.0
        mn_i = f[i, 0]
        mx_i = f[i, 0]
        nc_i = 0
        for j in range(nv):
            val = f[i, j]
            w = wv[j]
            vj = v[j]
            if val < mn_i:
                mn_i = val
            if val > mx_i:
                mx_i = val
            if val < 0.0:
                nc_i += 1
                nm_i += (-val) * w
            elif val > 0.0:
                s_i += -val * np.log(val) * w
            if j < strip or j >= nv - strip:
                tm_i += abs(val) * w
            n_i += val * w
            p_i += val * vj * w
            k_i += 0.5 * val * vj * vj * w
            c2_i += val * val * w
        density[i] = n_i
        row_mom[i] = p_i
        row_kin[i] = k_i
        row_c2[i] = c2_i
        row_neg_mass[i] = nm_i
        row_tail_mass[i] = tm_i
        row_entropy[i] = s_i
        row_min[i] = mn_i
        row_max[i] = mx_i
        row_neg_count[i] = nc_i
        b0 = abs(f[i, 0])
        b1 = abs(f[i, nv - 1])
        row_bmax[i] = b0 if b0 > b1 else b1

    mass = 0.0
    momentum = 0.0
    kinetic = 0.0
    c2 = 0.0
    neg_mass = 0.0
    tail_mass = 0.0
    entropy = 0.0
    min_f = row_min[0]
    max_f = row_max[0]
    neg_count = 0
    bmax = row_bmax[0]
    electric = 0.0
    for i in range(nx):
        mass += density[i]
        momentum += row_mom[i]
        kinetic += row_kin[i]
        c2 += row_c2[i]
        neg_mass += row_neg_mass[i]
        tail_mass += row_tail_mass[i]
        entropy += row_entropy[i]
        if row_min[i] < min_f:
            min_f = row_min[i]
        if row_max[i] > max_f:
            max_f = row_max[i]
        neg_count += row_neg_count[i]
        if row_bmax[i] > bmax:
            bmax = row_bmax[i]
        electric += 0.5 * field[i] * field[i]

    if min_f < 0.0:
        entropy = np.nan
    else:
        entropy *= dx

    max_abs = max(abs(min_f), abs(max_f), 1e-300)
    thresh = -1e-12 * max_abs
    mat_neg_count = 0
    if min_f < thresh:
        for i in prange(nx):
            c_i = 0
            for j in range(nv):
                if f[i, j] < thresh:
                    c_i += 1
            row_neg_count[i] = c_i
        for i in range(nx):
            mat_neg_count += row_neg_count[i]

    return (
        density,
        mass * dx,
        momentum * dx,
        kinetic * dx,
        electric * dx,
        c2 * dx,
        neg_mass * dx,
        tail_mass * dx,
        entropy,
        min_f,
        max_f,
        neg_count / (nx * nv),
        mat_neg_count / (nx * nv),
        bmax,
    )


@njit(cache=True, parallel=True)
def high_order_fv_diagnostics_kernel(
    f: np.ndarray,
    field: np.ndarray,
    v_centers: np.ndarray,
    dx: float,
    dv: float,
    eval_mat: np.ndarray,
    gl_nodes: np.ndarray,
    gl_weights: np.ndarray,
):
    """Sub-cell 4-point Gauss-Legendre FV quadrature for high-order moments & Casimirs."""
    nx, nv = f.shape
    n_arr = np.empty(nx, dtype=np.float64)
    u_arr = np.empty(nx, dtype=np.float64)
    p_arr = np.empty(nx, dtype=np.float64)
    q_arr = np.empty(nx, dtype=np.float64)
    row_mom = np.empty(nx, dtype=np.float64)
    row_kin = np.empty(nx, dtype=np.float64)
    row_c2 = np.empty(nx, dtype=np.float64)
    row_ent = np.empty(nx, dtype=np.float64)
    has_neg = False

    for i in prange(nx):
        n_i = 0.0
        mom_i = 0.0
        kin_i = 0.0
        c2_i = 0.0
        s_i = 0.0
        for j in range(nv):
            mean = f[i, j]
            if mean < 0.0:
                has_neg = True
            n_i += mean * dv
            # Evaluate 4 sub-cell GL nodes using degree-6 cell-average reconstruction
            # clamped nonnegatively if mean >= 0
            qm3 = f[i, j - 3] if j >= 3 else 0.0
            qm2 = f[i, j - 2] if j >= 2 else 0.0
            qm1 = f[i, j - 1] if j >= 1 else 0.0
            qp1 = f[i, j + 1] if j + 1 < nv else 0.0
            qp2 = f[i, j + 2] if j + 2 < nv else 0.0
            qp3 = f[i, j + 3] if j + 3 < nv else 0.0
            vc = v_centers[j]
            for q_idx in range(4):
                f_q = (
                    eval_mat[q_idx, 0] * qm3
                    + eval_mat[q_idx, 1] * qm2
                    + eval_mat[q_idx, 2] * qm1
                    + eval_mat[q_idx, 3] * mean
                    + eval_mat[q_idx, 4] * qp1
                    + eval_mat[q_idx, 5] * qp2
                    + eval_mat[q_idx, 6] * qp3
                )
                if mean >= 0.0 and f_q < 0.0:
                    f_q = 0.0
                vq = vc + gl_nodes[q_idx] * dv
                wq = gl_weights[q_idx] * dv
                mom_i += f_q * vq * wq
                kin_i += 0.5 * f_q * vq * vq * wq
                c2_i += f_q * f_q * wq
                if f_q > 0.0:
                    s_i += -f_q * np.log(f_q) * wq

        n_arr[i] = n_i
        u_i = mom_i / n_i if n_i > 0.0 else 0.0
        u_arr[i] = u_i
        row_mom[i] = mom_i
        row_kin[i] = kin_i
        row_c2[i] = c2_i
        row_ent[i] = s_i

        # Second pass along row for exact centered p and q
        p_i = 0.0
        q_i = 0.0
        for j in range(nv):
            mean = f[i, j]
            qm3 = f[i, j - 3] if j >= 3 else 0.0
            qm2 = f[i, j - 2] if j >= 2 else 0.0
            qm1 = f[i, j - 1] if j >= 1 else 0.0
            qp1 = f[i, j + 1] if j + 1 < nv else 0.0
            qp2 = f[i, j + 2] if j + 2 < nv else 0.0
            qp3 = f[i, j + 3] if j + 3 < nv else 0.0
            vc = v_centers[j]
            for q_idx in range(4):
                f_q = (
                    eval_mat[q_idx, 0] * qm3
                    + eval_mat[q_idx, 1] * qm2
                    + eval_mat[q_idx, 2] * qm1
                    + eval_mat[q_idx, 3] * mean
                    + eval_mat[q_idx, 4] * qp1
                    + eval_mat[q_idx, 5] * qp2
                    + eval_mat[q_idx, 6] * qp3
                )
                if mean >= 0.0 and f_q < 0.0:
                    f_q = 0.0
                c = (vc + gl_nodes[q_idx] * dv) - u_i
                wq = gl_weights[q_idx] * dv
                p_i += f_q * c * c * wq
                q_i += f_q * c * c * c * wq
        p_arr[i] = p_i
        q_arr[i] = q_i

    mass = dx * np.sum(n_arr)
    momentum = dx * np.sum(row_mom)
    kinetic = dx * np.sum(row_kin)
    electric = 0.5 * dx * np.sum(field * field)
    c2 = dx * np.sum(row_c2)
    entropy = np.nan if has_neg else dx * np.sum(row_ent)
    return (
        n_arr,
        u_arr,
        p_arr,
        q_arr,
        float(mass),
        float(momentum),
        float(kinetic),
        float(electric),
        float(kinetic + electric),
        float(c2),
        float(entropy),
    )


def _validate_scheme(scheme: str) -> int:
    if scheme not in SCHEME_IDS:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    return SCHEME_IDS[scheme]


def translate_1d(values: np.ndarray, shifts: np.ndarray, *, periodic: bool, scheme: str = "mp7") -> np.ndarray:
    """Translate 2D row-wise array `(rows, size)` by `shifts[row]` using shared donor fluxes."""
    scheme_id = _validate_scheme(scheme)
    q = np.ascontiguousarray(values, dtype=np.float64)
    sh = np.ascontiguousarray(shifts, dtype=np.float64)
    if q.ndim != 2 or sh.shape != (q.shape[0],):
        raise ValueError("one departure shift is required per row")
    if not np.isfinite(q).all() or not np.isfinite(sh).all():
        raise FloatingPointError("transport inputs must be finite")
    if np.min(q) < 0.0:
        raise FloatingPointError("positive remap requires nonnegative input")
    if q.shape[1] < 7:
        raise ValueError("grid is smaller than the 7-point reconstruction stencil")
    out = np.empty_like(q)
    _translate_rows(q, sh, periodic, scheme_id, out, _MAT_DEG6, _WENO_S0, _WENO_S1, _WENO_S2, _WENO_D4)
    return out


def advect_x_inplace(src: np.ndarray, dst: np.ndarray, shifts_v: np.ndarray, *, scheme: str = "mp7") -> None:
    """Zero-transpose periodic x advection from `src` into `dst` (shape `(nx, nv)`)."""
    scheme_id = _validate_scheme(scheme)
    if src.shape != dst.shape or src.ndim != 2:
        raise ValueError("src and dst must have identical 2D shapes (nx, nv)")
    if shifts_v.shape != (src.shape[1],):
        raise ValueError("shifts_v must have shape (nv,)")
    if src.shape[0] < 7:
        raise ValueError("nx must be >= 7")
    dummy = np.empty((1, 1), dtype=np.float64)
    _advect_x_cols(src, dst, shifts_v, scheme_id, _MAT_DEG6, _WENO_S0, _WENO_S1, _WENO_S2, _WENO_D4, False, dummy)


def advect_x_with_current(
    src: np.ndarray,
    dst: np.ndarray,
    shifts_v: np.ndarray,
    dv: float,
    dx: float,
    *,
    scheme: str = "mp7",
) -> np.ndarray:
    """Periodic x advection returning time-integrated electron current `J_int[nx]` across faces `i+1/2`."""
    scheme_id = _validate_scheme(scheme)
    if src.shape != dst.shape or src.ndim != 2:
        raise ValueError("src and dst must have identical 2D shapes (nx, nv)")
    if shifts_v.shape != (src.shape[1],):
        raise ValueError("shifts_v must have shape (nv,)")
    nx, nv = src.shape
    if nx < 7:
        raise ValueError("nx must be >= 7")
    col_fluxes = np.empty((nx, nv), dtype=np.float64)
    _advect_x_cols(src, dst, shifts_v, scheme_id, _MAT_DEG6, _WENO_S0, _WENO_S1, _WENO_S2, _WENO_D4, True, col_fluxes)
    return col_fluxes.sum(axis=1) * (dv * dx)


def advect_v_inplace(src: np.ndarray, dst: np.ndarray, shifts_x: np.ndarray, *, scheme: str = "mp7") -> None:
    """Open zero-inflow velocity advection from `src` into `dst` (shape `(nx, nv)`)."""
    scheme_id = _validate_scheme(scheme)
    if src.shape != dst.shape or src.ndim != 2:
        raise ValueError("src and dst must have identical 2D shapes (nx, nv)")
    if shifts_x.shape != (src.shape[0],):
        raise ValueError("shifts_x must have shape (nx,)")
    if src.shape[1] < 7:
        raise ValueError("nv must be >= 7")
    _translate_rows(src, shifts_x, False, scheme_id, dst, _MAT_DEG6, _WENO_S0, _WENO_S1, _WENO_S2, _WENO_D4)


def high_order_fv_diagnostics(
    f: np.ndarray,
    field: np.ndarray,
    v_centers: np.ndarray,
    dx: float,
    dv: float,
) -> dict:
    """Evaluate 4-point Gauss-Legendre subcell FV moments and Casimir diagnostics."""
    n_arr, u_arr, p_arr, q_arr, mass, momentum, kinetic, electric, total_energy, c2, entropy = (
        high_order_fv_diagnostics_kernel(
            np.ascontiguousarray(f, dtype=np.float64),
            np.ascontiguousarray(field, dtype=np.float64),
            np.ascontiguousarray(v_centers, dtype=np.float64),
            float(dx),
            float(dv),
            _GL4_EVAL_DEG6,
            _GL4_NODES,
            _GL4_WEIGHTS,
        )
    )
    return {
        "n": n_arr,
        "u": u_arr,
        "p": p_arr,
        "q": q_arr,
        "mass": float(mass),
        "momentum": float(momentum),
        "kinetic_energy": float(kinetic),
        "electric_energy": float(electric),
        "total_energy": float(total_energy),
        "c2": float(c2),
        "entropy": float(entropy),
    }

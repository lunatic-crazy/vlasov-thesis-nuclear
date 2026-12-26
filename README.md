# Classical 1D1V Vlasov–Poisson Solver

A self-contained, high-order, positivity-preserving, locally conservative **pure-classical** solver for the normalized 1D1V collisionless electron Vlasov–Poisson system:

```text
f_t + v*f_x - E*f_v = 0
E_x = 1 - integral(f, v)
mean(E) = 0
```

## Key Features
- **Finite-Volume Cell-Average Formulation:** 4-point Gauss–Legendre initialization and degree-6 subcell quadrature for moments ($n, u, p, q$) and Casimirs ($C_2 = \iint f^2$, entropy $S = -\iint f\ln f$).
- **Positivity-Preserving Shared-Donor-Flux Remapping:** Zero-transpose parallel Numba kernels (`src/transport.py`) supporting `mp7` (7th-order Suresh–Huynh monotonicity-preserving), `weno5` (5th-order WENO-Z), and `bernstein6`, guaranteeing $f \ge 0$ and machine-precision mass conservation without post-step clipping or renormalization.
- **Merged Symplectic Splitting:** `strang2`, `yoshida4`, Blanes–Moan `rkn4` (`SRKN6b`), and `rkn6` (`src/splitting.py`), with odd and even/power-of-2 `rfft` spectral Poisson solves and optional Ampère current consistency tracking.
- **Kinetic Physics & Diagnostics:** Built-in support for `weak_landau`, `nonlinear_landau`, `two_stream`, `bump_on_tail`, `vortex_merging`, `plasma_echo`, `free_streaming`, and `equilibrium`, plus multi-Maxwellian kinetic dispersion & Penrose stability solvers (`src/benchmarks.py`).

## Repository Structure

```text
vlasov_classical_thesis/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── transport.py
│   ├── splitting.py
│   ├── benchmarks.py
│   └── solver.py
├── tests/
│   └── test_suite.py
├── scripts/
│   └── run_simulation.py
├── results/
│   ├── REPORT.md
│   ├── tests.json
│   ├── physics.json
│   ├── nonlinear_landau_convergence.json
│   ├── two_stream_convergence.json
│   └── figures/
└── thesis/
    ├── thesis_report.tex
    └── thesis_report.pdf
```

## Quick Start

Run the standalone test suite:
```bash
python tests/test_suite.py
```

Run a nonlinear Landau simulation (`256 x 2048`, `mp7` + `rkn4`):
```bash
python scripts/run_simulation.py --case nonlinear_landau --nx 256 --nv 2048 --remap-scheme mp7 --splitting rkn4 --output results/my_run
```

## Thesis Study Report
See [`thesis/thesis_report.pdf`](thesis/thesis_report.pdf) for the complete 41-page step-by-step physics, mathematical derivations, numerical methodology, and verification results, and [`results/REPORT.md`](results/REPORT.md) for the summary tables.

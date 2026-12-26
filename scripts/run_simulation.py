#!/usr/bin/env python3
"""CLI for running a single classical 1D1V Vlasov-Poisson simulation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numba

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import (
    CLASSICAL_CASES,
    ClassicalConfig,
    make_plot,
    run_classical,
    summarize_classical,
)
from src.splitting import SPLITTING_SCHEMES
from src.transport import SCHEMES


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=CLASSICAL_CASES, default="nonlinear_landau")
    p.add_argument("--nx", type=int, default=256)
    p.add_argument("--nv", type=int, default=2048)
    p.add_argument("--mode", type=int, default=1)
    p.add_argument("--vmax", type=float, default=9.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--t-end", type=float, default=20.0)
    p.add_argument("--save-dt", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--k", type=float, default=0.5)
    p.add_argument("--phase", type=float, default=0.0)
    p.add_argument("--remap-scheme", choices=SCHEMES, default="mp7")
    p.add_argument("--splitting", choices=tuple(SPLITTING_SCHEMES), default="rkn4")
    p.add_argument("--track-ampere", action="store_true")
    p.add_argument("--no-high-order-moments", action="store_true")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    numba.set_num_threads(args.threads)
    cfg = ClassicalConfig(
        case=args.case,
        nx=args.nx,
        nv=args.nv,
        mode=args.mode,
        vmax=args.vmax,
        dt=args.dt,
        t_end=args.t_end,
        save_dt=args.save_dt,
        alpha=args.alpha,
        k=args.k,
        phase=args.phase,
        remap_scheme=args.remap_scheme,
        splitting=args.splitting,
        high_order_moments=not args.no_high_order_moments,
        track_ampere=args.track_ampere,
    )
    cfg.validate()
    args.output.mkdir(parents=True, exist_ok=True)
    solver, _, history, snapshots, elapsed = run_classical(cfg, keep_snapshots=True, progress=True)
    report = summarize_classical(cfg, solver, history, elapsed)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not args.no_plot:
        make_plot(args.output, solver, history, snapshots)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Clean CLI benchmark runner for reproducing algorithmic comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

from mcth import SolveConfig, load_instance, validate_solution
from mcth.decomposition import solve_benders
from mcth.models import solve_monolithic

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MCTH-Benders benchmark on sample instances.")
    parser.add_argument(
        "--instances",
        nargs="+",
        default=["30-3-A", "30-3-B", "30-5-A", "60-3-A", "60-3-B", "60-3-C", "60-4-A"],
        help="Instance codes in data/instances/.",
    )
    parser.add_argument(
        "--method",
        choices=["base-gurobi", "base-bd", "base-bd-heavy", "base-bd-firstseg", "ebd", "l-ebd"],
        default="ebd",
        help="Algorithmic configuration to execute.",
    )
    parser.add_argument("--time-limit", type=float, default=60.0, help="Per-instance time limit (s).")
    parser.add_argument("--threads", type=int, default=4, help="Gurobi thread count.")
    args = parser.parse_args()

    header = f"{'Instance':10s} | {'Method':16s} | {'Status':10s} | {'Obj':>9s} | {'LB':>9s} | {'Gap':>6s} | {'Time':>6s} | {'Valid':>5s}"
    print(header)
    print("-" * len(header))

    for code in args.instances:
        inst = load_instance(ROOT / "data" / "instances" / f"{code}.json")
        if args.method == "base-gurobi":
            cfg = SolveConfig(time_limit=args.time_limit, threads=args.threads)
            res = solve_monolithic(inst, cfg, formulation="queue_flow")
        elif args.method == "base-bd":
            cfg = SolveConfig.base_bd(time_limit=args.time_limit, threads=args.threads)
            res = solve_benders(inst, cfg)
        elif args.method == "base-bd-heavy":
            cfg = SolveConfig.base_bd(embed_heavy_direction=True, time_limit=args.time_limit, threads=args.threads)
            res = solve_benders(inst, cfg)
        elif args.method == "base-bd-firstseg":
            cfg = SolveConfig.base_bd(use_first_segment_strengthening=True, time_limit=args.time_limit, threads=args.threads)
            res = solve_benders(inst, cfg)
        elif args.method == "ebd":
            cfg = SolveConfig.ebd(time_limit=args.time_limit, threads=args.threads)
            res = solve_benders(inst, cfg)
        else:
            cfg = SolveConfig.l_ebd(time_limit=args.time_limit, threads=args.threads)
            res = solve_benders(inst, cfg)

        valid_s = "--"
        if res.objective is not None:
            rep = validate_solution(inst, res, cfg)
            valid_s = "OK" if rep.feasible else "FAIL"
        obj_s = f"{res.objective:9.1f}" if res.objective is not None else f"{'--':>9s}"
        lb_s = f"{res.lower_bound:9.1f}" if res.lower_bound is not None else f"{'--':>9s}"
        gap_s = f"{res.mip_gap*100:5.2f}%" if res.mip_gap is not None else f"{'--':>6s}"
        print(f"{code:10s} | {args.method:16s} | {res.status:10s} | {obj_s} | {lb_s} | {gap_s} | {res.runtime_s:5.1f}s | {valid_s:>5s}")


if __name__ == "__main__":
    main()

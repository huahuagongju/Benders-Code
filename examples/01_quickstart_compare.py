"""Example 01: Quickstart comparison across all algorithmic configurations on 30-3-A.

Demonstrates:
  1. Base-Gurobi (Chapter 3 compact Queue-Flow monolithic MILP)
  2. Base-BD (Section 4.1 classical Partial Benders)
  3. Base-BD + Heavy-Direction Embedding (Section 4.3)
  4. Base-BD + First-Segment Strengthening (Section 4.3.1, Prop. 4.1)
  5. EBD (Queue-Flow + Dispatch-Path DAG + Capacity-Consistency + Thm. 4.5 Bus Projection)
  6. L-EBD (EBD + PyTorch MLP Initializer + Two-Phase Likelihood Reduction)

Every returned solution is independently verified by `validate_solution()`.
"""

from pathlib import Path

from mcth import SolveConfig, load_instance, validate_solution
from mcth.decomposition import solve_benders, train_offline_learning_bundle
from mcth.models import solve_monolithic

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    inst = load_instance(ROOT / "data" / "instances" / "30-3-A.json")
    print(f"=== MCTH Quickstart Algorithmic Comparison on {inst.code} ===\n")

    # Offline training on strictly disjoint instances (zero data leakage)
    train_insts = [load_instance(ROOT / "data" / "instances" / f"{c}.json") for c in ("30-3-B", "30-5-A")]
    bundle = train_offline_learning_bundle(train_insts, SolveConfig.l_ebd(), solve_time_limit=15.0)

    configs = [
        ("Base-Gurobi (QF)", None, SolveConfig(time_limit=30.0)),
        ("Base-BD", "benders", SolveConfig.base_bd(time_limit=20.0)),
        ("Base-BD + HeavyDir", "benders", SolveConfig.base_bd(embed_heavy_direction=True, time_limit=20.0)),
        ("Base-BD + FirstSeg", "benders", SolveConfig.base_bd(use_first_segment_strengthening=True, time_limit=20.0)),
        ("EBD (Exact Full)", "benders", SolveConfig.ebd(time_limit=30.0)),
        ("L-EBD (Two-Phase)", "l_ebd", SolveConfig.l_ebd(time_limit=30.0, phase1_time_limit=2.0)),
    ]

    header = f"{'Method':22s} | {'Status':10s} | {'Objective':>10s} | {'LB':>10s} | {'Gap':>7s} | {'Time(s)':>7s} | {'Valid':>5s}"
    print(header)
    print("-" * len(header))

    for label, kind, cfg in configs:
        if kind is None:
            res = solve_monolithic(inst, cfg, formulation="queue_flow")
        elif kind == "l_ebd":
            res = solve_benders(inst, cfg, learning_bundle=bundle)
        else:
            res = solve_benders(inst, cfg)
        valid_str = "--"
        if res.objective is not None:
            rep = validate_solution(inst, res, cfg)
            valid_str = "OK" if rep.feasible else "FAIL"
        obj_s = f"{res.objective:10.2f}" if res.objective is not None else f"{'--':>10s}"
        lb_s = f"{res.lower_bound:10.2f}" if res.lower_bound is not None else f"{'--':>10s}"
        gap_s = f"{res.mip_gap * 100:6.2f}%" if res.mip_gap is not None else f"{'--':>7s}"
        print(f"{label:22s} | {res.status:10s} | {obj_s} | {lb_s} | {gap_s} | {res.runtime_s:7.2f} | {valid_str:>5s}")


if __name__ == "__main__":
    main()

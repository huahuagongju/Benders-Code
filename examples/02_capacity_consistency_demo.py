"""Example 02: Capacity-Consistency Valid Inequalities (Section 4.2, Prop. 1-2, Thm. 1, [SEP]).

Part A: Reproduces Paper Example 1 (`data/toy_example1.json`) showing how a fractional
        50/50 mixture of capacities 4 and 8 satisfies every station's average capacity (6)
        yet violates the Capacity-Consistency cut (12 > 11).
Part B: Demonstrates the MIP speedup from Master-Problem Convex-Hull Overflow Cuts on `60-3-A`.
"""

import json
from pathlib import Path

from mcth import SolveConfig, load_instance
from mcth.cuts.capacity_consistency import compute_support_function, solve_separation_lp
from mcth.decomposition import solve_benders

ROOT = Path(__file__).resolve().parents[1]


def demo_paper_example_1() -> None:
    print("=== Part A: Reproducing Paper Section 4.2, Example 1 ===")
    ex = json.loads((ROOT / "data" / "toy_example1.json").read_text(encoding="utf-8"))
    demands = [od["demand"] for od in ex["od_pairs"]]
    seg_lists = [od["segments"] for od in ex["od_pairs"]]
    b_bar = [od["fractional_boarding"] for od in ex["od_pairs"]]
    seg_ids = list(range(ex["stations"] - 1))
    caps = ex["candidate_capacities"]
    x_bar = ex["fractional_x"]

    s4 = compute_support_function(demands, seg_lists, seg_ids, 4.0, [1.0] * len(demands))
    s8 = compute_support_function(demands, seg_lists, seg_ids, 8.0, [1.0] * len(demands))
    print(f"  sigma(4, w=1) = {s4:.1f} (expected 8.0), sigma(8, w=1) = {s8:.1f} (expected 14.0)")
    print(f"  LHS = {sum(b_bar):.1f} > RHS = 0.5*{s4:.1f} + 0.5*{s8:.1f} = {0.5 * s4 + 0.5 * s8:.1f}")

    viol, w_star, sigmas = solve_separation_lp(demands, seg_lists, seg_ids, caps, x_bar, b_bar)
    print(f"  Exact [SEP] LP: violation = {viol:.4f}, w* = {[round(v, 3) for v in w_star]}, sigmas = {sigmas}\n")


def demo_mip_impact() -> None:
    print("=== Part B: Convex-Hull Capacity-Consistency Cuts Impact on 60-3-A ===")
    inst = load_instance(ROOT / "data" / "instances" / "60-3-A.json")
    for label, use_cc in (("EBD without CC cuts", False), ("EBD with CC cuts", True)):
        cfg = SolveConfig.ebd(use_capacity_consistency=use_cc, time_limit=30.0)
        res = solve_benders(inst, cfg)
        gap_s = f"{res.mip_gap * 100:.2f}%" if res.mip_gap is not None else "--"
        print(
            f"  {label:22s} | {res.status:10s} | Obj={res.objective:8.1f} | LB={res.lower_bound:8.1f} "
            f"| Gap={gap_s:>6s} | Time={res.runtime_s:5.2f}s | Nodes={res.nodes:5d} | CC_cuts={res.cc_cuts}"
        )


if __name__ == "__main__":
    demo_paper_example_1()
    demo_mip_impact()

"""Unit tests for Capacity-Consistency Valid Inequalities (Section 4.2, Prop. 1-2, Thm. 1, [SEP])."""

import json
from pathlib import Path

from mcth.cuts.capacity_consistency import compute_support_function, solve_separation_lp

ROOT = Path(__file__).resolve().parents[1]


def test_paper_example_1_exact_violation() -> None:
    """Verify Paper Section 4.2 Example 1: sigma(4,1)=8, sigma(8,1)=14, violation = 12 - 11 = 1."""
    ex = json.loads((ROOT / "data" / "toy_example1.json").read_text(encoding="utf-8"))
    demands = [od["demand"] for od in ex["od_pairs"]]
    seg_lists = [od["segments"] for od in ex["od_pairs"]]
    b_bar = [od["fractional_boarding"] for od in ex["od_pairs"]]
    seg_ids = list(range(ex["stations"] - 1))

    s4 = compute_support_function(demands, seg_lists, seg_ids, 4.0, [1.0] * len(demands))
    s8 = compute_support_function(demands, seg_lists, seg_ids, 8.0, [1.0] * len(demands))
    assert abs(s4 - 8.0) < 1e-6
    assert abs(s8 - 14.0) < 1e-6

    viol, w_star, sigmas = solve_separation_lp(
        demands=demands,
        seg_lists=seg_lists,
        seg_ids=seg_ids,
        candidate_capacities=ex["candidate_capacities"],
        x_bar=ex["fractional_x"],
        b_bar=b_bar,
    )
    assert viol >= 1.0 - 1e-6
    assert w_star is not None and sigmas is not None
    # Verify returned cut actually separates b_bar from sum_n x_bar_n * sigma(nC, w*)
    lhs = sum(w_star[k] * b_bar[k] for k in range(len(b_bar)))
    rhs = sum(ex["fractional_x"][i] * sigmas[c] for i, c in enumerate(ex["candidate_capacities"]))
    assert abs((lhs - rhs) - viol) < 1e-5


def test_integer_feasible_point_never_violated() -> None:
    """Any integer train assignment in P_rt(nC) must produce zero [SEP] violation (Proposition 1)."""
    demands = [1.0, 5.0, 7.0, 2.0]
    seg_lists = [[0], [2], [0, 1], [1, 2]]
    seg_ids = [0, 1, 2]
    # Feasible assignment for capacity 4: (0, 4, 4, 0) -> segment loads (4, 4, 4) <= 4
    viol, w_star, _ = solve_separation_lp(
        demands=demands,
        seg_lists=seg_lists,
        seg_ids=seg_ids,
        candidate_capacities=[4.0, 8.0],
        x_bar=[1.0, 0.0],
        b_bar=[0.0, 4.0, 4.0, 0.0],
    )
    assert viol <= 1e-6
    assert w_star is None

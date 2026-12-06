"""Unit tests for Exact Conditional Feeder-Bus Optimization (Theorem 4.5 & Proposition DP)."""

from pathlib import Path

from mcth import load_instance
from mcth.cuts.conditional_bus import (
    precompute_per_release_bounds,
    solve_bus_dp_nonbinding,
    solve_bus_mincut_exact,
    solve_conditional_bus,
)
from mcth.evaluator import evaluate_bus_schedule

ROOT = Path(__file__).resolve().parents[1]


def test_thm45_mincut_integrality_and_dp_agreement() -> None:
    """Verify Theorem 4.5 LP has zero fractionality and matches exact DP and chronological replay."""
    inst = load_instance(ROOT / "data" / "instances" / "30-3-A.json")
    # Synthetic realistic hub releases every 3 minutes
    hub_releases = {t + inst.offset["UP"]: 2.5 for t in range(2, inst.horizon, 3)}

    sol = solve_conditional_bus(inst, hub_releases, holding=3, bus_weight=1.0)
    replay_wait, unserved = evaluate_bus_schedule(inst, sol.schedules, hub_releases)
    assert unserved < 1e-6
    assert abs(sol.total_cost - replay_wait) < 1e-4

    # Force Theorem 4.5 min-cut LP directly on the first line and confirm 0.00% fractionality
    line = next(iter(inst.lines.keys()))
    data = inst.lines[line]
    windows = inst.candidate_bus_windows(line, holding=3)
    walking = inst.walking_pmf(False)
    latest_t = max(windows[-1][-1], max(hub_releases) + max(walking))
    arr_vec = [0.0] * (latest_t + 1)
    for r_t, mass in hub_releases.items():
        for lag, prob in walking.items():
            if r_t + lag <= latest_t:
                arr_vec[r_t + lag] += float(data["share"]) * mass * prob

    v_dp, _ = solve_bus_dp_nonbinding(arr_vec, windows, int(data["minimum_gap"]))
    v_mc, _sched_mc, max_frac = solve_bus_mincut_exact(
        arr_vec, windows, int(data["minimum_gap"]), float(inst.bus_capacity)
    )
    assert max_frac < 1e-6
    assert abs(v_dp - v_mc) < 1e-4


def test_thm45_mincut_binding_capacity_integrality() -> None:
    """Verify Theorem 4.5 min-cut LP remains 100% integral and exact when bus capacity binds."""
    # 2 trips, windows [2,3,4] and [7,8,9], bus_cap = 5, arrivals = 7 by t=3 -> capacity binds!
    windows = [[2, 3, 4], [7, 8, 9]]
    arr_vec = [0.0, 2.0, 3.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]  # total 8 <= 2*5=10
    v_mc, sched_mc, max_frac = solve_bus_mincut_exact(arr_vec, windows, min_gap=4, bus_capacity=5.0)
    assert max_frac < 1e-6
    assert len(sched_mc) == 2
    assert sched_mc[1] - sched_mc[0] >= 4

    # Check exactness against brute-force enumeration of all feasible integer pairs (d0, d1)
    best_bf = float("inf")
    for d0 in windows[0]:
        for d1 in windows[1]:
            if d1 - d0 < 4:
                continue
            q, w = 0.0, 0.0
            for t in range(len(arr_vec)):
                q += arr_vec[t]
                if t == d0 or t == d1:
                    q -= min(q, 5.0)
                w += q
            if q <= 1e-9:
                best_bf = min(best_bf, w)
    assert abs(v_mc - best_bf) < 1e-5


def test_per_release_lower_bound_validity() -> None:
    """Verify sum_r c_min[r] * R_r <= V_bus*(R) for any hub release vector."""
    inst = load_instance(ROOT / "data" / "instances" / "30-3-A.json")
    hub_releases = {t + inst.offset["UP"]: 3.0 for t in range(2, inst.horizon, 3)}
    c_min, _c_max, _ = precompute_per_release_bounds(inst, holding=3, bus_weight=1.0)
    sol = solve_conditional_bus(inst, hub_releases, holding=3, bus_weight=1.0)
    lb = sum(c_min[r] * m for r, m in hub_releases.items() if r in c_min)
    assert lb <= sol.total_cost + 1e-5

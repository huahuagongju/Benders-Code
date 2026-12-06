"""Candidate timetable grid generation and chronological evaluation (Appendix C.1).

Implements the candidate construction rules described in Appendix C.1 of the manuscript:
  - Generates periodic and offset metro timetable candidates over admissible headways
    and initial train compositions;
  - Assigns metro passengers chronologically (longest OD spans first within each minute)
    and trims train compositions to the smallest feasible size accommodating peak segment loads;
  - Evaluates exact optimal feeder-bus departures via Theorem 4.5 conditional bus optimization;
  - Checks all original metro headway, fleet cycle, and terminal clearing constraints.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import gurobipy as gp
from gurobipy import GRB
import numpy as np

from mcth.cuts.conditional_bus import solve_conditional_bus
from mcth.data import Instance, SolveConfig, direction, segments, train_operating_cost


@dataclass
class CandidateEvaluation:
    """One evaluated candidate timetable with exact feasibility and cost labels."""

    headway: int
    offset: int
    init_cars: int
    rail_schedule: dict[int, int]
    bus_schedule: dict[str, list[int]]
    hub_releases: dict[int, float]
    feasible: bool
    operating_cost: float
    metro_wait_cost: float
    bus_wait_cost: float
    total_cost: float
    feature_vector: np.ndarray


def _extract_candidate_features(
    instance: Instance,
    config: SolveConfig,
    headway: int,
    offset: int,
    init_cars: int,
    rail_schedule: dict[int, int],
) -> np.ndarray:
    """Construct fixed-dimension normalized instance + candidate feature vector."""
    H = instance.horizon
    summary = instance.demand_summary()
    up_tot = sum(summary["all_by_side"]["UP"])
    dn_tot = sum(summary["all_by_side"]["DOWN"])
    hub_tot = sum(summary["hub_total"])
    peak_seg = max(
        (max(row) for row in summary["seg_arr"]),
        default=0.0,
    )
    n_trains = len(rail_schedule)
    tot_cars = sum(rail_schedule.values())
    mean_cars = tot_cars / max(1, n_trains)

    # 4-bin temporal demand profile + 4-bin train supply profile (scale-invariant across horizons)
    demand_bins = np.zeros(4, dtype=np.float32)
    supply_bins = np.zeros(4, dtype=np.float32)
    for t in range(H):
        b = min(3, int(4 * t / H))
        demand_bins[b] += summary["all_by_side"]["UP"][t] + summary["all_by_side"]["DOWN"][t]
        supply_bins[b] += rail_schedule.get(t, 0) * instance.rail_car_capacity
    demand_bins = demand_bins / max(1.0, up_tot + dn_tot)
    supply_bins = supply_bins / max(1.0, float(tot_cars * instance.rail_car_capacity))

    scalars = np.array(
        [
            H / 120.0,
            instance.rail_minimum_gap / 6.0,
            headway / 10.0,
            offset / 10.0,
            init_cars / float(config.max_cars),
            n_trains / max(1.0, H / float(instance.rail_minimum_gap)),
            mean_cars / float(config.max_cars),
            up_tot / 10000.0,
            dn_tot / 10000.0,
            hub_tot / 5000.0,
            peak_seg / float(instance.rail_car_capacity * config.max_cars),
            config.holding / 5.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([scalars, demand_bins, supply_bins])


def evaluate_candidate_fast(
    instance: Instance,
    config: SolveConfig,
    headway: int,
    offset: int,
    init_cars: int,
) -> CandidateEvaluation:
    """Assign passengers chronologically, trim compositions, and evaluate exact bus cost."""
    H = instance.horizon
    gap = instance.rail_minimum_gap
    cap = instance.rail_car_capacity
    S = instance.n_segments_per_dir
    op_w, me_w, bu_w = config.weights

    # Build right-anchored headway-feasible dispatch ticks ensuring H - 1 is served
    ticks_set = set(range(offset, H, max(gap, headway)))
    ticks_set.add(H - 1)
    # Remove any tick in [H - gap, H - 2] that violates headway with H - 1
    ticks = sorted(t for t in ticks_set if not (H - gap <= t < H - 1))
    # Enforce minimum gap greedily from left to right (keeping H - 1)
    clean_ticks: list[int] = []
    for t in ticks:
        if not clean_ticks or t - clean_ticks[-1] >= gap:
            clean_ticks.append(t)
    if clean_ticks[-1] != H - 1:
        while clean_ticks and (H - 1) - clean_ticks[-1] < gap:
            clean_ticks.pop()
        clean_ticks.append(H - 1)

    # Group demand by arrival minute, ordered by longest OD span first (Appendix C.1)
    arr_by_t: dict[int, list[tuple[int, int, float, tuple[int, ...]]]] = defaultdict(list)
    for o, d, m, mass in instance.demand:
        if mass > 1e-12:
            arr_by_t[m].append((o, d, mass, tuple(segments(o, d, instance.stations))))
    for m in arr_by_t:
        arr_by_t[m].sort(key=lambda r: (-len(r[3]), r[0], r[1]))

    tick_set = set(clean_ticks)
    waiting_batches: list[list] = []  # [o, d, arr_m, rem_mass, link]
    metro_wait = 0.0
    hub_releases: dict[int, float] = defaultdict(float)
    trimmed_rail: dict[int, int] = {}

    for t in range(H):
        for o, d, mass, link in arr_by_t.get(t, ()):
            waiting_batches.append([o, d, t, mass, link])
        if t in tick_set:
            # Determine available capacity at t (use max_cars at terminal H-1 if needed for feasibility)
            max_cap_t = float((config.max_cars if t == H - 1 else init_cars) * cap)
            seg_load = [0.0] * (2 * S)
            next_batches = []
            # Sort waiting batches chronologically, longest OD span first
            waiting_batches.sort(key=lambda r: (r[2], -len(r[4]), r[0], r[1]))
            for batch in waiting_batches:
                o, d, arr_m, rem, link = batch
                avail = min(max_cap_t - seg_load[s] for s in link)
                boarded = min(rem, max(0.0, avail))
                if boarded > 1e-12:
                    for s in link:
                        seg_load[s] += boarded
                    metro_wait += (t - arr_m) * boarded
                    if d == instance.hub:
                        off = instance.offset[direction(o, d)]
                        hub_releases[t + off] += instance.transfer_fraction * boarded
                left = rem - boarded
                if left > 1e-9:
                    batch[3] = left
                    next_batches.append(batch)
            waiting_batches = next_batches
            peak_ld = max(seg_load)
            if peak_ld > 1e-9:
                cars_needed = max(1, min(config.max_cars, math.ceil(peak_ld / cap - 1e-9)))
                trimmed_rail[t] = cars_needed

    unserved_metro = sum(b[3] for b in waiting_batches)
    feasible = unserved_metro <= 1e-5

    # Verify rolling-stock cycle fleet constraint
    if feasible:
        for t in range(H):
            used = sum(
                trimmed_rail.get(s, 0) for s in range(max(0, t - instance.rail_cycle + 1), t + 1)
            )
            if used > instance.occupancy:
                feasible = False
                break

    op_cost = op_w * sum(train_operating_cost(n, cap) for n in trimmed_rail.values())
    mw_cost = me_w * metro_wait
    if feasible:
        bus_sol = solve_conditional_bus(
            instance,
            dict(hub_releases),
            holding=config.holding,
            bus_weight=bu_w,
            use_mean_walking=config.use_mean_walking,
        )
        if not math.isfinite(bus_sol.total_cost):
            feasible = False
            bw_cost = float("inf")
            bus_sched = {}
        else:
            bw_cost = bus_sol.total_cost
            bus_sched = bus_sol.schedules
    else:
        bw_cost = float("inf")
        bus_sched = {}

    total = (op_cost + mw_cost + bw_cost) if feasible else float("inf")
    feat = _extract_candidate_features(instance, config, headway, offset, init_cars, trimmed_rail)
    return CandidateEvaluation(
        headway=headway,
        offset=offset,
        init_cars=init_cars,
        rail_schedule=trimmed_rail,
        bus_schedule=bus_sched,
        hub_releases=dict(hub_releases),
        feasible=feasible,
        operating_cost=op_cost,
        metro_wait_cost=mw_cost,
        bus_wait_cost=bw_cost,
        total_cost=total,
        feature_vector=feat,
    )


def generate_candidate_grid(
    instance: Instance,
    config: SolveConfig,
) -> list[CandidateEvaluation]:
    """Generate and evaluate the Appendix C.1 candidate timetable grid."""
    gap = instance.rail_minimum_gap
    headways = sorted(set(range(gap, min(gap + 6, 10))))
    init_car_choices = sorted(set(c for c in (2, 3, 4, 5, config.max_cars) if 1 <= c <= config.max_cars))

    seen_keys: set[tuple[int, int, int]] = set()
    results: list[CandidateEvaluation] = []
    for hw in headways:
        offsets = sorted(set([0, hw // 2, max(0, hw - 1)]))
        for off in offsets:
            for cars in init_car_choices:
                key = (hw, off, cars)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                results.append(evaluate_candidate_fast(instance, config, hw, off, cars))
    return results


def repair_timetable_rep(
    instance: Instance,
    config: SolveConfig,
    log_probs_x: np.ndarray,
) -> dict[int, int]:
    """Solve operational feasibility repair problem [REP] (Section 4.3.2, Eq. eq:mlp-repair).

    Given predicted log-probabilities log_probs_x[t, n] for n in {0, 1, ..., max_cars}
    (where n = 0 means no dispatch), returns the highest-likelihood operationally feasible
    metro timetable satisfying headway, fleet cycle, and terminal clearing constraints.
    """
    H = instance.horizon
    gap = instance.rail_minimum_gap
    max_cars = config.max_cars

    with gp.Model("mlp_rep_repair") as m:
        m.Params.OutputFlag = 0
        m.Params.Threads = 1
        x = m.addVars(range(H), range(1, max_cars + 1), vtype=GRB.BINARY)
        y = m.addVars(range(H), vtype=GRB.BINARY)
        for t in range(H):
            m.addConstr(y[t] == x.sum(t, "*"))
        y[H - 1].LB = 1.0
        for t in range(H - gap + 1):
            m.addConstr(gp.quicksum(y[s] for s in range(t, t + gap)) <= 1.0)
        for t in range(H):
            m.addConstr(
                gp.quicksum(
                    n * x[s, n]
                    for s in range(max(0, t - instance.rail_cycle + 1), t + 1)
                    for n in range(1, max_cars + 1)
                )
                <= instance.occupancy
            )
        obj = gp.quicksum(
            float(log_probs_x[t, 0]) * (1.0 - y[t])
            + gp.quicksum(float(log_probs_x[t, n]) * x[t, n] for n in range(1, max_cars + 1))
            for t in range(H)
        )
        m.setObjective(obj, GRB.MAXIMIZE)
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            return {t: max_cars for t in range(H - 1, -1, -gap)}
        return {t: n for (t, n), v in x.items() if v.X > 0.5}

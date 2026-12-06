"""Candidate timetable grid generation and chronological evaluation (Appendix C.1).

Implements the candidate construction rules described in Appendix C.1 of the manuscript:
  - Builds lightweight candidate specifications (`CandidateSpec`) and O(1) pre-simulation
    features so the offline-trained MLP can rank all candidates in milliseconds before
    evaluating only the top-K candidates with the chronological simulator;
  - Assigns metro passengers chronologically (longest OD spans first within each minute)
    and trims train compositions to the smallest feasible size accommodating peak segment loads;
  - Evaluates exact optimal feeder-bus departures via Theorem 4.5 conditional bus optimization;
  - Checks all original metro headway, fleet cycle, and terminal clearing constraints.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any

import gurobipy as gp
from gurobipy import GRB
import numpy as np

from mcth.cuts.conditional_bus import solve_conditional_bus
from mcth.data import Instance, SolveConfig, direction, segments, train_operating_cost


@dataclass(frozen=True)
class CandidateSpec:
    """Lightweight pre-simulation candidate timetable specification."""

    headway: int
    offset: int
    init_cars: int
    ticks: tuple[int, ...]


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


def build_candidate_ticks(horizon: int, min_gap: int, headway: int, offset: int) -> tuple[int, ...]:
    """Build right-anchored headway-feasible dispatch ticks ensuring H - 1 is served."""
    ticks_set = set(range(offset, horizon, max(min_gap, headway)))
    ticks_set.add(horizon - 1)
    ticks = sorted(t for t in ticks_set if not (horizon - min_gap <= t < horizon - 1))
    clean_ticks: list[int] = []
    for t in ticks:
        if not clean_ticks or t - clean_ticks[-1] >= min_gap:
            clean_ticks.append(t)
    if clean_ticks[-1] != horizon - 1:
        while clean_ticks and (horizon - 1) - clean_ticks[-1] < min_gap:
            clean_ticks.pop()
        clean_ticks.append(horizon - 1)
    return tuple(clean_ticks)


def generate_candidate_specs(instance: Instance, config: SolveConfig) -> list[CandidateSpec]:
    """Generate the Appendix C.1 candidate timetable specifications (no simulation yet)."""
    H = instance.horizon
    gap = instance.rail_minimum_gap
    headways = sorted(set(range(gap, min(gap + 6, 10))))
    init_car_choices = sorted(set(c for c in (2, 3, 4, 5, config.max_cars) if 1 <= c <= config.max_cars))

    seen: set[tuple[tuple[int, ...], int]] = set()
    specs: list[CandidateSpec] = []
    for hw in headways:
        offsets = sorted(set([0, hw // 2, max(0, hw - 1)]))
        for off in offsets:
            ticks = build_candidate_ticks(H, gap, hw, off)
            for cars in init_car_choices:
                key = (ticks, cars)
                if key in seen:
                    continue
                seen.add(key)
                specs.append(CandidateSpec(headway=hw, offset=off, init_cars=cars, ticks=ticks))
    return specs


def extract_raw_candidate_features(
    instance: Instance,
    config: SolveConfig,
    spec: CandidateSpec,
    summary: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute O(1) pre-simulation normalized feature vector for MLP candidate ranking.

    Depends ONLY on the instance demand profile and the candidate specification (headway,
    offset, init_cars, ticks), requiring zero passenger simulation so all candidates can be
    scored in a single ~1 ms neural-network forward pass.
    """
    H = instance.horizon
    cap = instance.rail_car_capacity
    S = instance.n_segments_per_dir
    if summary is None:
        summary = instance.demand_summary()

    up_arr = summary["all_by_side"]["UP"]
    dn_arr = summary["all_by_side"]["DOWN"]
    up_tot = sum(up_arr)
    dn_tot = sum(dn_arr)
    hub_tot = sum(summary["hub_total"])
    seg_arr = summary["seg_arr"]

    # Analytical uncapacitated waiting time + peak interval segment load over spec.ticks
    est_wait = 0.0
    max_load_ratio = 0.0
    overload_intervals = 0
    nominal_cap = float(spec.init_cars * cap)
    prev = -1
    for b in spec.ticks:
        for m in range(prev + 1, b + 1):
            est_wait += (b - m) * (up_arr[m] + dn_arr[m])
        # Peak segment arrival in (prev, b]
        peak_int = 0.0
        for s in range(2 * S):
            seg_sum = sum(seg_arr[m][s] for m in range(prev + 1, b + 1))
            if seg_sum > peak_int:
                peak_int = seg_sum
        cap_b = float((config.max_cars if b == H - 1 else spec.init_cars) * cap)
        ratio = peak_int / max(1.0, cap_b)
        if ratio > max_load_ratio:
            max_load_ratio = ratio
        if ratio > 1.0:
            overload_intervals += 1
        prev = b

    n_trains = len(spec.ticks)
    est_op = n_trains * train_operating_cost(spec.init_cars, cap)

    # 4-bin temporal demand profile + 4-bin nominal supply profile
    demand_bins = np.zeros(4, dtype=np.float32)
    supply_bins = np.zeros(4, dtype=np.float32)
    for t in range(H):
        b = min(3, int(4 * t / H))
        demand_bins[b] += up_arr[t] + dn_arr[t]
    for t in spec.ticks:
        b = min(3, int(4 * t / H))
        supply_bins[b] += nominal_cap
    demand_bins = demand_bins / max(1.0, up_tot + dn_tot)
    supply_bins = supply_bins / max(1.0, float(n_trains * nominal_cap))

    scalars = np.array(
        [
            H / 120.0,
            instance.rail_minimum_gap / 6.0,
            spec.headway / 10.0,
            spec.offset / 10.0,
            spec.init_cars / float(config.max_cars),
            n_trains / max(1.0, H / float(instance.rail_minimum_gap)),
            est_op / 50000.0,
            est_wait / 50000.0,
            max_load_ratio,
            overload_intervals / max(1.0, float(n_trains)),
            up_tot / 10000.0,
            dn_tot / 10000.0,
            hub_tot / 5000.0,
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
    summary: dict[str, Any] | None = None,
    arr_by_t: dict[int, list[tuple[int, int, float, tuple[int, ...]]]] | None = None,
) -> CandidateEvaluation:
    """Assign passengers chronologically, trim compositions, and evaluate exact bus cost."""
    H = instance.horizon
    gap = instance.rail_minimum_gap
    cap = instance.rail_car_capacity
    S = instance.n_segments_per_dir
    op_w, me_w, bu_w = config.weights

    ticks = build_candidate_ticks(H, gap, headway, offset)
    spec = CandidateSpec(headway=headway, offset=offset, init_cars=init_cars, ticks=ticks)
    if summary is None:
        summary = instance.demand_summary()

    if arr_by_t is None:
        arr_by_t = defaultdict(list)
        for o, d, m, mass in instance.demand:
            if mass > 1e-12:
                arr_by_t[m].append((o, d, mass, tuple(segments(o, d, instance.stations))))
        for m in arr_by_t:
            arr_by_t[m].sort(key=lambda r: (-len(r[3]), r[0], r[1]))

    tick_set = set(ticks)
    waiting_batches: list[list] = []  # [o, d, arr_m, rem_mass, link]
    metro_wait = 0.0
    hub_releases: dict[int, float] = defaultdict(float)
    trimmed_rail: dict[int, int] = {}

    for t in range(H):
        for o, d, mass, link in arr_by_t.get(t, ()):
            waiting_batches.append([o, d, t, mass, link])
        if t in tick_set:
            max_cap_t = float((config.max_cars if t == H - 1 else init_cars) * cap)
            seg_load = [0.0] * (2 * S)
            next_batches = []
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
    feat = extract_raw_candidate_features(instance, config, spec, summary=summary)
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
    """Generate and evaluate the Appendix C.1 candidate timetable grid (for offline training)."""
    summary = instance.demand_summary()
    arr_by_t: dict[int, list[tuple[int, int, float, tuple[int, ...]]]] = defaultdict(list)
    for o, d, m, mass in instance.demand:
        if mass > 1e-12:
            arr_by_t[m].append((o, d, mass, tuple(segments(o, d, instance.stations))))
    for m in arr_by_t:
        arr_by_t[m].sort(key=lambda r: (-len(r[3]), r[0], r[1]))

    specs = generate_candidate_specs(instance, config)
    return [
        evaluate_candidate_fast(
            instance, config, sp.headway, sp.offset, sp.init_cars, summary=summary, arr_by_t=arr_by_t
        )
        for sp in specs
    ]


def repair_timetable_rep(
    instance: Instance,
    config: SolveConfig,
    log_probs_x: np.ndarray,
) -> dict[int, int]:
    """Solve operational feasibility repair problem [REP] (Section 4.3.2, Eq. eq:mlp-repair)."""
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

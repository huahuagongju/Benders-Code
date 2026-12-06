r"""Waiting-Time Lower-Bound Valid Inequalities via Consecutive Train Departures.

Core Paper Formulation (Proposition 3):
  Under minimum departure headway H and full-service terminal clearing (y_{T-1} = 1
  when positive demand arrives at the final period T - 1), any feasible metro dispatch
  timetable forms a unique unit path of consecutive train departures from a dummy
  start node (-1) to the terminal period (T - 1) on the directed acyclic graph:
      E = {(-1, b) : b in T} U {(a, b) : a, b in T, b - a >= H}.

  Continuous arc variables zeta_{a,b} in [0, 1] are uniquely forced into {0, 1} by any
  integer timetable x, yielding precomputed waiting-time lower bounds W(a, b) and W_r(a, b)
  without introducing extra binary variables.

Exact Implementation Strengthenings (optional, enabled by default in EBD/L-EBD):
  - `enable_arc_pruning`: Automatically guarded by a certified nonbinding-fleet check;
    prunes long arcs (a, b) with b - a >= 2H whenever inserting a 1-car train strictly
    reduces total cost.
  - `add_overflow_proxy`: Adds compact scalar segment-overflow variables ov[t, s] >= 0
    (ov[t, s] >= ov[t-1, s] + d[t, s] - seats[t]) so capacity bottlenecks and Section 4.2
    convex-hull capacity-consistency cuts can be projected directly into the master LP.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Callable

import gurobipy as gp

from mcth.data import Instance, SolveConfig, train_operating_cost


def make_prefix_wait(arr_by_minute: list[float]) -> tuple[list[float], Callable[[int, int], float]]:
    """Return (prefix_sum_p0, W(a, b)) in O(T) preprocessing and O(1) query time."""
    H = len(arr_by_minute)
    p0 = [0.0] * (H + 1)
    p1 = [0.0] * (H + 1)
    for m in range(H):
        p0[m + 1] = p0[m] + arr_by_minute[m]
        p1[m + 1] = p1[m] + m * arr_by_minute[m]

    def wait_on_arc(a: int, b: int) -> float:
        lo = a + 1
        return b * (p0[b + 1] - p0[lo]) - (p1[b + 1] - p1[lo])

    return p0, wait_on_arc


@dataclass
class DispatchDAG:
    """Consecutive-departure path variables, precomputed waiting functionals, and optional ov."""

    arcs: dict[tuple[int, int], gp.Var]
    in_arc_pairs: dict[int, list[tuple[int, gp.Var]]]
    seg_prefix: list[list[float]]
    W_nh_up: Callable[[int, int], float]
    W_nh_dn: Callable[[int, int], float]
    W_all_up: Callable[[int, int], float]
    W_all_dn: Callable[[int, int], float]
    W_hub: Callable[[int, int], float]
    W_seg: list[Callable[[int, int], float]]
    ov: dict[tuple[int, int], gp.Var]


def add_dispatch_dag(
    model: gp.Model,
    instance: Instance,
    config: SolveConfig,
    x: dict[tuple[int, int], gp.Var],
    y: dict[int, gp.Var],
    seats: dict[int, gp.LinExpr],
    enable_arc_pruning: bool = True,
    add_overflow_proxy: bool = True,
) -> DispatchDAG:
    """Build the consecutive-departure path DAG (Proposition 3) and optional exact strengthenings."""
    H = instance.horizon
    gap = instance.rail_minimum_gap
    cap = instance.rail_car_capacity
    S = instance.n_segments_per_dir
    op_w, me_w, _bu_w = config.weights
    summary = instance.demand_summary()

    # Terminal clearing boundary: if demand arrives at H - 1, final train must depart at H - 1,
    # which by minimum headway excludes departures in [H - gap, H - 2].
    last_m_demand = sum(mass for _o, _d, m, mass in instance.demand if m == H - 1)
    if last_m_demand > 1e-12:
        y[H - 1].LB = 1.0
        for t in range(max(0, H - gap), H - 1):
            y[t].UB = 0.0
            for n in range(1, config.max_cars + 1):
                x[t, n].UB = 0.0

    _, W_nh_up = make_prefix_wait(summary["nonhub_by_side"]["UP"])
    _, W_nh_dn = make_prefix_wait(summary["nonhub_by_side"]["DOWN"])
    _, W_all_up = make_prefix_wait(summary["all_by_side"]["UP"])
    _, W_all_dn = make_prefix_wait(summary["all_by_side"]["DOWN"])
    _, W_hub = make_prefix_wait(summary["hub_total"])
    nh_up_p0, _ = make_prefix_wait(summary["nonhub_by_side"]["UP"])
    nh_dn_p0, _ = make_prefix_wait(summary["nonhub_by_side"]["DOWN"])
    nh_seg_p0 = [make_prefix_wait([summary["nonhub_seg"][m][s] for m in range(H)])[0] for s in range(2 * S)]

    seg_prefix: list[list[float]] = []
    W_seg: list[Callable[[int, int], float]] = []
    for s in range(2 * S):
        p0, wf = make_prefix_wait([summary["seg_arr"][m][s] for m in range(H)])
        seg_prefix.append(p0)
        W_seg.append(wf)

    # Certified insertion-dominance arc pruning (auto-disabled if rolling-stock fleet can bind)
    max_trains_cycle = math.ceil(instance.rail_cycle / gap)
    fleet_nonbinding = max_trains_cycle * config.max_cars <= instance.occupancy
    one_car_cost = op_w * train_operating_cost(1, cap)

    def is_dominated(a: int, b: int) -> bool:
        if not (enable_arc_pruning and fleet_nonbinding) or b - a < 2 * gap:
            return False
        lo_ins = 0 if a < 0 else a + gap
        hi_ins = b - gap
        if lo_ins > hi_ins:
            return False
        for t_ins in (lo_ins, (lo_ins + hi_ins) // 2, hi_ins):
            dt = b - t_ins
            lo = a + 1
            tot_up = nh_up_p0[t_ins + 1] - nh_up_p0[lo]
            max_up = max((nh_seg_p0[s][t_ins + 1] - nh_seg_p0[s][lo] for s in range(0, S)), default=0.0)
            b_up = tot_up if max_up <= cap else (tot_up * cap / max_up)

            tot_dn = nh_dn_p0[t_ins + 1] - nh_dn_p0[lo]
            max_dn = max((nh_seg_p0[s][t_ins + 1] - nh_seg_p0[s][lo] for s in range(S, 2 * S)), default=0.0)
            b_dn = tot_dn if max_dn <= cap else (tot_dn * cap / max_dn)

            if me_w * dt * (b_up + b_dn) > one_car_cost + 1e-4:
                return True
        return False

    # Construct active DAG arcs
    arcs: dict[tuple[int, int], gp.Var] = {}
    out_arcs: dict[int, list[gp.Var]] = defaultdict(list)
    in_arcs: dict[int, list[gp.Var]] = defaultdict(list)
    in_arc_pairs: dict[int, list[tuple[int, gp.Var]]] = defaultdict(list)

    for b in range(H):
        if (last_m_demand > 1e-12 and H - gap <= b < H - 1) or is_dominated(-1, b):
            continue
        v = model.addVar(lb=0.0, ub=1.0, name=f"zeta_src_{b}")
        arcs[(-1, b)] = v
        out_arcs[-1].append(v)
        in_arcs[b].append(v)
        in_arc_pairs[b].append((-1, v))

    for a in range(H - gap):
        if last_m_demand > 1e-12 and H - gap <= a < H - 1:
            continue
        for b in range(a + gap, H):
            if (last_m_demand > 1e-12 and H - gap <= b < H - 1) or is_dominated(a, b):
                continue
            v = model.addVar(lb=0.0, ub=1.0, name=f"zeta_{a}_{b}")
            arcs[(a, b)] = v
            out_arcs[a].append(v)
            in_arcs[b].append(v)
            in_arc_pairs[b].append((a, v))

    # Unit path flow conservation linked to y[t] = sum_n x[t, n]
    model.addConstr(gp.quicksum(out_arcs[-1]) == 1.0, name="dag_source")
    for t in range(H - 1):
        if last_m_demand > 1e-12 and H - gap <= t < H - 1:
            continue
        model.addConstr(gp.quicksum(in_arcs[t]) == y[t], name=f"dag_in_{t}")
        model.addConstr(gp.quicksum(out_arcs[t]) == y[t], name=f"dag_out_{t}")
    model.addConstr(gp.quicksum(in_arcs[H - 1]) == 1.0, name="dag_sink")

    # Optional scalar segment-overflow proxy ov[t, s] (exact implementation tightening)
    ov: dict[tuple[int, int], gp.Var] = {}
    if add_overflow_proxy:
        seg_arr = summary["seg_arr"]
        for s in range(2 * S):
            if seg_prefix[s][H] <= 1e-12:
                continue
            for t in range(H - 1):
                ov[(t, s)] = model.addVar(lb=0.0, name=f"ov_{t}_{s}")
            for t in range(H):
                prev_ov = ov[(t - 1, s)] if t > 0 else 0.0
                cur_ov = ov[(t, s)] if t < H - 1 else 0.0
                model.addConstr(cur_ov >= prev_ov + seg_arr[t][s] - seats[t], name=f"ov_bal_{t}_{s}")

    return DispatchDAG(
        arcs=arcs,
        in_arc_pairs=in_arc_pairs,
        seg_prefix=seg_prefix,
        W_nh_up=W_nh_up,
        W_nh_dn=W_nh_dn,
        W_all_up=W_all_up,
        W_all_dn=W_all_dn,
        W_hub=W_hub,
        W_seg=W_seg,
        ov=ov,
    )

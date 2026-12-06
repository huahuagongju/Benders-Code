"""Flagship Theoretical Innovation 1: Capacity-Consistency Valid Inequalities (Section 4.2).

Implements the complete polyhedral theory from Section 4.2 of the manuscript plus its
compact master-problem implementation tightening:
  1. Support function sigma_{rt}(c, w) (Eq. eq:cc-support) — maximum weighted passenger load
     a train of capacity c can physically accommodate across all segments simultaneously.
  2. Exact Separation LP [SEP] (Eq. eq:cc-separation-lp) — finds the most violated nonnegative
     weight vector w* in [0, 1]^K for any fractional train-length mixture x_bar, characterizing
     conv(Omega_{rt}) (Propositions 1 & 2, Theorem 1).
  3. Headway-Clique Windowed Queue-Flow [SEP] Separation — lifts Proposition 1 to headway
     cliques W_t = {t - H + 1, ..., t} directly on compact Queue-Flow variables (B, Q).
  4. Exact Implementation Tightening — Master-Problem Convex-Hull Overflow Cuts: projects the
     exact piecewise-linear convex hull of single-train capacity deficits onto the master
     overflow states ov[t, s] without requiring any nonbinding-fleet assumption.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import gurobipy as gp
from gurobipy import GRB

from mcth.data import Instance, SolveConfig, direction, segments
from mcth.models.dispatch_dag import DispatchDAG
from mcth.models.queue_flow import QueueFlowBlock


def compute_support_function(
    demands: Sequence[float],
    seg_lists: Sequence[Sequence[int]],
    seg_ids: Sequence[int],
    capacity: float,
    weights: Sequence[float],
) -> float:
    """Evaluate exact support function sigma_{rt}(capacity, weights) (Eq. eq:cc-support).

        sigma(c, w) = max_{0 <= dy_k <= 1}  sum_k w_k * p_k * dy_k
                      s.t.  sum_{k : s in seg_k} p_k * dy_k <= c,  forall s in seg_ids.
    """
    K = len(demands)
    if K == 0 or capacity <= 1e-12:
        return 0.0

    with gp.Model("cc_support") as sp:
        sp.Params.OutputFlag = 0
        sp.Params.Threads = 1
        dy = sp.addVars(K, lb=0.0, ub=1.0)
        for s in seg_ids:
            terms = [(demands[k], dy[k]) for k in range(K) if s in seg_lists[k]]
            if terms:
                sp.addConstr(gp.LinExpr([c for c, _ in terms], [v for _, v in terms]) <= float(capacity))
        sp.setObjective(gp.quicksum(weights[k] * demands[k] * dy[k] for k in range(K)), GRB.MAXIMIZE)
        sp.optimize()
        return float(sp.ObjVal) if sp.Status == GRB.OPTIMAL else 0.0


def solve_separation_lp(
    demands: Sequence[float],
    seg_lists: Sequence[Sequence[int]],
    seg_ids: Sequence[int],
    candidate_capacities: Sequence[float],
    x_bar: Sequence[float],
    b_bar: Sequence[float],
    tol: float = 1e-5,
) -> tuple[float, list[float] | None, dict[float, float] | None]:
    """Solve the exact Separation LP [SEP] (Section 4.2, Eq. eq:cc-separation-lp)."""
    K = len(demands)
    active_idx = [i for i, xv in enumerate(x_bar) if xv > 1e-7]
    if K == 0 or not active_idx:
        return 0.0, None, None

    with gp.Model("cc_sep_lp") as sep:
        sep.Params.OutputFlag = 0
        sep.Params.Threads = 1
        w = sep.addVars(K, lb=0.0, ub=1.0, name="w")
        mu = sep.addVars(active_idx, K, lb=0.0, name="mu")
        nu = sep.addVars(active_idx, seg_ids, lb=0.0, name="nu")

        for i in active_idx:
            for k in range(K):
                sep.addConstr(mu[i, k] + gp.quicksum(nu[i, s] for s in seg_lists[k]) >= w[k])

        obj = gp.quicksum(b_bar[k] * w[k] for k in range(K))
        for i in active_idx:
            c_i = candidate_capacities[i]
            obj -= x_bar[i] * (
                c_i * gp.quicksum(nu[i, s] for s in seg_ids)
                + gp.quicksum(demands[k] * mu[i, k] for k in range(K))
            )
        sep.setObjective(obj, GRB.MAXIMIZE)
        sep.optimize()

        if sep.Status != GRB.OPTIMAL or sep.ObjVal <= tol:
            return (float(sep.ObjVal) if sep.Status == GRB.OPTIMAL else 0.0), None, None

        viol = float(sep.ObjVal)
        w_star = [float(w[k].X) for k in range(K)]

    sigmas: dict[float, float] = {}
    with gp.Model("cc_sigma_batch") as sp:
        sp.Params.OutputFlag = 0
        sp.Params.Threads = 1
        dy = sp.addVars(K, lb=0.0, ub=1.0)
        cap_constrs = []
        for s in seg_ids:
            terms = [(demands[k], dy[k]) for k in range(K) if s in seg_lists[k]]
            if terms:
                cap_constrs.append(
                    sp.addConstr(gp.LinExpr([c for c, _ in terms], [v for _, v in terms]) <= 1.0)
                )
        sp.setObjective(gp.quicksum(w_star[k] * demands[k] * dy[k] for k in range(K)), GRB.MAXIMIZE)
        sp.update()
        for c_val in candidate_capacities:
            sp.setAttr("RHS", cap_constrs, [float(c_val)] * len(cap_constrs))
            sp.optimize()
            sigmas[c_val] = float(sp.ObjVal)

    return viol, w_star, sigmas


def add_convex_hull_overflow_cuts(
    model: gp.Model,
    instance: Instance,
    config: SolveConfig,
    dag: DispatchDAG,
    x: dict[tuple[int, int], gp.Var],
) -> int:
    """Exact implementation tightening: project Section 4.2 convex-hull capacity consistency
    onto scalar master overflow states ov[t, s] (100% valid, no nonbinding-fleet assumption).
    """
    H = instance.horizon
    gap = instance.rail_minimum_gap
    cap = instance.rail_car_capacity
    S = instance.n_segments_per_dir
    max_cars = config.max_cars
    cuts_added = 0

    for b, pairs in dag.in_arc_pairs.items():
        for s in range(2 * S):
            if dag.seg_prefix[s][H] <= 1e-12:
                continue
            d_vals = [(a, av, dag.seg_prefix[s][b + 1] - dag.seg_prefix[s][a + 1]) for a, av in pairs]
            d_min = min(d for _a, _av, d in d_vals)

            if b == H - 1:
                for k in range(1, max_cars):
                    qual_arcs = [av for _a, av, d_ab in d_vals if d_ab > k * cap + 1e-6]
                    if qual_arcs:
                        model.addConstr(
                            gp.quicksum(x[b, n] for n in range(k + 1, max_cars + 1)) >= gp.quicksum(qual_arcs),
                            name=f"cc_term_{s}_{k}",
                        )
                        cuts_added += 1
                continue

            if d_min > cap + 1e-6:
                model.addConstr(
                    dag.ov[(b, s)]
                    >= gp.quicksum(max(0.0, d_min - n * cap) * x[b, n] for n in range(1, max_cars + 1)),
                    name=f"cc_ov_min_{b}_{s}",
                )
                cuts_added += 1

            for a, av, d_ab in d_vals:
                if d_ab <= cap + 1e-6:
                    continue
                is_peak_seg = all(
                    (dag.seg_prefix[s2][b + 1] - dag.seg_prefix[s2][a + 1]) <= d_ab + 1e-6
                    for s2 in (range(0, S) if s < S else range(S, 2 * S))
                )
                if not is_peak_seg:
                    continue
                for j in range(gap):
                    t_cur = b + j
                    if t_cur >= H - 1:
                        break
                    d_after = dag.seg_prefix[s][t_cur + 1] - dag.seg_prefix[s][b + 1]
                    if j == 0 and d_ab <= d_min + 1e-6:
                        continue
                    model.addConstr(
                        dag.ov[(t_cur, s)]
                        >= gp.quicksum(max(0.0, d_ab - n * cap) * x[b, n] for n in range(1, max_cars + 1))
                        + d_after * av
                        - d_ab * (1.0 - av),
                        name=f"cc_ov_arc_{a}_{b}_{s}_j{j}",
                    )
                    cuts_added += 1

    return cuts_added


def separate_headway_clique_cc(
    model: gp.Model,
    instance: Instance,
    config: SolveConfig,
    x: dict[tuple[int, int], gp.Var],
    qf_block: QueueFlowBlock,
    sides: Sequence[str] = ("UP", "DOWN"),
    max_rounds: int = 2,
    min_viol: float = 2.0,
    max_cuts_per_round: int = 30,
) -> list[tuple[list[int], int, list[tuple[tuple[int, int], float]], dict[int, float]]]:
    """Separate Headway-Clique Windowed Queue-Flow Capacity-Consistency Cuts at the LP relaxation."""
    H = instance.horizon
    gap = instance.rail_minimum_gap
    cap = instance.rail_car_capacity
    S = instance.n_segments_per_dir
    max_cars = config.max_cars
    cand_caps = [float(n * cap) for n in range(1, max_cars + 1)]

    od_by_side: dict[str, list[tuple[int, int]]] = defaultdict(list)
    od_links: dict[tuple[int, int], list[int]] = {}
    for od in sorted(qf_block.od_prefix.keys()):
        od_by_side[direction(od[0], od[1])].append(od)
        od_links[od] = list(segments(od[0], od[1], instance.stations))

    cut_specs: list[tuple[list[int], int, list[tuple[tuple[int, int], float]], dict[int, float]]] = []

    for _rnd in range(max_rounds):
        round_candidates = []
        for t in range(H):
            u_lo = max(0, t - gap + 1)
            W_t = list(range(u_lo, t + 1))
            a = u_lo - 1
            xbar = [sum(float(x[u, n].X) for u in W_t) for n in range(1, max_cars + 1)]
            ans = [n for n in range(1, max_cars + 1) if xbar[n - 1] > 1e-5]
            if sum(xbar) <= 1e-5 or (len(ans) == 1 and xbar[ans[0] - 1] >= 1.0 - 1e-5):
                continue

            for side in sides:
                if not od_by_side[side]:
                    continue
                seg_ids = list(range(0, S)) if side == "UP" else list(range(S, 2 * S))
                active_ods, net_bs, d_wins, links = [], [], [], []
                for od in od_by_side[side]:
                    b_sum = sum(
                        float(qf_block.board[(od[0], od[1], u)].X)
                        for u in W_t
                        if (od[0], od[1], u) in qf_block.board
                    )
                    q_a = (
                        float(qf_block.queue[(od[0], od[1], a)].X)
                        if (a >= 0 and (od[0], od[1], a) in qf_block.queue)
                        else 0.0
                    )
                    net_b = b_sum - q_a
                    d_win = qf_block.od_prefix[od][t + 1] - qf_block.od_prefix[od][a + 1]
                    if net_b > 1e-3 and d_win > 1e-9:
                        active_ods.append(od)
                        net_bs.append(net_b)
                        d_wins.append(d_win)
                        links.append(od_links[od])

                if not active_ods:
                    continue

                viol, w_star, sigmas_cap = solve_separation_lp(
                    demands=d_wins,
                    seg_lists=links,
                    seg_ids=seg_ids,
                    candidate_capacities=cand_caps,
                    x_bar=xbar,
                    b_bar=net_bs,
                    tol=min_viol,
                )
                if w_star is not None and sigmas_cap is not None:
                    od_ws = [(active_ods[k], w_star[k]) for k in range(len(active_ods)) if w_star[k] > 1e-6]
                    sigs_by_n = {n: sigmas_cap[float(n * cap)] for n in range(1, max_cars + 1)}
                    round_candidates.append((viol, W_t, a, od_ws, sigs_by_n))

        if not round_candidates:
            break

        round_candidates.sort(key=lambda item: item[0], reverse=True)
        for _viol, W_t, a, od_ws, sigs_by_n in round_candidates[:max_cuts_per_round]:
            lhs = gp.LinExpr()
            rhs = gp.LinExpr()
            for od, wk in od_ws:
                for u in W_t:
                    if (od[0], od[1], u) in qf_block.board:
                        lhs.addTerms(wk, qf_block.board[(od[0], od[1], u)])
                if a >= 0 and (od[0], od[1], a) in qf_block.queue:
                    rhs.addTerms(wk, qf_block.queue[(od[0], od[1], a)])
            for n in range(1, max_cars + 1):
                for u in W_t:
                    rhs.addTerms(sigs_by_n[n], x[u, n])
            model.addConstr(lhs <= rhs)
            cut_specs.append((W_t, a, od_ws, sigs_by_n))

        model.optimize()
        if model.Status != GRB.OPTIMAL:
            break

    return cut_specs

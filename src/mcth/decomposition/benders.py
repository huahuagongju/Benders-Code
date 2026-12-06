"""Modular Single-Tree & Two-Phase Branch-and-Benders-Cut Solver (Sections 4.1–4.3).

Clean textbook architecture uniting every component in Chapter 4 of the manuscript:
  - Section 4.1: Partial Benders Decomposition (hub passengers in MP; UP/DOWN non-hub
                 Queue-Flow LP subproblems solved in-place inside `cbLazy`).
  - Generalizable Reformulations:
      (1) Compact Queue-Flow State Reformulation (`mcth.models.queue_flow`)
      (2) Dispatch-Path DAG & Exact Waiting Epigraph (`mcth.models.dispatch_dag`)
  - Flagship Innovation 1 (Section 4.2): Capacity-Consistency Valid Inequalities
      (`mcth.cuts.capacity_consistency`: exact [SEP] + implementation convex-hull overflow tightening)
  - Flagship Innovation 2 (Theorem 4.5): Exact Conditional Feeder-Bus Optimization
      (`mcth.cuts.conditional_bus`: exact min-cut / DP projected-bus Benders + PerRel_LB)
  - Section 4.3 Accelerations:
      - Heavy-direction embedding into MP (leaves only 1 direction subproblem)
      - First-Segment Relaxation strengthening (Prop. 4.1)
      - PyTorch MLP initial feasible solution generator (Section 4.3.2)
      - PyTorch Logistic Regression Two-Phase variable reduction (Section 4.3.3)
"""

from __future__ import annotations

from collections import defaultdict
from time import perf_counter
from typing import Sequence

import gurobipy as gp
from gurobipy import GRB
import numpy as np

from mcth.cuts.capacity_consistency import (
    add_convex_hull_overflow_cuts,
    separate_headway_clique_cc,
)
from mcth.cuts.conditional_bus import precompute_per_release_bounds, solve_conditional_bus
from mcth.cuts.first_segment import add_first_segment_strengthening
from mcth.data import Instance, SolveConfig, SolveResult, direction, segments, train_operating_cost
from mcth.learning.likelihood_reduction import (
    VariableLikelihoodModel,
    build_metro_variable_features,
)
from mcth.learning.mlp_initializer import train_and_select_initial_solution
from mcth.models.dispatch_dag import DispatchDAG, add_dispatch_dag
from mcth.models.monolithic import _status_str, build_bus_block
from mcth.models.queue_flow import QueueFlowBlock, QueueFlowSubproblem, add_queue_flow_block


def _method_label(config: SolveConfig) -> str:
    if config.use_mlp_init or config.use_likelihood_reduction:
        return "L-EBD"
    if (
        config.use_dispatch_dag
        or config.use_capacity_consistency
        or config.use_conditional_bus_projection
    ):
        return "EBD"
    if config.embed_heavy_direction:
        return "Base-BD+HeavyDir"
    if config.use_first_segment_strengthening:
        return "Base-BD+FirstSeg"
    return "Base-BD"


def _solve_benders_core(
    instance: Instance,
    config: SolveConfig,
    project_bus: bool,
    initial_rail: dict[int, int] | None,
    phase1_cuts: list[tuple[str, float, list[tuple[int, float]], list[tuple[tuple[int, int, int], float]]]],
    fixed_zero_x: set[tuple[int, int]] | None,
    time_budget: float,
    record_cuts: bool = False,
) -> tuple[SolveResult, list, bool]:
    """Build and solve one Benders Master Problem (used by both single-phase and two-phase runs)."""
    t0 = perf_counter()
    deadline = t0 + time_budget
    H = instance.horizon
    gap = instance.rail_minimum_gap
    cap = instance.rail_car_capacity
    S = instance.n_segments_per_dir
    max_cars = config.max_cars
    op_w, me_w, bu_w = config.weights
    tf = instance.transfer_fraction

    # Determine which non-hub directions stay in subproblems vs embedded in MP (Section 4.3)
    embedded_dir: str | None = instance.heavy_direction() if config.embed_heavy_direction else None
    sp_sides: tuple[str, ...] = tuple(s for s in ("UP", "DOWN") if s != embedded_dir)

    hub_records = [rec for rec in instance.demand if rec[1] == instance.hub]
    emb_records = (
        [rec for rec in instance.demand if rec[1] != instance.hub and direction(rec[0], rec[1]) == embedded_dir]
        if embedded_dir is not None
        else []
    )
    summary = instance.demand_summary()

    # Precompute Theorem 4.5 per-release bus bounds whenever bus projection or strengthening is active
    c_min_bus, c_max_bus, max_bus_T = (
        precompute_per_release_bounds(instance, config.holding, bu_w, config.use_mean_walking)
        if config.use_conditional_bus_projection
        else ({}, {}, 0)
    )

    with gp.Model("mcth_benders_mp") as model:
        model.Params.OutputFlag = 1 if config.verbose else 0
        model.Params.Threads = config.threads
        model.Params.Seed = config.seed
        model.Params.MIPGap = config.mip_gap

        # 1. Metro timetable and flexible composition variables x_{nt}, y_t
        x = model.addVars(range(H), range(1, max_cars + 1), vtype=GRB.BINARY, name="x")
        y = model.addVars(range(H), vtype=GRB.BINARY, name="y")
        for t in range(H):
            model.addConstr(y[t] == x.sum(t, "*"), name=f"link_{t}")
        for t in range(H - gap + 1):
            model.addConstr(gp.quicksum(y[s] for s in range(t, t + gap)) <= 1.0, name=f"headway_{t}")

        seats = {t: cap * gp.quicksum(n * x[t, n] for n in range(1, max_cars + 1)) for t in range(H)}
        for t in range(H):
            model.addConstr(
                gp.quicksum(seats[s] for s in range(max(0, t - instance.rail_cycle + 1), t + 1))
                <= cap * instance.occupancy,
                name=f"fleet_{t}",
            )

        # Apply Phase-1 temporary variable fixings if provided (Section 4.3.3, Eq. eq:lr-fix-x)
        if fixed_zero_x:
            for (t, n) in fixed_zero_x:
                x[t, n].UB = 0.0

        # 2. Waiting-Time Lower-Bound Valid Inequalities (Proposition 3) + exact implementation tightening
        dag: DispatchDAG | None = None
        if config.use_dispatch_dag:
            dag = add_dispatch_dag(
                model,
                instance,
                config,
                x=x,
                y=y,
                seats=seats,
                enable_arc_pruning=True,
                add_overflow_proxy=True,
            )

        # 3. Hub passengers in MP (Compact Queue-Flow)
        hub_qf = add_queue_flow_block(model, instance, hub_records, y_dispatch=y, prefix="hub")
        hub_Q_by_t: dict[int, list[gp.Var]] = defaultdict(list)
        for (_o, _d, t), qv in hub_qf.queue.items():
            hub_Q_by_t[t].append(qv)

        if dag is not None:
            # Per-period form of Proposition 3 on hub queues (compact on pruned DAG)
            arcs_spanning: list[list[tuple[int, gp.Var]]] = [[] for _ in range(H)]
            for (a, b), av in dag.arcs.items():
                for t in range(max(0, a + 1), b):
                    arcs_spanning[t].append((a, av))
            for (o, d), p0_od in hub_qf.od_prefix.items():
                for t in range(H - 1):
                    qv = hub_qf.queue.get((o, d, t))
                    if qv is None or not arcs_spanning[t]:
                        continue
                    terms, vars_ = [], []
                    for a, av in arcs_spanning[t]:
                        amt = p0_od[t + 1] - p0_od[a + 1]
                        if amt > 1e-12:
                            terms.append(amt)
                            vars_.append(av)
                    if vars_:
                        model.addConstr(qv >= gp.LinExpr(terms, vars_))
            model.addConstr(
                hub_qf.wait_expr >= gp.quicksum(dag.W_hub(a, b) * v for (a, b), v in dag.arcs.items()),
                name="dag_hub_wait_lb",
            )

        # 4. Optional Heavy-Direction Embedding in MP (Section 4.3)
        emb_qf: QueueFlowBlock | None = None
        if emb_records:
            emb_qf = add_queue_flow_block(model, instance, emb_records, y_dispatch=y, prefix=f"emb_{embedded_dir}")
            all_ts = set(hub_qf.loads.keys()) | set(emb_qf.loads.keys())
            for ts in all_ts:
                model.addConstr(hub_qf.loads[ts] + emb_qf.loads[ts] <= seats[ts[0]], name=f"mp_cap_{ts[0]}_{ts[1]}")
        else:
            for ts, load_expr in hub_qf.loads.items():
                model.addConstr(load_expr <= seats[ts[0]], name=f"hub_cap_{ts[0]}_{ts[1]}")

        # 5. Subproblem epigraph variables theta_r
        theta = model.addVars(sp_sides, lb=0.0, name="theta") if sp_sides else {}

        if dag is not None:
            if "UP" in theta:
                model.addConstr(
                    theta["UP"] >= me_w * gp.quicksum(dag.W_nh_up(a, b) * v for (a, b), v in dag.arcs.items()),
                    name="dag_theta_up",
                )
            if "DOWN" in theta:
                model.addConstr(
                    theta["DOWN"] >= me_w * gp.quicksum(dag.W_nh_dn(a, b) * v for (a, b), v in dag.arcs.items()),
                    name="dag_theta_dn",
                )
            # Exact implementation tightening: link scalar overflow proxy ov[t, s] to waiting bounds
            for s in range(2 * S):
                if dag.seg_prefix[s][H] <= 1e-12:
                    continue
                side = "UP" if s < S else "DOWN"
                W_all_s = dag.W_all_up if side == "UP" else dag.W_all_dn
                ov_sum = gp.quicksum(dag.ov[(t, s)] for t in range(H - 1))
                other_wait = gp.quicksum((W_all_s(a, b) - dag.W_seg[s](a, b)) * v for (a, b), v in dag.arcs.items())
                if side in theta:
                    model.addConstr(
                        theta[side] + me_w * hub_qf.wait_by_side[side] >= me_w * (ov_sum + other_wait),
                        name=f"ov_lb_{s}",
                    )
                elif emb_qf is not None:
                    model.addConstr(
                        me_w * (emb_qf.wait_by_side[side] + hub_qf.wait_by_side[side])
                        >= me_w * (ov_sum + other_wait),
                        name=f"ov_lb_emb_{s}",
                    )

        # 6. First-Segment Relaxation Strengthening (Prop. 4.1)
        if config.use_first_segment_strengthening and sp_sides:
            add_first_segment_strengthening(
                model, instance, me_w, seats, hub_qf.loads, theta, sides=sp_sides
            )

        # 7. Flagship Innovation 1 (Section 4.2): Capacity-Consistency Convex-Hull Cuts
        cc_cuts_added = 0
        if config.use_capacity_consistency and dag is not None:
            cc_cuts_added += add_convex_hull_overflow_cuts(model, instance, config, dag, x)

        # 8. Feeder-Bus Block & Flagship Innovation 2 (Theorem 4.5)
        theta_bus = model.addVar(lb=0.0, name="theta_bus")
        use_bus_proj = project_bus and (dag is not None)
        z_vtype = GRB.CONTINUOUS if use_bus_proj else GRB.BINARY
        z_vars, bus_wait_expr = build_bus_block(model, instance, config, hub_qf.hub_releases, z_vtype=z_vtype)
        model.addConstr(theta_bus >= bu_w * bus_wait_expr, name="bus_lp_link")
        if config.use_conditional_bus_projection and c_min_bus:
            model.addConstr(
                theta_bus
                >= gp.quicksum(c_min_bus[r] * expr for r, expr in hub_qf.hub_releases.items() if r in c_min_bus),
                name="thm45_per_release_lb",
            )

        # 9. Replay any globally valid Benders cuts saved from Phase 1 (Section 4.3.3)
        for kind, const_val, x_terms, hb_terms in phase1_cuts:
            expr = gp.LinExpr(const_val)
            for t_c, coeff in x_terms:
                for n in range(1, max_cars + 1):
                    expr.addTerms(coeff * cap * n, x[t_c, n])
            for hb_key, coeff in hb_terms:
                expr.addTerms(coeff, hub_qf.board[hb_key])
            if kind == "OPT_UP" and "UP" in theta:
                model.addConstr(theta["UP"] >= expr)
            elif kind == "OPT_DOWN" and "DOWN" in theta:
                model.addConstr(theta["DOWN"] >= expr)
            elif kind == "FEAS":
                model.addConstr(expr >= 0.0)

        # 10. Objective
        op_cost = gp.quicksum(train_operating_cost(n, cap) * var for (_t, n), var in x.items())
        emb_wait_cost = me_w * emb_qf.wait_expr if emb_qf is not None else 0.0
        theta_sum = gp.quicksum(theta.values()) if theta else 0.0
        model.setObjective(
            op_w * op_cost + me_w * hub_qf.wait_expr + emb_wait_cost + theta_bus + theta_sum,
            GRB.MINIMIZE,
        )
        model.update()

        # Optional Headway-Clique [SEP] CC separation (Section 4.2) at root LP of exact phase
        if config.use_capacity_consistency and emb_qf is not None and embedded_dir is not None and not fixed_zero_x:
            orig_vtypes = [(v, v.VType) for v in model.getVars() if v.VType != GRB.CONTINUOUS]
            for v, _ in orig_vtypes:
                v.VType = GRB.CONTINUOUS
            model.optimize()
            if model.Status == GRB.OPTIMAL:
                clq_specs = separate_headway_clique_cc(
                    model,
                    instance,
                    config,
                    x,
                    emb_qf,
                    sides=(embedded_dir,),
                    max_rounds=1,
                    min_viol=2.0,
                    max_cuts_per_round=25,
                )
                cc_cuts_added += len(clq_specs)
            for v, vt in orig_vtypes:
                v.VType = vt
            model.update()

        # Supply initial incumbent warm-start (from MLP or Phase 1)
        if initial_rail is not None:
            for (t, n), v in x.items():
                v.Start = 1.0 if initial_rail.get(t) == n else 0.0

        # 11. Build reusable direction LP subproblems and run single-tree Branch-and-Benders-Cut
        subs = {side: QueueFlowSubproblem(instance, side, me_w, seed=config.seed) for side in sp_sides}
        hub_by_ts: dict[tuple[int, int], list[tuple[tuple[int, int, int], gp.Var]]] = defaultdict(list)
        for (o, d, t), bv in hub_qf.board.items():
            for s in segments(o, d, instance.stations):
                hub_by_ts[(t, s)].append(((o, d, t), bv))

        sub_rhs_info = {
            side: [(t, hub_by_ts.get((t, s), [])) for (t, s) in sub.cap_keys] for side, sub in subs.items()
        }

        x_vars = [x[t, n] for t in range(H) for n in range(1, max_cars + 1)]
        hub_b_keys = list(hub_qf.board.keys())
        hub_b_vars = [hub_qf.board[k] for k in hub_b_keys]
        theta_keys = list(sp_sides)
        theta_vars = [theta[s] for s in theta_keys]
        arc_items = list(dag.arcs.items()) if dag is not None else []
        arc_vars = [v for _, v in arc_items]
        hub_up_p0 = [0.0] * (H + 1)
        hub_dn_p0 = [0.0] * (H + 1)
        for m in range(H):
            hub_up_p0[m + 1] = hub_up_p0[m] + summary["hub_by_side"]["UP"][m]
            hub_dn_p0[m + 1] = hub_dn_p0[m] + summary["hub_by_side"]["DOWN"][m]
        off_up, off_dn = instance.offset["UP"], instance.offset["DOWN"]

        benders_cuts = 0
        bus_cuts = 0
        saved_cuts: list = []
        hub_overflow_detected = False

        need_cb = bool(sp_sides) or use_bus_proj
        if need_cb:
            model.Params.LazyConstraints = 1

        def benders_callback(m: gp.Model, where: int) -> None:
            nonlocal benders_cuts, bus_cuts, hub_overflow_detected
            if where != GRB.Callback.MIPSOL:
                return

            x_vals = m.cbGetSolution(x_vars)
            seats_val = [
                sum(cap * n * x_vals[t * max_cars + (n - 1)] for n in range(1, max_cars + 1))
                for t in range(H)
            ]
            hb_list = m.cbGetSolution(hub_b_vars) if hub_b_vars else []
            hb_map = dict(zip(hub_b_keys, hb_list))
            th_vals = m.cbGetSolution(theta_vars) if theta_vars else []
            th_map = dict(zip(theta_keys, th_vals))

            # (a) Non-hub rail Benders cuts
            for side, sub in subs.items():
                info_list = sub_rhs_info[side]
                rhs_vals = [
                    max(0.0, seats_val[t] - sum(hb_map[k] for k, _bv in k_bvs)) for (t, k_bvs) in info_list
                ]
                st, val, duals = sub.solve(rhs_vals, time_limit=max(5.0, deadline - perf_counter()))
                if st == "OPTIMAL" and val is not None and duals is not None:
                    if th_map[side] < val - 1e-5:
                        expr = gp.LinExpr(val)
                        const_acc = val
                        x_rec: list[tuple[int, float]] = []
                        hb_rec: list[tuple[tuple[int, int, int], float]] = []
                        for (t, k_bvs), r0, pi in zip(info_list, rhs_vals, duals):
                            if abs(pi) > 1e-12:
                                expr.addConstant(-pi * r0)
                                const_acc -= pi * r0
                                x_rec.append((t, pi))
                                for n in range(1, max_cars + 1):
                                    expr.addTerms(pi * cap * n, x[t, n])
                                for k_hb, bv in k_bvs:
                                    expr.addTerms(-pi, bv)
                                    hb_rec.append((k_hb, -pi))
                        m.cbLazy(theta[side] >= expr)
                        benders_cuts += 1
                        if record_cuts:
                            saved_cuts.append((f"OPT_{side}", const_acc, x_rec, hb_rec))
                elif st == "INFEASIBLE" and val is not None and duals is not None:
                    expr = gp.LinExpr()
                    const_acc = -val
                    x_rec = []
                    hb_rec = []
                    for (t, k_bvs), r0, fd in zip(info_list, rhs_vals, duals):
                        if abs(fd) > 1e-12:
                            const_acc -= fd * r0
                            x_rec.append((t, fd))
                            for n in range(1, max_cars + 1):
                                expr.addTerms(fd * cap * n, x[t, n])
                            for k_hb, bv in k_bvs:
                                expr.addTerms(-fd, bv)
                                hb_rec.append((k_hb, -fd))
                    m.cbLazy(expr + const_acc >= 0.0)
                    benders_cuts += 1
                    if record_cuts:
                        saved_cuts.append(("FEAS", const_acc, x_rec, hb_rec))

            # (b) Exact Theorem 4.5 Projected-Bus Lazy Cut
            if use_bus_proj:
                th_b_val = float(m.cbGetSolution(theta_bus))
                rel_dict: dict[int, float] = defaultdict(float)
                hb_by_side_t: dict[tuple[str, int], float] = defaultdict(float)
                for (o, d, t), bv_val in zip(hub_b_keys, hb_list):
                    if bv_val > 1e-10:
                        sd = direction(o, d)
                        hb_by_side_t[(sd, t)] += bv_val
                        rel_dict[t + instance.offset[sd]] += tf * bv_val

                bus_sol = solve_conditional_bus(
                    instance, dict(rel_dict), config.holding, bu_w, config.use_mean_walking
                )
                v_bus_exact = bus_sol.total_cost

                if th_b_val < v_bus_exact - 1e-4:
                    av_vals = m.cbGetSolution(arc_vars)
                    active_p = [(a, b, av) for ((a, b), av), val in zip(arc_items, av_vals) if val > 0.5]
                    used_mc = len(bus_sol.used_mincut_lines) > 0

                    # Exact globally valid Lipschitz cut for ANY hub_Q >= 0:
                    # For each active arc (a, b) and side s:
                    #   bar_R = tf * (D_s(a, b) + ov_in), where ov_in = max(0, bar_B_s - D_s(a, b)).
                    #   (bar_R - R)_+ <= tf * min(D_s, bar_B_s) * (1 - av) + tf * sum Q_hub[b] + tf * ov_in.
                    rhs_cut = gp.LinExpr(v_bus_exact)
                    rhs_at_sol = v_bus_exact
                    q_b_vals = {
                        b: sum(float(m.cbGetSolution(qv)) for qv in hub_Q_by_t.get(b, ()))
                        for _a, b, _av in active_p
                    }
                    for a, b, av in active_p:
                        for sd, off, p0_s in (("UP", off_up, hub_up_p0), ("DOWN", off_dn, hub_dn_p0)):
                            d_s = p0_s[b + 1] - p0_s[a + 1]
                            bar_b_s = hb_by_side_t[(sd, b)]
                            if bar_b_s <= 1e-10:
                                continue
                            r_t = b + off
                            L_r = c_max_bus[r_t] if not used_mc else (bu_w * max_bus_T)
                            base_r = tf * min(d_s, bar_b_s)
                            ov_in_r = tf * max(0.0, bar_b_s - d_s)
                            rhs_cut.addConstant(-L_r * (base_r + ov_in_r))
                            rhs_cut.addTerms(L_r * base_r, av)
                            for qv in hub_Q_by_t.get(b, ()):
                                rhs_cut.addTerms(-L_r * tf, qv)
                            rhs_at_sol -= L_r * (ov_in_r + tf * q_b_vals[b])

                    if rhs_at_sol > th_b_val + 1e-4:
                        m.cbLazy(theta_bus >= rhs_cut)
                        bus_cuts += 1
                    # Note: if rhs_at_sol <= th_b_val (due to large hub_Q > 0 on an exploratory
                    # incumbent), we do NOT add an invalid cut and do NOT prematurely terminate;
                    # exactness is certified post-solve by checking theta_bus.X vs V_bus*(R).

            if perf_counter() >= deadline:
                m.terminate()

        model.Params.TimeLimit = max(0.05, deadline - perf_counter())
        try:
            if need_cb:
                model.optimize(benders_callback)
            else:
                model.optimize()
        finally:
            for sub in subs.values():
                sub.dispose()

        # Post-solve exactness certification for projected-bus mode:
        # Since every added cut is globally valid, model.ObjBound is always a valid global LB.
        # If the final incumbent still has theta_bus.X < V_bus*(R) (e.g., optimal hub_Q > 0 on
        # congested Period C), signal the outer controller to resolve cleanly in binary-z mode.
        if use_bus_proj and model.SolCount:
            final_rels = {
                int(t): max(0.0, expr.getValue())
                for t, expr in hub_qf.hub_releases.items()
                if expr.getValue() > 1e-10
            }
            final_bus = solve_conditional_bus(
                instance, final_rels, config.holding, bu_w, config.use_mean_walking
            )
            if float(theta_bus.X) < final_bus.total_cost - 1e-2:
                hub_overflow_detected = True

        dt = perf_counter() - t0
        res = SolveResult(
            method=_method_label(config),
            instance_code=instance.code,
            status="TIME_LIMIT" if (model.Status == GRB.INTERRUPTED and perf_counter() >= deadline) else _status_str(model.Status),
            objective=float(model.ObjVal) if model.SolCount else None,
            lower_bound=float(model.ObjBound) if model.Status != GRB.INFEASIBLE else None,
            mip_gap=float(model.MIPGap) if model.SolCount else None,
            runtime_s=dt,
            nodes=int(model.NodeCount),
            benders_cuts=benders_cuts,
            cc_cuts=cc_cuts_added,
            bus_cuts=bus_cuts,
            metadata={"embedded_direction": embedded_dir, "bus_projected": use_bus_proj},
        )
        if model.SolCount:
            res.rail_schedule = {t: n for (t, n), v in x.items() if v.X > 0.5}
            res.hub_releases = {
                int(t): max(0.0, expr.getValue())
                for t, expr in hub_qf.hub_releases.items()
                if expr.getValue() > 1e-10
            }
            res.operating_cost = float(op_w * op_cost.getValue())
            emb_w = float(me_w * emb_qf.wait_expr.getValue()) if emb_qf is not None else 0.0
            th_w = sum(float(v.X) for v in theta.values()) if theta else 0.0
            res.metro_wait_cost = float(me_w * hub_qf.wait_expr.getValue()) + emb_w + th_w
            if use_bus_proj:
                bus_sol = solve_conditional_bus(
                    instance, res.hub_releases, config.holding, bu_w, config.use_mean_walking
                )
                res.bus_schedule = bus_sol.schedules
                res.bus_wait_cost = bus_sol.total_cost
                # Certify exact incumbent objective & valid gap even if TimeLimit hit with hub overflow
                true_obj = res.operating_cost + res.metro_wait_cost + res.bus_wait_cost
                res.objective = true_obj
                if res.lower_bound is not None and true_obj > 1e-9:
                    res.mip_gap = max(0.0, (true_obj - res.lower_bound) / true_obj)
                    if hub_overflow_detected and res.status == "OPTIMAL":
                        res.status = "TIME_LIMIT"
            else:
                res.bus_schedule = {
                    line: [next(t for t, v in tr.items() if v.X > 0.5) for tr in trips]
                    for line, trips in z_vars.items()
                }
                res.bus_wait_cost = float(bu_w * bus_wait_expr.getValue())
        return res, saved_cuts, hub_overflow_detected


def _extract_root_lp_features(
    instance: Instance,
    config: SolveConfig,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """Solve root LP of the relaxed master problem to extract x_bar^LP and reduced costs."""
    H = instance.horizon
    gap = instance.rail_minimum_gap
    cap = instance.rail_car_capacity
    max_cars = config.max_cars
    op_w, me_w, _bu_w = config.weights

    with gp.Model("lp_feat_extract") as m:
        m.Params.OutputFlag = 0
        m.Params.Threads = config.threads
        x = m.addVars(range(H), range(1, max_cars + 1), lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS)
        y = m.addVars(range(H), lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS)
        for t in range(H):
            m.addConstr(y[t] == x.sum(t, "*"))
        for t in range(H - gap + 1):
            m.addConstr(gp.quicksum(y[s] for s in range(t, t + gap)) <= 1.0)
        seats = {t: cap * gp.quicksum(n * x[t, n] for n in range(1, max_cars + 1)) for t in range(H)}
        dag = add_dispatch_dag(
            m, instance, config, x=x, y=y, seats=seats, enable_arc_pruning=True, add_overflow_proxy=True
        )
        add_convex_hull_overflow_cuts(m, instance, config, dag, x)

        op_cost = gp.quicksum(train_operating_cost(n, cap) * var for (_t, n), var in x.items())
        dag_wait = gp.quicksum((dag.W_all_up(a, b) + dag.W_all_dn(a, b)) * v for (a, b), v in dag.arcs.items())
        m.setObjective(op_w * op_cost + me_w * dag_wait, GRB.MINIMIZE)
        m.optimize()

        x_lp = {k: float(v.X) for k, v in x.items()} if m.Status == GRB.OPTIMAL else {}
        rc = {k: float(v.RC) for k, v in x.items()} if m.Status == GRB.OPTIMAL else {}
        return x_lp, rc


def solve_benders(
    instance: Instance,
    config: SolveConfig,
    training_instances: Sequence[Instance] | None = None,
) -> SolveResult:
    """Solve an MCTH instance with the configured Branch-and-Benders-Cut algorithm.

    Orchestrates:
      - Optional Phase 0 (Section 4.3.2): PyTorch MLP initial feasible solution UB^0;
      - Optional Phase 1 (Section 4.3.3): Logistic regression restricted MP collecting
        globally valid Benders cuts and improved incumbents;
      - Final Exact Phase: Complete MP solved to proven optimality (with automatic exact
        fallback to binary-z mode if hub passenger overflow triggers during bus projection).
    """
    t_total = perf_counter()
    deadline = t_total + config.time_limit

    initial_rail: dict[int, int] | None = None
    extra_meta: dict = {}

    # Phase 0: MLP-based initial feasible solution (Section 4.3.2)
    if config.use_mlp_init:
        mlp_summary = train_and_select_initial_solution(
            instance, config, training_instances=training_instances
        )
        initial_rail = mlp_summary.best_candidate.rail_schedule
        extra_meta["mlp_initial_ub"] = mlp_summary.best_candidate.total_cost
        extra_meta["mlp_train_loss"] = mlp_summary.train_loss_final

    # Phase 1: Likelihood-based restricted search (Section 4.3.3)
    phase1_cuts: list = []
    if config.use_likelihood_reduction and initial_rail is not None:
        x_lp, rc = _extract_root_lp_features(instance, config)
        keys, X_feat = build_metro_variable_features(instance, config, initial_rail, x_lp, rc)
        y_label = np.array([1.0 if initial_rail.get(t) == n else 0.0 for (t, n) in keys], dtype=np.float32)

        lr_model = VariableLikelihoodModel()
        lr_loss = lr_model.fit(X_feat, y_label)
        probs = lr_model.predict_likelihoods(X_feat)
        red_set = lr_model.select_reduction_set(
            keys, probs, config.likelihood_threshold_x, initial_rail, x_lp
        )
        extra_meta["phase1_fixed_vars"] = len(red_set)
        extra_meta["phase1_total_x_vars"] = len(keys)
        extra_meta["lr_train_loss"] = lr_loss

        p1_budget = min(config.phase1_time_limit, max(1.0, 0.25 * (deadline - perf_counter())))
        p1_res, p1_cuts, p1_ov = _solve_benders_core(
            instance,
            config,
            project_bus=config.use_conditional_bus_projection,
            initial_rail=initial_rail,
            phase1_cuts=[],
            fixed_zero_x=red_set,
            time_budget=p1_budget,
            record_cuts=True,
        )
        phase1_cuts = p1_cuts
        if p1_res.rail_schedule and not p1_ov:
            initial_rail = p1_res.rail_schedule
        extra_meta["phase1_cuts_transferred"] = len(phase1_cuts)
        extra_meta["phase1_runtime_s"] = p1_res.runtime_s

    # Phase 2 (or Single-Phase): Exact search on the COMPLETE Master Problem
    rem_time = max(1.0, deadline - perf_counter())
    res, _cuts, hub_ov = _solve_benders_core(
        instance,
        config,
        project_bus=config.use_conditional_bus_projection,
        initial_rail=initial_rail,
        phase1_cuts=phase1_cuts,
        fixed_zero_x=None,
        time_budget=rem_time,
        record_cuts=False,
    )

    # Certified exactness fallback: if incoming hub overflow occurred during bus projection
    # (e.g., congested Period C) and meaningful time remains, cleanly solve with binary z.
    if hub_ov and (deadline - perf_counter()) > 2.0:
        rem_time = deadline - perf_counter()
        res_fb, _cuts, _ = _solve_benders_core(
            instance,
            config,
            project_bus=False,
            initial_rail=initial_rail,
            phase1_cuts=phase1_cuts,
            fixed_zero_x=None,
            time_budget=rem_time,
            record_cuts=False,
        )
        if res_fb.objective is not None or res.objective is None:
            res = res_fb
        extra_meta["bus_fallback_to_binary_z"] = True

    res.runtime_s = perf_counter() - t_total
    res.metadata.update(extra_meta)
    return res

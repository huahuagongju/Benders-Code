"""Modular Single-Tree & Zero-Rebuild Two-Phase Branch-and-Benders-Cut Solver (Chapter 4).

Clean textbook architecture uniting every component in Chapter 4 of the manuscript:
  - Section 4.1: Partial Benders Decomposition + Compact Queue-Flow Reformulation
                 (`mcth.models.queue_flow`: O(|O_r|T) subproblems solved in-place via `cbLazy`).
  - Section 4.2: Flagship Innovation 1 — Capacity-Consistency Valid Inequalities
                 (`mcth.cuts.capacity_consistency`: exact [SEP] + convex-hull overflow tightening).
  - Section 4.3: Waiting-Time Lower-Bound Valid Inequalities (Proposition 3)
                 (`mcth.models.dispatch_dag`: continuous consecutive-departure path flow).
  - Theorem 4.5: Flagship Innovation 2 — Exact Conditional Feeder-Bus Optimization
                 (`mcth.cuts.conditional_bus`: exact min-cut / DP projected-bus Benders + PerRel_LB).
  - Acceleration Modules:
      - Heavy-direction embedding into MP (leaves only 1 direction subproblem)
      - First-Segment Relaxation strengthening (Prop. 4.1)
      - Offline-trained PyTorch MLP fast top-K initial feasible solution generator
      - Offline-trained PyTorch Logistic Regression Zero-Rebuild Two-Phase variable reduction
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
    PretrainedLearningBundle,
    VariableLikelihoodModel,
    build_metro_variable_features,
)
from mcth.learning.mlp_initializer import (
    CandidateRankingMLP,
    select_initial_solution_fast,
    train_and_select_initial_solution,
)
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
    time_budget: float,
    lr_model: VariableLikelihoodModel | None = None,
    two_phase: bool = False,
    initial_bus: dict[str, list[int]] | None = None,
) -> tuple[SolveResult, bool, dict]:
    """Build the Master Problem ONCE and solve (either single-phase or zero-rebuild two-phase)."""
    t0 = perf_counter()
    deadline = t0 + time_budget
    H = instance.horizon
    gap = instance.rail_minimum_gap
    cap = instance.rail_car_capacity
    S = instance.n_segments_per_dir
    max_cars = config.max_cars
    op_w, me_w, bu_w = config.weights
    tf = instance.transfer_fraction

    embedded_dir: str | None = instance.heavy_direction() if config.embed_heavy_direction else None
    sp_sides: tuple[str, ...] = tuple(s for s in ("UP", "DOWN") if s != embedded_dir)

    hub_records = [rec for rec in instance.demand if rec[1] == instance.hub]
    emb_records = (
        [rec for rec in instance.demand if rec[1] != instance.hub and direction(rec[0], rec[1]) == embedded_dir]
        if embedded_dir is not None
        else []
    )
    summary = instance.demand_summary()

    c_min_bus, c_max_bus, max_bus_T = (
        precompute_per_release_bounds(instance, config.holding, bu_w, config.use_mean_walking)
        if config.use_conditional_bus_projection
        else ({}, {}, 0)
    )

    phase_meta: dict = {}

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

        # 4. Optional Heavy-Direction Embedding in MP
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

        # 9. Objective
        op_cost = gp.quicksum(train_operating_cost(n, cap) * var for (_t, n), var in x.items())
        emb_wait_cost = me_w * emb_qf.wait_expr if emb_qf is not None else 0.0
        theta_sum = gp.quicksum(theta.values()) if theta else 0.0
        model.setObjective(
            op_w * op_cost + me_w * hub_qf.wait_expr + emb_wait_cost + theta_bus + theta_sum,
            GRB.MINIMIZE,
        )
        model.update()

        # Optional Headway-Clique [SEP] CC separation when heavy direction is embedded in MP
        if config.use_capacity_consistency and emb_qf is not None and embedded_dir is not None:
            orig_vtypes = [(v, v.VType) for v in model.getVars() if v.VType != GRB.CONTINUOUS]
            for v, _ in orig_vtypes:
                v.VType = GRB.CONTINUOUS
            model.optimize()
            if model.Status == GRB.OPTIMAL:
                clq_specs = separate_headway_clique_cc(
                    model, instance, config, x, emb_qf, sides=(embedded_dir,), max_rounds=1, min_viol=2.0
                )
                cc_cuts_added += len(clq_specs)
            for v, vt in orig_vtypes:
                v.VType = vt
            model.update()

        # Helper to apply complete MIPStart (x, y, DAG path zeta, and binary bus z if present)
        def _apply_warm_start(
            rail_sched: dict[int, int] | None,
            bus_sched: dict[str, list[int]] | None = None,
        ) -> None:
            if not rail_sched:
                return
            for (t, n), v in x.items():
                v.Start = 1.0 if rail_sched.get(t) == n else 0.0
            for t, v in y.items():
                v.Start = 1.0 if t in rail_sched else 0.0
            if dag is not None:
                sorted_ticks = sorted(rail_sched.keys())
                active_arcs: set[tuple[int, int]] = set()
                prev = -1
                for tick in sorted_ticks:
                    active_arcs.add((prev, tick))
                    prev = tick
                if all(arc in dag.arcs for arc in active_arcs):
                    for arc, av in dag.arcs.items():
                        av.Start = 1.0 if arc in active_arcs else 0.0
            if bus_sched and not use_bus_proj:
                for line, trips in z_vars.items():
                    dep_list = bus_sched.get(line)
                    if dep_list and len(dep_list) == len(trips):
                        for tr_dict, dep_t in zip(trips, dep_list):
                            for t_cand, zv in tr_dict.items():
                                zv.Start = 1.0 if t_cand == dep_t else 0.0

        # 10. Build reusable direction LP subproblems and single-tree callback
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
        hub_overflow_detected = False
        # Globally valid cuts recorded during Phase 1 for zero-rebuild permanent transfer to Phase 2
        recording_phase1 = False
        phase1_global_cuts: list[tuple[gp.LinExpr, str, float]] = []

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
                        for (t, k_bvs), r0, pi in zip(info_list, rhs_vals, duals):
                            if abs(pi) > 1e-12:
                                expr.addConstant(-pi * r0)
                                for n in range(1, max_cars + 1):
                                    expr.addTerms(pi * cap * n, x[t, n])
                                for _k_hb, bv in k_bvs:
                                    expr.addTerms(-pi, bv)
                        m.cbLazy(theta[side] >= expr)
                        benders_cuts += 1
                        if recording_phase1:
                            phase1_global_cuts.append((theta[side] - expr, ">=", 0.0))
                elif st == "INFEASIBLE" and val is not None and duals is not None:
                    expr = gp.LinExpr(-val)
                    for (t, k_bvs), r0, fd in zip(info_list, rhs_vals, duals):
                        if abs(fd) > 1e-12:
                            expr.addConstant(-fd * r0)
                            for n in range(1, max_cars + 1):
                                expr.addTerms(fd * cap * n, x[t, n])
                            for _k_hb, bv in k_bvs:
                                expr.addTerms(-fd, bv)
                    m.cbLazy(expr >= 0.0)
                    benders_cuts += 1
                    if recording_phase1:
                        phase1_global_cuts.append((expr, ">=", 0.0))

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

            if perf_counter() >= deadline:
                m.terminate()

        try:
            # 11. Zero-Rebuild Two-Phase Execution (Module 2: Likelihood Variable Reduction)
            best_rail_for_p2 = initial_rail
            best_bus_for_p2 = initial_bus
            if two_phase and initial_rail is not None and (deadline - perf_counter()) > 2.5:
                # Step A: Exact in-place root LP feature extraction on the complete master model
                orig_vtypes = [(v, v.VType) for v in model.getVars() if v.VType != GRB.CONTINUOUS]
                for v, _ in orig_vtypes:
                    v.VType = GRB.CONTINUOUS
                model.Params.LazyConstraints = 0
                model.optimize()
                x_lp = {k: float(v.X) for k, v in x.items()} if model.Status == GRB.OPTIMAL else {}
                rc = {k: float(v.RC) for k, v in x.items()} if model.Status == GRB.OPTIMAL else {}
                for v, vt in orig_vtypes:
                    v.VType = vt
                if need_cb:
                    model.Params.LazyConstraints = 1
                model.update()

                # Step B: Offline-trained Logistic Regression inference (~1 ms)
                keys, X_feat = build_metro_variable_features(instance, config, initial_rail, x_lp, rc)
                active_lr = lr_model
                if active_lr is None:
                    # Standalone fallback when no offline pretrained bundle was supplied
                    y_fallback = np.array([1.0 if initial_rail.get(t) == n else 0.0 for (t, n) in keys], dtype=np.float32)
                    active_lr = VariableLikelihoodModel(epochs=150)
                    active_lr.fit(X_feat, y_fallback)
                probs = active_lr.predict_likelihoods(X_feat)
                red_set = active_lr.select_reduction_set(
                    keys, probs, config.likelihood_threshold_x, initial_rail, x_lp
                )
                phase_meta["phase1_fixed_vars"] = len(red_set)
                phase_meta["phase1_total_x_vars"] = len(keys)
                phase_meta["lr_train_loss"] = active_lr.final_loss

                # Step C: Phase 1 restricted search on the SAME master model
                if red_set:
                    orig_ub = {k: float(x[k].UB) for k in red_set}
                    for k in red_set:
                        x[k].UB = 0.0
                    _apply_warm_start(initial_rail, initial_bus)

                    p1_t0 = perf_counter()
                    p1_budget = min(config.phase1_time_limit, max(1.0, 0.15 * (deadline - p1_t0)))
                    model.Params.TimeLimit = p1_budget
                    model.Params.MIPFocus = 1  # Phase 1 focuses on rapid high-quality incumbent discovery
                    model.Params.MIPGap = max(config.mip_gap, 1e-3)
                    recording_phase1 = True
                    if need_cb:
                        model.optimize(benders_callback)
                    else:
                        model.optimize()
                    recording_phase1 = False
                    model.Params.MIPFocus = 0
                    phase_meta["phase1_runtime_s"] = perf_counter() - p1_t0

                    if model.SolCount:
                        best_rail_for_p2 = {t: n for (t, n), v in x.items() if v.X > 0.5}
                        phase_meta["phase1_incumbent_obj"] = float(model.ObjVal)
                        if not use_bus_proj:
                            best_bus_for_p2 = {
                                line: [next(t for t, v in tr.items() if v.X > 0.5) for tr in trips]
                                for line, trips in z_vars.items()
                            }

                    # Step D: Restore full original binary domain, reset stale Phase-1 solver state,
                    # and promote Phase-1 global cuts as Lazy=1 (zero LP bloat when inactive).
                    for k, ub_val in orig_ub.items():
                        x[k].UB = ub_val
                    for lhs_expr, _sense, rhs_val in phase1_global_cuts:
                        c_tr = model.addConstr(lhs_expr >= rhs_val)
                        c_tr.Lazy = 1
                    phase_meta["phase1_cuts_transferred"] = len(phase1_global_cuts)
                    model.reset(0)
                    model.update()

            # 12. Final Exact Phase on the COMPLETE Master Problem (all fixings removed)
            _apply_warm_start(best_rail_for_p2, best_bus_for_p2)
            model.Params.MIPGap = config.mip_gap
            model.Params.TimeLimit = max(0.05, deadline - perf_counter())
            if need_cb:
                model.optimize(benders_callback)
            else:
                model.optimize()
        finally:
            for sub in subs.values():
                sub.dispose()

        # Post-solve exactness certification for projected-bus mode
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
            metadata={"embedded_direction": embedded_dir, "bus_projected": use_bus_proj, **phase_meta},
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
        return res, hub_overflow_detected, phase_meta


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


def train_offline_learning_bundle(
    training_instances: Sequence[Instance],
    config: SolveConfig,
    solve_time_limit: float = 20.0,
    mlp_epochs: int = 400,
    lr_epochs: int = 400,
) -> PretrainedLearningBundle:
    """Offline training pipeline for Modules 1 & 2 (Appendix Table 12).

    Trains:
      1. `CandidateRankingMLP` on evaluated candidate grids of `training_instances`;
      2. `VariableLikelihoodModel` on TRUE exact optimal solutions x^{*,a} of `training_instances`
         paired with root-LP features and MLP initial solutions x^0.

    Call once offline before solving test instances so online L-EBD incurs only ~1 ms neural
    inference overhead (strictly matching the offline-train / online-solve design in the paper).
    """
    mlp = CandidateRankingMLP(epochs=mlp_epochs)
    mlp.fit_instances(training_instances, config)

    X_blocks: list[np.ndarray] = []
    y_blocks: list[np.ndarray] = []
    ebd_cfg = SolveConfig.ebd(
        max_cars=config.max_cars,
        holding=config.holding,
        weights=config.weights,
        use_mean_walking=config.use_mean_walking,
        time_limit=solve_time_limit,
        threads=config.threads,
        seed=config.seed,
    )
    for tr_inst in training_instances:
        opt_res = solve_benders(tr_inst, ebd_cfg)
        opt_rail = opt_res.rail_schedule
        mlp_sum = select_initial_solution_fast(tr_inst, config, mlp, top_k=6)
        x_lp, rc = _extract_root_lp_features(tr_inst, config)
        keys, X_tr = build_metro_variable_features(tr_inst, config, mlp_sum.best_candidate.rail_schedule, x_lp, rc)
        y_tr = np.array([1.0 if opt_rail.get(t) == n else 0.0 for (t, n) in keys], dtype=np.float32)
        X_blocks.append(X_tr)
        y_blocks.append(y_tr)

    lr_model = VariableLikelihoodModel(epochs=lr_epochs)
    lr_model.fit(np.concatenate(X_blocks, axis=0), np.concatenate(y_blocks, axis=0))

    return PretrainedLearningBundle(
        mlp=mlp,
        lr_model=lr_model,
        trained_on=tuple(i.code for i in training_instances),
    )


def solve_benders(
    instance: Instance,
    config: SolveConfig,
    training_instances: Sequence[Instance] | None = None,
    learning_bundle: PretrainedLearningBundle | None = None,
) -> SolveResult:
    """Solve an MCTH instance with the configured Branch-and-Benders-Cut algorithm.

    Parameters
    ----------
    instance : Instance
        Target MCTH problem instance.
    config : SolveConfig
        Modular solver configuration.
    training_instances : sequence of Instance, optional
        Offline training instances used if `learning_bundle` is not pre-supplied.
    learning_bundle : PretrainedLearningBundle, optional
        Offline-trained MLP + Logistic Regression bundle produced by
        `train_offline_learning_bundle()`. Enables true millisecond online inference.
    """
    t_total = perf_counter()
    deadline = t_total + config.time_limit

    initial_rail: dict[int, int] | None = None
    initial_bus: dict[str, list[int]] | None = None
    extra_meta: dict = {}
    active_lr: VariableLikelihoodModel | None = learning_bundle.lr_model if learning_bundle is not None else None

    # Phase 0: MLP-based initial feasible solution (fast top-K online inference if pretrained)
    if config.use_mlp_init:
        t_p0 = perf_counter()
        if learning_bundle is not None:
            mlp_summary = select_initial_solution_fast(instance, config, learning_bundle.mlp, top_k=6)
        else:
            mlp_summary = train_and_select_initial_solution(
                instance, config, training_instances=training_instances
            )
        initial_rail = mlp_summary.best_candidate.rail_schedule
        initial_bus = mlp_summary.best_candidate.bus_schedule
        extra_meta["mlp_initial_ub"] = mlp_summary.best_candidate.total_cost
        extra_meta["mlp_train_loss"] = mlp_summary.train_loss_final
        extra_meta["mlp_candidates_evaluated"] = mlp_summary.candidates_evaluated
        extra_meta["mlp_total_candidates"] = mlp_summary.total_candidates
        extra_meta["phase0_runtime_s"] = perf_counter() - t_p0

    # Single-Model Zero-Rebuild Two-Phase (if likelihood reduction enabled) or Single-Phase Exact
    rem_time = max(1.0, deadline - perf_counter())
    res, hub_ov, p_meta = _solve_benders_core(
        instance,
        config,
        project_bus=config.use_conditional_bus_projection,
        initial_rail=initial_rail,
        initial_bus=initial_bus,
        time_budget=rem_time,
        lr_model=active_lr,
        two_phase=config.use_likelihood_reduction,
    )
    extra_meta.update(p_meta)

    # Certified exactness fallback: if incoming hub overflow occurred during bus projection
    # (e.g., congested Period C) and meaningful time remains, cleanly solve with binary z.
    if hub_ov and (deadline - perf_counter()) > 2.0:
        rem_time = deadline - perf_counter()
        res_fb, _, _ = _solve_benders_core(
            instance,
            config,
            project_bus=False,
            initial_rail=res.rail_schedule or initial_rail,
            initial_bus=res.bus_schedule or initial_bus,
            time_budget=rem_time,
            lr_model=None,
            two_phase=False,
        )
        if res_fb.objective is not None or res.objective is None:
            res = res_fb
        extra_meta["bus_fallback_to_binary_z"] = True

    res.runtime_s = perf_counter() - t_total
    res.metadata.update(extra_meta)
    return res

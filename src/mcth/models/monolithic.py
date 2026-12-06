"""Chapter 3 Monolithic MILP Formulation [PM] (Base-Gurobi).

Supports two mathematically equivalent representations of metro passenger flows:
  - formulation="3index"     : Direct cohort-indexed variables Delta y_{i,j,t',t} as written
                               in Section 3.2 (useful for exact verification & small instances).
  - formulation="queue_flow" : Compact Queue-Flow state reformulation (Generalizable Method 1,
                               ~30x fewer continuous variables, 100% identical optimal value).
"""

from __future__ import annotations

from collections import defaultdict
from time import perf_counter

import gurobipy as gp
from gurobipy import GRB

from mcth.data import Instance, SolveConfig, SolveResult, direction, segments, train_operating_cost
from mcth.models.queue_flow import add_queue_flow_block


def _status_str(code: int) -> str:
    mapping = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
    }
    return mapping.get(code, f"STATUS_{code}")


def build_bus_block(
    model: gp.Model,
    instance: Instance,
    config: SolveConfig,
    hub_releases: dict[int, gp.LinExpr],
    z_vtype: str = GRB.BINARY,
) -> tuple[dict[str, list[dict[int, gp.Var]]], gp.LinExpr]:
    """Add Chapter 3 feeder-bus scheduling and queue-balance constraints to `model`."""
    H = instance.horizon
    walking = instance.walking_pmf(config.use_mean_walking)
    max_walk = max(walking.keys())
    max_off = max(instance.offset.values())

    z_vars: dict[str, list[dict[int, gp.Var]]] = {}
    bus_wait = gp.LinExpr()

    for line, data in instance.lines.items():
        windows = instance.candidate_bus_windows(line, config.holding)
        by_minute: dict[int, list[gp.Var]] = defaultdict(list)
        trip_vars: list[dict[int, gp.Var]] = []

        for idx, cands in enumerate(windows):
            trip = {
                t: model.addVar(lb=0.0, ub=1.0, vtype=z_vtype, name=f"z_{line}_{idx}_{t}") for t in cands
            }
            model.addConstr(gp.quicksum(trip.values()) == 1.0, name=f"bus_choose_{line}_{idx}")
            for t, v in trip.items():
                by_minute[t].append(v)
            trip_vars.append(trip)
        z_vars[line] = trip_vars

        # Minimum bus departure headway
        min_gap = int(data["minimum_gap"])
        for idx, (first, second) in enumerate(zip(trip_vars, trip_vars[1:])):
            model.addConstr(
                gp.quicksum(t * v for t, v in second.items())
                - gp.quicksum(t * v for t, v in first.items())
                >= min_gap,
                name=f"bus_headway_{line}_{idx}",
            )

        latest_bus = max(max(by_minute.keys(), default=0), H - 1 + max_off + max_walk)
        queue = model.addVars(range(latest_bus + 1), lb=0.0, name=f"q_{line}")
        share = float(data["share"])

        for t in range(latest_bus + 1):
            incoming = share * gp.quicksum(
                prob * hub_releases[t - d] for d, prob in walking.items() if (t - d) in hub_releases
            )
            if t in by_minute:
                bv = model.addVar(lb=0.0, name=f"b_{line}_{t}")
                model.addConstr(
                    bv <= float(instance.bus_capacity) * gp.quicksum(by_minute[t]),
                    name=f"bus_cap_{line}_{t}",
                )
                boarding: gp.LinExpr | gp.Var | float = bv
            else:
                boarding = 0.0
            q_prev = queue[t - 1] if t > 0 else 0.0
            model.addConstr(queue[t] == q_prev + incoming - boarding, name=f"bus_bal_{line}_{t}")

        model.addConstr(queue[latest_bus] == 0.0, name=f"bus_clear_{line}")
        bus_wait += queue.sum()

    return z_vars, bus_wait


def solve_monolithic(
    instance: Instance,
    config: SolveConfig,
    formulation: str = "3index",
) -> SolveResult:
    """Solve Chapter 3 Model [PM] directly with Gurobi (Base-Gurobi baseline).

    Parameters
    ----------
    instance : Instance
        MCTH benchmark instance.
    config : SolveConfig
        Solver settings (horizon parameters, weights, time limit, MIP gap).
    formulation : {'3index', 'queue_flow'}
        Whether to use the original 3-index boarding variables or the compact Queue-Flow state.
    """
    t0 = perf_counter()
    H = instance.horizon
    gap = instance.rail_minimum_gap
    cap = instance.rail_car_capacity
    op_w, me_w, bu_w = config.weights

    with gp.Model(f"mcth_monolithic_{formulation}") as model:
        model.Params.OutputFlag = 1 if config.verbose else 0
        model.Params.Threads = config.threads
        model.Params.Seed = config.seed
        model.Params.MIPGap = config.mip_gap
        model.Params.TimeLimit = config.time_limit

        # 1. Metro train dispatch and flexible composition variables x_{nt}
        x = model.addVars(range(H), range(1, config.max_cars + 1), vtype=GRB.BINARY, name="x")
        y = model.addVars(range(H), vtype=GRB.BINARY, name="y")
        for t in range(H):
            model.addConstr(y[t] == x.sum(t, "*"), name=f"dispatch_link_{t}")
        for t in range(H - gap + 1):
            model.addConstr(gp.quicksum(y[s] for s in range(t, t + gap)) <= 1.0, name=f"metro_headway_{t}")

        seats = {
            t: cap * gp.quicksum(n * x[t, n] for n in range(1, config.max_cars + 1)) for t in range(H)
        }
        for t in range(H):
            model.addConstr(
                gp.quicksum(seats[s] for s in range(max(0, t - instance.rail_cycle + 1), t + 1))
                <= cap * instance.occupancy,
                name=f"fleet_{t}",
            )

        # 2. Metro passenger flows (either 3-index or equivalent Queue-Flow)
        if formulation == "3index":
            loads: dict[tuple[int, int], gp.LinExpr] = defaultdict(gp.LinExpr)
            hub_releases: dict[int, gp.LinExpr] = defaultdict(gp.LinExpr)
            metro_wait = gp.LinExpr()
            for idx, (o, d, m, mass) in enumerate(instance.demand):
                side = direction(o, d)
                link = segments(o, d, instance.stations)
                off = instance.offset[side]
                board = model.addVars(range(m, H), lb=0.0, name=f"dy_{idx}")
                model.addConstr(board.sum() == mass, name=f"mass_{idx}")
                for t, bv in board.items():
                    metro_wait.addTerms(t - m, bv)
                    for s in link:
                        loads[(t, s)].addTerms(1.0, bv)
                    if d == instance.hub:
                        hub_releases[t + off].addTerms(instance.transfer_fraction, bv)
        elif formulation == "queue_flow":
            qf = add_queue_flow_block(model, instance, instance.demand, y_dispatch=y, prefix="qf")
            loads = qf.loads
            hub_releases = qf.hub_releases
            metro_wait = qf.wait_expr
        else:
            raise ValueError(f"Unknown formulation '{formulation}'. Expected '3index' or 'queue_flow'.")

        for (t, s), load_expr in loads.items():
            model.addConstr(load_expr <= seats[t], name=f"metro_cap_{t}_{s}")

        # 3. Feeder-bus timetabling and heterogeneous transfer queues
        z_vars, bus_wait = build_bus_block(model, instance, config, hub_releases, z_vtype=GRB.BINARY)

        # 4. Integrated objective (Eq. 1 of Section 3.2)
        op_cost = gp.quicksum(
            train_operating_cost(n, cap) * var for (_t, n), var in x.items()
        )
        model.setObjective(op_w * op_cost + me_w * metro_wait + bu_w * bus_wait, GRB.MINIMIZE)
        model.optimize()

        dt = perf_counter() - t0
        res = SolveResult(
            method=f"Base-Gurobi ({formulation})",
            instance_code=instance.code,
            status=_status_str(model.Status),
            objective=float(model.ObjVal) if model.SolCount else None,
            lower_bound=float(model.ObjBound) if model.Status != GRB.INFEASIBLE else None,
            mip_gap=float(model.MIPGap) if model.SolCount else None,
            runtime_s=dt,
            nodes=int(model.NodeCount),
        )
        if model.SolCount:
            res.operating_cost = float(op_w * op_cost.getValue())
            res.metro_wait_cost = float(me_w * metro_wait.getValue())
            res.bus_wait_cost = float(bu_w * bus_wait.getValue())
            res.rail_schedule = {t: n for (t, n), v in x.items() if v.X > 0.5}
            res.bus_schedule = {
                line: [next(t for t, v in tr.items() if v.X > 0.5) for tr in trips]
                for line, trips in z_vars.items()
            }
            res.hub_releases = {
                int(t): max(0.0, expr.getValue())
                for t, expr in hub_releases.items()
                if expr.getValue() > 1e-10
            }
        return res

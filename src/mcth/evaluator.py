"""Independent solution feasibility & cost validator.

Verifies any candidate (rail_schedule, bus_schedule, hub_releases) directly against
the original Chapter 3 physical constraints without trusting internal solver models:
  1. Metro minimum headway and rolling-stock cycle fleet constraints;
  2. Feeder-bus departure time windows and minimum headways;
  3. Exact metro passenger assignment feasibility & waiting cost (via independent LP);
  4. Exact feeder-bus chronological queue replay & transfer waiting cost.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import gurobipy as gp
from gurobipy import GRB

from mcth.data import Instance, SolveConfig, SolveResult, direction, segments, train_operating_cost


@dataclass
class ValidationReport:
    feasible: bool
    violations: list[str]
    operating_cost: float
    metro_wait_cost: float
    bus_wait_cost: float
    total_cost: float
    reported_objective: float | None
    abs_obj_diff: float | None


def replay_bus_line(
    instance: Instance,
    line: str,
    departures: list[int],
    hub_releases: dict[int, float],
    use_mean_walking: bool = False,
) -> tuple[float, float]:
    """Chronologically replay a single feeder-bus line and return (total_wait, unserved)."""
    walking = instance.walking_pmf(use_mean_walking)
    share = float(instance.lines[line]["share"])
    arrivals: dict[int, float] = defaultdict(float)
    for release_t, mass in hub_releases.items():
        for lag, prob in walking.items():
            arrivals[int(release_t) + lag] += mass * prob * share

    dep_set = set(departures)
    last_t = max(max(departures, default=0), max(arrivals.keys(), default=0))
    queue = 0.0
    wait = 0.0
    for t in range(last_t + 1):
        queue += arrivals.get(t, 0.0)
        if t in dep_set:
            boarded = min(queue, float(instance.bus_capacity))
            queue -= boarded
        wait += queue
    return wait, queue


def evaluate_bus_schedule(
    instance: Instance,
    bus_schedule: dict[str, list[int]],
    hub_releases: dict[int, float],
    use_mean_walking: bool = False,
) -> tuple[float, float]:
    """Return (total_bus_wait_minutes, total_unserved_passengers) across all lines."""
    total_wait = 0.0
    total_unserved = 0.0
    for line, deps in bus_schedule.items():
        w, u = replay_bus_line(instance, line, deps, hub_releases, use_mean_walking)
        total_wait += w
        total_unserved += u
    return total_wait, total_unserved


def evaluate_metro_assignment_lp(
    instance: Instance,
    rail_schedule: dict[int, int],
    hub_releases: dict[int, float] | None = None,
) -> tuple[bool, float]:
    """Independently solve the metro passenger assignment LP for a fixed train timetable.

    If `hub_releases` is provided, enforces that hub alighting releases match `hub_releases`
    (within 1e-4), verifying cross-modal flow consistency.
    """
    H = instance.horizon
    cap = instance.rail_car_capacity
    seats = {t: rail_schedule.get(t, 0) * cap for t in range(H)}

    arr: dict[tuple[int, int], dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for o, d, m, mass in instance.demand:
        arr[(o, d)][m] += mass

    with gp.Model("independent_metro_eval") as m:
        m.Params.OutputFlag = 0
        m.Params.Threads = 1
        loads: dict[tuple[int, int], gp.LinExpr] = defaultdict(gp.LinExpr)
        rels: dict[int, gp.LinExpr] = defaultdict(gp.LinExpr)
        wait = gp.LinExpr()

        for (o, d), amap in arr.items():
            fm = min(amap.keys())
            link = segments(o, d, instance.stations)
            side = direction(o, d)
            B = m.addVars(range(fm, H), lb=0.0)
            Q = m.addVars(range(fm, H - 1), lb=0.0)
            for t in range(fm, H):
                qp = Q[t - 1] if t > fm else 0.0
                qc = Q[t] if t < H - 1 else 0.0
                m.addConstr(qc - qp + B[t] == amap.get(t, 0.0))
                if t < H - 1:
                    wait.addTerms(1.0, qc)
                if seats[t] == 0:
                    B[t].UB = 0.0
                for s in link:
                    loads[t, s].addTerms(1.0, B[t])
                if d == instance.hub:
                    rels[t + instance.offset[side]].addTerms(instance.transfer_fraction, B[t])

        for (t, _s), expr in loads.items():
            m.addConstr(expr <= float(seats[t]))

        if hub_releases is not None:
            all_r = set(rels.keys()) | set(hub_releases.keys())
            for r_t in all_r:
                target = hub_releases.get(r_t, 0.0)
                if r_t in rels:
                    m.addConstr(rels[r_t] >= target - 1e-4)
                    m.addConstr(rels[r_t] <= target + 1e-4)

        m.setObjective(wait, GRB.MINIMIZE)
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            return False, float("inf")
        return True, float(m.ObjVal)


def validate_solution(
    instance: Instance,
    result: SolveResult,
    config: SolveConfig,
    tol: float = 1e-2,
) -> ValidationReport:
    """Independently check all physical constraints and recompute exact objective value."""
    violations: list[str] = []
    H = instance.horizon
    gap = instance.rail_minimum_gap
    op_w, me_w, bu_w = config.weights

    # 1. Metro dispatch times, compositions, headways, and rolling-stock cycle fleet
    rail = {int(t): int(n) for t, n in result.rail_schedule.items()}
    ticks = sorted(rail.keys())
    for t, n in rail.items():
        if not (0 <= t < H):
            violations.append(f"Metro dispatch time {t} outside [0, {H - 1}].")
        if not (1 <= n <= config.max_cars):
            violations.append(f"Metro composition {n} at t={t} outside [1, {config.max_cars}].")
    for t1, t2 in zip(ticks, ticks[1:]):
        if t2 - t1 < gap:
            violations.append(f"Metro headway violation: t1={t1}, t2={t2} < {gap}.")
    for t in range(H):
        used = sum(rail.get(s, 0) for s in range(max(0, t - instance.rail_cycle + 1), t + 1))
        if used > instance.occupancy:
            violations.append(f"Fleet capacity violation at t={t}: {used} > {instance.occupancy}.")

    # 2. Feeder-bus windows and minimum headways
    for line, data in instance.lines.items():
        if line not in result.bus_schedule:
            violations.append(f"Missing feeder-bus schedule for line {line}.")
            continue
        deps = result.bus_schedule[line]
        windows = instance.candidate_bus_windows(line, config.holding)
        if len(deps) != len(windows):
            violations.append(f"Bus line {line}: expected {len(windows)} trips, got {len(deps)}.")
            continue
        for idx, (d_t, win) in enumerate(zip(deps, windows)):
            if d_t not in win:
                violations.append(f"Bus {line} trip {idx}: departure {d_t} not in {win}.")
        for d1, d2 in zip(deps, deps[1:]):
            if d2 - d1 < int(data["minimum_gap"]):
                violations.append(f"Bus {line} headway violation: {d2} - {d1} < {data['minimum_gap']}.")

    # 3. Exact operating, metro waiting, and bus waiting costs
    op_cost = op_w * sum(train_operating_cost(n, instance.rail_car_capacity) for n in rail.values())
    metro_ok, metro_wait_min = evaluate_metro_assignment_lp(
        instance, rail, result.hub_releases if result.hub_releases else None
    )
    if not metro_ok:
        violations.append("Metro passenger assignment LP infeasible for reported rail schedule / hub releases.")
    metro_cost = me_w * metro_wait_min if metro_ok else float("inf")

    bus_wait_min, unserved = evaluate_bus_schedule(
        instance, result.bus_schedule, result.hub_releases, config.use_mean_walking
    )
    if unserved > 1e-4:
        violations.append(f"Feeder-bus unserved transfer passengers: {unserved:.6f} > 0.")
    bus_cost = bu_w * bus_wait_min

    total_cost = op_cost + metro_cost + bus_cost
    abs_diff = abs(total_cost - result.objective) if result.objective is not None else None
    if abs_diff is not None and abs_diff > max(tol, 1e-3 * abs(total_cost)):
        violations.append(
            f"Objective mismatch: independent={total_cost:.4f} vs reported={result.objective:.4f} (diff={abs_diff:.4f})."
        )

    return ValidationReport(
        feasible=(len(violations) == 0),
        violations=violations,
        operating_cost=op_cost,
        metro_wait_cost=metro_cost,
        bus_wait_cost=bus_cost,
        total_cost=total_cost,
        reported_objective=result.objective,
        abs_obj_diff=abs_diff,
    )

"""Section 4.3.1: Initial Master Problem Strengthening via First-Segment Relaxation (Prop. 4.1).

Implements constraints (eq:bd-aux-completion)--(eq:bd-aux-domain) in compact origin-level
queue-flow form: for each direction r, auxiliary non-hub boarding variables account only
for passengers boarding at each origin station i (ignoring upstream on-board occupancy):

    sum_{j : (i,j) in P_r} B_tilde_{i,t} <= C * sum_n n * x_{nt} - Psi_{it}(y),
    theta_r >= c^W * sum_i sum_{t=0}^{T-2} Q_tilde_{i,t}.

By Proposition 4.1, every feasible solution of [SP_r] induces a feasible auxiliary
assignment with identical waiting cost, providing a valid initial lower bound on theta_r.
"""

from __future__ import annotations

from collections import defaultdict

import gurobipy as gp

from mcth.data import Instance, direction


def add_first_segment_strengthening(
    model: gp.Model,
    instance: Instance,
    metro_wait_weight: float,
    seats: dict[int, gp.LinExpr],
    hub_loads: dict[tuple[int, int], gp.LinExpr],
    theta: dict[str, gp.Var],
    sides: tuple[str, ...] = ("UP", "DOWN"),
) -> None:
    """Add Proposition 4.1 first-segment relaxation constraints to the Benders MP."""
    H = instance.horizon
    S = instance.n_segments_per_dir

    # Aggregate non-hub demand by (direction, origin_station, minute)
    orig_arr: dict[tuple[str, int], dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for o, d, m, mass in instance.demand:
        if d == instance.hub:
            continue
        side = direction(o, d)
        if side in sides:
            orig_arr[(side, o)][m] += mass

    for side in sides:
        if side not in theta:
            continue
        wait_expr = gp.LinExpr()
        for (sd, origin), amap in sorted(orig_arr.items()):
            if sd != side:
                continue
            # First traversed segment immediately after `origin` in direction `side`
            first_seg = origin if side == "UP" else (S + origin - 1)
            fm = min(amap.keys())
            B_aux = model.addVars(range(fm, H), lb=0.0, name=f"fsB_{side}_{origin}")
            Q_aux = model.addVars(range(fm, H - 1), lb=0.0, name=f"fsQ_{side}_{origin}")
            for t in range(fm, H):
                qp = Q_aux[t - 1] if t > fm else 0.0
                qc = Q_aux[t] if t < H - 1 else 0.0
                model.addConstr(qc - qp + B_aux[t] == amap.get(t, 0.0))
                if t < H - 1:
                    wait_expr.addTerms(1.0, qc)
                # First-segment residual capacity (Eq. eq:bd-aux-capacity)
                hub_occ = hub_loads.get((t, first_seg), 0.0)
                model.addConstr(B_aux[t] <= seats[t] - hub_occ, name=f"fs_cap_{side}_{origin}_{t}")

        model.addConstr(theta[side] >= metro_wait_weight * wait_expr, name=f"fs_lb_{side}")

"""Problem data structures, solver configuration, and shared network helpers.

Notation follows Section 3 and Appendix A of the manuscript:
  - Horizon T = instance.horizon (minutes, 0-indexed t in {0, ..., T - 1})
  - Metro stations I = instance.stations, segments S = I - 1 per direction
  - Directions R = {"UP", "DOWN"}: UP covers segments [0, S - 1], DOWN covers [S, 2S - 1]
  - Train compositions n in {1, ..., max_cars}, carriage capacity C = instance.rail_car_capacity
  - Transfer hub station index hub = instance.hub
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
from math import sqrt
from pathlib import Path
from typing import Any


def train_operating_cost(n_cars: int, car_capacity: int) -> float:
    """Concave round-trip operating cost c_n^M of an n-car metro train (CNY).

    Calibrated to Beijing Metro Changping Line (63.8 km round trip):
        c_n^M = 20 * (14.133 + 2.55 * sqrt(n * C))
    """
    return 20.0 * (14.133 + 2.55 * sqrt(n_cars * car_capacity))


def direction(origin: int, destination: int) -> str:
    """Return travel direction ('UP' or 'DOWN') for an OD pair (origin, destination)."""
    return "UP" if origin < destination else "DOWN"


def segments(origin: int, destination: int, n_stations: int) -> range:
    """Return traversed directional segment indices in {0, ..., 2*(n_stations-1)-1}."""
    s_per_dir = n_stations - 1
    if origin < destination:
        return range(origin, destination)
    return range(s_per_dir + destination, s_per_dir + origin)


def bus_references(line_data: dict[str, Any]) -> list[int]:
    """Return all reference departure times (regular + outside horizon) for a feeder line."""
    return list(line_data["regular"]) + list(line_data["outside"])


@dataclass
class Instance:
    """Immutable representation of one MCTH benchmark instance."""

    code: str
    horizon: int
    rail_minimum_gap: int
    rail_cycle: int
    stations: int
    hub: int
    offset: dict[str, int]
    occupancy: int
    rail_car_capacity: int
    bus_capacity: int
    transfer_fraction: float
    walking_distribution: dict[int, float]
    walking_mean: dict[int, float]
    lines: dict[str, dict[str, Any]]
    demand: list[tuple[int, int, int, float]]
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def n_segments_per_dir(self) -> int:
        return self.stations - 1

    def walking_pmf(self, use_mean: bool = False) -> dict[int, float]:
        return self.walking_mean if use_mean else self.walking_distribution

    def candidate_bus_windows(self, line: str, holding: int) -> list[list[int]]:
        """Return admissible departure time windows T_{lk}^B for each trip k of `line`."""
        data = self.lines[line]
        n_reg = len(data["regular"])
        windows: list[list[int]] = []
        for idx, ref in enumerate(bus_references(data)):
            latest = min(self.horizon - 1, ref + holding) if idx < n_reg else ref + holding
            windows.append(list(range(ref, latest + 1)))
        return windows

    def heavy_direction(self) -> str:
        """Identify the direction ('UP' or 'DOWN') with larger non-hub passenger demand.

        Used by Section 4.3 (heavy-direction embedding into the Benders master problem).
        """
        totals = {"UP": 0.0, "DOWN": 0.0}
        for o, d, _m, mass in self.demand:
            if d != self.hub:
                totals[direction(o, d)] += mass
        return "UP" if totals["UP"] >= totals["DOWN"] else "DOWN"

    def demand_summary(self) -> dict[str, Any]:
        """Precompute aggregated directional, segment, and hub arrival profiles."""
        H = self.horizon
        S = self.n_segments_per_dir
        seg_arr = [[0.0] * (2 * S) for _ in range(H)]
        all_by_side = {"UP": [0.0] * H, "DOWN": [0.0] * H}
        nonhub_by_side = {"UP": [0.0] * H, "DOWN": [0.0] * H}
        nonhub_seg = [[0.0] * (2 * S) for _ in range(H)]
        hub_by_origin: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        hub_total = [0.0] * H
        hub_by_side = {"UP": [0.0] * H, "DOWN": [0.0] * H}

        for o, d, m, mass in self.demand:
            side = direction(o, d)
            all_by_side[side][m] += mass
            link = segments(o, d, self.stations)
            for s in link:
                seg_arr[m][s] += mass
            if d == self.hub:
                hub_by_origin[o][m] += mass
                hub_total[m] += mass
                hub_by_side[side][m] += mass
            else:
                nonhub_by_side[side][m] += mass
                for s in link:
                    nonhub_seg[m][s] += mass

        return dict(
            seg_arr=seg_arr,
            all_by_side=all_by_side,
            nonhub_by_side=nonhub_by_side,
            nonhub_seg=nonhub_seg,
            hub_by_origin=hub_by_origin,
            hub_total=hub_total,
            hub_by_side=hub_by_side,
        )


def load_instance(path: str | Path) -> Instance:
    """Load an MCTH instance JSON file into an `Instance` dataclass."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return Instance(
        code=raw.get("code", p.stem),
        horizon=int(raw["horizon"]),
        rail_minimum_gap=int(raw["rail_minimum_gap"]),
        rail_cycle=int(raw["rail_cycle"]),
        stations=int(raw["stations"]),
        hub=int(raw["hub"]),
        offset={k: int(v) for k, v in raw["offset"].items()},
        occupancy=int(raw["occupancy"]),
        rail_car_capacity=int(raw["rail_car_capacity"]),
        bus_capacity=int(raw["bus_capacity"]),
        transfer_fraction=float(raw["transfer_fraction"]),
        walking_distribution={int(k): float(v) for k, v in raw["walking_distribution"].items()},
        walking_mean={int(k): float(v) for k, v in raw["walking_mean"].items()},
        lines=raw["lines"],
        demand=[(int(o), int(d), int(m), float(mass)) for o, d, m, mass in raw["demand"]],
        raw=raw,
    )


@dataclass
class SolveConfig:
    """Clean, modular configuration toggling each paper component independently.

    Every boolean switch corresponds 1-to-1 to a method documented in Chapter 4:
      - use_queue_flow:                Generalizable Method 1 (Compact Queue-Flow State Reformulation)
      - use_dispatch_dag:              Generalizable Method 2 (Dispatch-Path DAG & Waiting Epigraph)
      - use_capacity_consistency:      Innovation 1 (Section 4.2: Prop. 1-2, Thm. 1, [SEP] & Convex-Hull Cuts)
      - use_conditional_bus_projection:Innovation 2 (Theorem 4.5: Exact Conditional Bus Min-Cut/DP Projection)
      - embed_heavy_direction:         Section 4.3: Embed heavier non-hub direction in MP (1 SP left)
      - use_first_segment_strengthening: Section 4.3.1: Prop. 4.1 First-Segment Relaxation
      - use_mlp_init:                  Section 4.3.2: PyTorch MLP initial feasible solution + [REP]
      - use_likelihood_reduction:      Section 4.3.3: Logistic regression Two-Phase variable reduction
    """

    # Problem parameters
    max_cars: int = 6
    holding: int = 3
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0)  # (c_op, c_metro_wait, c_bus_wait)
    use_mean_walking: bool = False

    # Generalizable reformulation modules
    use_queue_flow: bool = True
    use_dispatch_dag: bool = True

    # Flagship theoretical innovations
    use_capacity_consistency: bool = True
    use_conditional_bus_projection: bool = True

    # Section 4.3 acceleration modules
    embed_heavy_direction: bool = False
    use_first_segment_strengthening: bool = False
    use_mlp_init: bool = False
    use_likelihood_reduction: bool = False

    # Learning & two-phase budgets (Section 4.3.2 & 4.3.3)
    phase1_time_limit: float = 10.0
    likelihood_threshold_x: float = 0.15
    likelihood_threshold_z: float = 0.15

    # Solver execution settings
    time_limit: float = 60.0
    mip_gap: float = 1e-4
    threads: int = 4
    seed: int = 20260621
    verbose: bool = False

    @classmethod
    def base_bd(cls, **kwargs: Any) -> "SolveConfig":
        """Classical Partial Benders baseline (Section 4.1 only, no enhancements)."""
        defaults = dict(
            use_queue_flow=True,
            use_dispatch_dag=False,
            use_capacity_consistency=False,
            use_conditional_bus_projection=False,
            embed_heavy_direction=False,
            use_first_segment_strengthening=False,
            use_mlp_init=False,
            use_likelihood_reduction=False,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def ebd(cls, **kwargs: Any) -> "SolveConfig":
        """Full Exact Enhanced Benders Decomposition (Queue-Flow + DAG + CC + Thm 4.5 Bus)."""
        defaults = dict(
            use_queue_flow=True,
            use_dispatch_dag=True,
            use_capacity_consistency=True,
            use_conditional_bus_projection=True,
            embed_heavy_direction=False,
            use_first_segment_strengthening=False,
            use_mlp_init=False,
            use_likelihood_reduction=False,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def l_ebd(cls, **kwargs: Any) -> "SolveConfig":
        """Learning-Enhanced Benders Decomposition (EBD + MLP init + Two-Phase reduction)."""
        defaults = dict(
            use_queue_flow=True,
            use_dispatch_dag=True,
            use_capacity_consistency=True,
            use_conditional_bus_projection=True,
            embed_heavy_direction=False,
            use_first_segment_strengthening=False,
            use_mlp_init=True,
            use_likelihood_reduction=True,
        )
        defaults.update(kwargs)
        return cls(**defaults)


@dataclass
class SolveResult:
    """Standardized solver output returned by all monolithic and Benders methods."""

    method: str
    instance_code: str
    status: str
    objective: float | None
    lower_bound: float | None
    mip_gap: float | None
    runtime_s: float
    nodes: int
    operating_cost: float | None = None
    metro_wait_cost: float | None = None
    bus_wait_cost: float | None = None
    rail_schedule: dict[int, int] = field(default_factory=dict)
    bus_schedule: dict[str, list[int]] = field(default_factory=dict)
    hub_releases: dict[int, float] = field(default_factory=dict)
    benders_cuts: int = 0
    cc_cuts: int = 0
    bus_cuts: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

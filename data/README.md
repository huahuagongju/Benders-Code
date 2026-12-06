# Benchmark Data Description

This directory contains:

1. **`toy_example1.json`** — The 4-station numerical example from Section 4.2 (Example 1) of the paper, demonstrating how fractional train compositions satisfy all station-by-station average capacity constraints while violating the Capacity-Consistency valid inequality (`12 > 11`).
2. **`instances/*.json`** — Seven representative real-world Beijing Metro Changping Line benchmark instances (`30-3-A`, `30-3-B`, `30-5-A`, `60-3-A`, `60-3-B`, `60-3-C`, `60-4-A`) covering morning peak (`A`), off-peak (`B`), and evening peak (`C`) regimes, minimum headways $h_{\min} \in \{3, 4, 5\}$ min, and horizons $T \in \{30, 60\}$ min.

## Instance JSON Schema

Each instance file is a self-contained JSON dictionary with the following fields (all internal solver hints have been stripped):

| Field | Type | Description |
| :--- | :--- | :--- |
| `code` | `str` | Instance identifier `<horizon>-<min_headway>-<period>` |
| `horizon` | `int` | Planning horizon $T$ (minutes) |
| `rail_minimum_gap` | `int` | Minimum metro departure headway $H$ (minutes) |
| `rail_cycle` | `int` | Full metro round-trip cycle duration $P$ (minutes) |
| `stations` | `int` | Number of metro stations $I$ (12 on Changping Line) |
| `hub` | `int` | Transfer hub station index (0-based, `7` = Xi'erqi / hub) |
| `offset` | `dict` | Equivalent-time arrival offset at the hub by direction (`UP`, `DOWN`) |
| `occupancy` | `int` | Total available metro carriages $F$ in one cycle |
| `rail_car_capacity` | `int` | Capacity per carriage $C$ (passengers) |
| `bus_capacity` | `int` | Residual capacity per feeder-bus trip $C'$ (passengers) |
| `transfer_fraction` | `float` | Share of hub-alighting passengers transferring to feeder buses |
| `walking_distribution` | `dict[str, float]` | Empirical heterogeneous transfer walking-time PMF $\pi_d$ |
| `walking_mean` | `dict[str, float]` | Homogeneous mean-walking-time PMF (for sensitivity benchmarks) |
| `lines` | `dict` | Feeder-bus lines with `share`, `minimum_gap`, `regular`, and `outside` reference departure times |
| `demand` | `list[list]` | Time-dependent OD demand tuples `[origin, destination, arrival_minute, passenger_mass]` |

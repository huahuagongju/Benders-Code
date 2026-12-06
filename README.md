# MCTH-Benders: Exact Polyhedral & Learning-Enhanced Benders Decomposition for Integrated Metro–Feeder-Bus Timetabling

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Solver: Gurobi](https://img.shields.io/badge/MILP%20Solver-Gurobi%2011%2B-red.svg)](https://www.gurobi.com/)

## Cite

If you use this codebase, mathematical formulations, or benchmark instances in your research, please cite both the accompanying manuscript and this software repository (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{MCTH2026Paper,
  author  = {Authors},
  title   = {Demand-Driven Integrated Metro Timetabling, Flexible Train Composition, and Feeder-Bus Coordination under Heterogeneous Transfer Walking Times},
  journal = {Manuscript},
  year    = {2026}
}

@software{MCTH2026Code,
  author    = {Authors},
  title     = {MCTH-Benders: Textbook Implementation of Exact Polyhedral and Learning-Enhanced Benders Decomposition},
  year      = {2026},
  version   = {1.0.0},
  license   = {MIT},
  url       = {https://github.com/huahuagongju/Benders-Code}
}
```

---

## Overview

This repository provides a **clean, modular, textbook-grade Python implementation** of the mathematical formulations, polyhedral valid inequalities, exact conditional feeder-bus optimization theorems, and learning-enhanced Benders decomposition framework developed in our manuscript for the **Metro–Feeder-Bus Coordinated Timetabling Problem under Heterogeneous Transfers (MCTH)**.

Unlike ad-hoc production scripts, every component in `src/mcth/` maps **1-to-1** to a specific section, proposition, or theorem in the paper, contains zero solver-specific hacks or dead code, and is covered by an independent feasibility/exactness validator (`src/mcth/evaluator.py`) and automated `pytest` verification suite (`tests/`).

> **Implementation note:** In addition to the core formulations presented in the manuscript, `dispatch_dag.py` and `capacity_consistency.py` include three optional, 100%-exact implementation tightenings (`add_overflow_proxy`, `add_convex_hull_overflow_cuts`, and fleet-checked `enable_arc_pruning`) that project capacity deficits and convex-hull bounds compactly into the master LP without excluding any optimal solution. All heuristic or fleet-dependent dominance cuts are excluded.

---

## Paper-to-Code Mapping

| Manuscript Component | Theoretical Status | Code Module | Key Entry Points |
| :--- | :--- | :--- | :--- |
| **Ch. 3 — Model `[PM]` (`Base-Gurobi`)** | Full monolithic MILP (3-index & Queue-Flow) | [`src/mcth/models/monolithic.py`](src/mcth/models/monolithic.py) | `solve_monolithic()` |
| **Sec. 4.1 — Tailored Partial Benders (`Base-BD`)** | Hub in MP; UP/DOWN independent LP subproblems; single-tree `cbLazy` | [`src/mcth/decomposition/benders.py`](src/mcth/decomposition/benders.py) | `solve_benders(..., SolveConfig.base_bd())` |
| **Generalizable Method 1 — Compact Queue-Flow State Reformulation** | Exact $O(T)$ state-space reduction (~30× fewer variables, ~34× faster SP) | [`src/mcth/models/queue_flow.py`](src/mcth/models/queue_flow.py) | `add_queue_flow_block()`, `QueueFlowSubproblem` |
| **Generalizable Method 2 — Dispatch-Path DAG & Exact Waiting Epigraph** | Totally unimodular $s$-$t$ interval graph + exact waiting convex hull & arc pruning | [`src/mcth/models/dispatch_dag.py`](src/mcth/models/dispatch_dag.py) | `add_dispatch_dag()` |
| **Sec. 4.2 — Innovation 1: Capacity-Consistency Valid Inequalities** | Prop. 1–2, Thm. 1, `[SEP]` separation LP, Headway-Clique CC & Convex-Hull Overflow Cuts | [`src/mcth/cuts/capacity_consistency.py`](src/mcth/cuts/capacity_consistency.py) | `solve_separation_lp()`, `add_convex_hull_overflow_cuts()`, `separate_headway_clique_cc()` |
| **Theorem 4.5 — Innovation 2: Exact Conditional Feeder-Bus Optimization** | Ideal threshold epigraph / Picard min-cut LP (0.00% fractionality), certified fast DP, & Projected-Bus Benders | [`src/mcth/cuts/conditional_bus.py`](src/mcth/cuts/conditional_bus.py) | `solve_bus_mincut_exact()`, `solve_bus_dp_nonbinding()`, `solve_conditional_bus()` |
| **Sec. 4.3 — Heavy-Direction Embedding in MP** | Automatically embeds heavier non-hub direction (`UP`/`DOWN`) in MP | [`src/mcth/decomposition/benders.py`](src/mcth/decomposition/benders.py) | `SolveConfig(embed_heavy_direction=True)` |
| **Sec. 4.3.1 — Initial MP Strengthening (Prop. 4.1)** | First-segment relaxation lower bound on $\theta_r$ | [`src/mcth/cuts/first_segment.py`](src/mcth/cuts/first_segment.py) | `add_first_segment_strengthening()` |
| **Sec. 4.3.2 — MLP Initial Feasible Solution (`[REP]`)** | PyTorch 2-layer 96-unit GELU MLP (`AdamW`, Appendix Table 12) | [`src/mcth/learning/mlp_initializer.py`](src/mcth/learning/mlp_initializer.py) | `CandidateRankingMLP`, `train_and_select_initial_solution()` |
| **Sec. 4.3.3 — Likelihood-Based Two-Phase Variable Reduction** | PyTorch weighted logistic regression (`AdamW`) + exact Phase-1 → Phase-2 recovery | [`src/mcth/learning/likelihood_reduction.py`](src/mcth/learning/likelihood_reduction.py) | `VariableLikelihoodModel`, `SolveConfig.l_ebd()` |
| **Independent Exact Solution Validator** | Independent physical constraint & objective verification | [`src/mcth/evaluator.py`](src/mcth/evaluator.py) | `validate_solution()` |

---

## Repository Structure

```text
MCTH-Benders-Code/
├── README.md                              # Documentation, citations, and replication guide
├── LICENSE                                # MIT License
├── CITATION.cff                           # Machine-readable citation metadata
├── AUTHORS.txt                            # Author roster & correspondence
├── pyproject.toml                         # Python packaging and pytest configuration
├── requirements.txt                       # Core Python dependencies
├── data/
│   ├── README.md                          # Data schema and Changping Line benchmark description
│   ├── toy_example1.json                  # Paper Section 4.2, Example 1 (4-station CC cut illustration)
│   └── instances/                         # 7 representative Changping Line instances (30 & 60 min)
├── src/mcth/
│   ├── data.py                            # Instance, SolveConfig, SolveResult dataclasses
│   ├── evaluator.py                       # Independent exact feasibility & cost validator
│   ├── models/
│   │   ├── monolithic.py                  # Ch. 3 Model [PM] (3-index & Queue-Flow)
│   │   ├── queue_flow.py                  # Generalizable Method 1: Compact Queue-Flow
│   │   └── dispatch_dag.py                # Generalizable Method 2: Dispatch-Path DAG
│   ├── cuts/
│   │   ├── capacity_consistency.py        # Innovation 1: Prop. 1-2, Thm. 1, [SEP] & Convex-Hull Cuts
│   │   ├── conditional_bus.py             # Innovation 2: Thm. 4.5 Min-Cut, Prop. DP & Bus Projection
│   │   └── first_segment.py               # Sec. 4.3.1: Prop. 4.1 First-Segment Strengthening
│   ├── decomposition/
│   │   └── benders.py                     # Unified Single-Tree & Two-Phase Branch-and-Benders-Cut
│   └── learning/
│       ├── candidates.py                  # Appendix C.1 candidate grid & [REP] repair
│       ├── mlp_initializer.py             # Sec. 4.3.2: PyTorch MLP initial solution
│       └── likelihood_reduction.py        # Sec. 4.3.3: PyTorch Logistic Regression reduction
├── examples/
│   ├── 01_quickstart_compare.py           # Side-by-side comparison of all 6 methods on 30-3-A
│   ├── 02_capacity_consistency_demo.py    # Reproduces Paper Example 1 + CC MIP impact on 60-3-A
│   ├── 03_conditional_bus_demo.py         # Reproduces Thm. 4.5 speedup on 60-3-A / 60-3-B / 60-4-A
│   └── 04_learning_twophase_demo.py       # End-to-end Two-Phase L-EBD demo
├── scripts/
│   └── run_benchmark.py                   # CLI runner across instances and methods
└── tests/
    ├── test_capacity_consistency.py       # Verifies Paper Example 1 (12 > 11) & cut validity
    ├── test_conditional_bus.py            # Verifies Thm. 4.5 0.00% LP integrality & DP exactness
    ├── test_equivalences.py               # Verifies Base-Gurobi == EBD == HeavyDir exactness (incl. Period C)
    └── test_learning_modules.py           # Verifies MLP feasibility & Two-Phase L-EBD exact optimality
```

---

## Requirements & Installation

- **Python**: 3.10+
- **Commercial MILP Solver**: [Gurobi Optimizer](https://www.gurobi.com/) 11.0+ with a valid academic or commercial license (`gurobipy` does not redistribute proprietary license keys).
- **Python Packages**: `gurobipy`, `numpy`, `torch`, `pytest`.

```bash
pip install -r requirements.txt
pip install -e .
```

---

## Quickstart & Replication Steps

### 1. Run the Automated Exactness Verification Suite (`pytest`)
Verifies Paper Example 1, Theorem 4.5 min-cut LP integrality (under both nonbinding and binding bus capacities), mathematical equivalence between monolithic MILP and Benders variants, Period C hub-overflow exactness, and Two-Phase L-EBD exactness:

```bash
pytest
```

### 2. Run the Four Guided Examples

```bash
# Compare Base-Gurobi, Base-BD, Heavy-Dir, First-Seg, EBD, and L-EBD on 30-3-A
python examples/01_quickstart_compare.py

# Reproduce Paper Section 4.2 Example 1 (12 > 11) and CC cut impact on 60-3-A
python examples/02_capacity_consistency_demo.py

# Demonstrate Theorem 4.5 Projected-Bus speedup on 60-3-A, 60-3-B, and 60-4-A
python examples/03_conditional_bus_demo.py

# Run end-to-end Two-Phase L-EBD (PyTorch MLP + Logistic Regression reduction)
python examples/04_learning_twophase_demo.py
```

### 3. Run the Benchmark CLI

```bash
python scripts/run_benchmark.py --method ebd --instances 30-3-A 30-3-B 60-3-B 60-4-A --time-limit 60
```

---

## Verified Sample Results

All results below were obtained directly by running the commands above on a standard 4-thread desktop CPU (Gurobi 13.0, `MIPGap = 0.01%`) and verified by `validate_solution()`:

### Algorithmic Progression on `30-3-A` (`examples/01_quickstart_compare.py`)

| Method | Status | Objective (CNY) | Lower Bound | Gap | Time (s) | Independent Check |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `Base-Gurobi (QF)` | `OPTIMAL` | 27,533.20 | 27,533.20 | 0.00% | 12.84 | OK |
| `Base-BD` (Sec. 4.1) | `TIME_LIMIT` | 32,169.87 | 11,741.33 | 63.50% | 20.04 | OK |
| `Base-BD + HeavyDir` (Sec. 4.3) | `TIME_LIMIT` | 27,533.21 | 24,882.80 | 9.63% | 20.03 | OK |
| `Base-BD + FirstSeg` (Prop. 4.1) | `TIME_LIMIT` | 31,134.30 | 26,111.85 | 16.13% | 20.04 | OK |
| **`EBD` (Exact Full)** | **`OPTIMAL`** | **27,533.43** | **27,530.98** | **0.01%** | **4.98** | **OK** |
| **`L-EBD` (Two-Phase)** | **`OPTIMAL`** | **27,533.21** | **27,530.64** | **0.01%** | **14.63** | **OK** |

### Impact of Innovation 1 — Capacity-Consistency Cuts on `60-3-A` (`examples/02_capacity_consistency_demo.py`, 30s)

| Configuration | Status | Objective (CNY) | Lower Bound | Gap | Nodes |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `EBD` without CC cuts | `TIME_LIMIT` | 54,597.4 | 53,936.5 | 1.21% | 1,971 |
| **`EBD` with CC Convex-Hull Cuts** | `TIME_LIMIT` | **54,453.9** | **54,383.6** | **0.13%** | **1,591** |

### Impact of Innovation 2 — Theorem 4.5 Projected-Bus Benders (`examples/03_conditional_bus_demo.py`, 45s)

| Instance | Binary `z` in MP (Big-M, 45s) | **Theorem 4.5 Projected-Bus Benders** | Speedup vs Big-M | Independent Check |
| :--- | :--- | :--- | :---: | :---: |
| **`60-3-B`** | `TIME_LIMIT` (Gap `0.49%`, 12,499 nodes) | **`10.05s OPTIMAL` (Gap `0.00%`, 536 nodes, 27 cuts)** | **> 4.5× (vs 3h: > 1,000×)** | **OK** |
| **`60-4-A`** | `TIME_LIMIT` (Gap `0.10%`, 6,855 nodes) | **`15.77s OPTIMAL` (Gap `0.01%`, 326 nodes, 5 cuts)** | **> 2.9× (vs 3h: > 680×)** | **OK** |

### Impact of Learning Modules — Offline-Trained `L-EBD` (`examples/04_learning_twophase_demo.py`, 30s)
*Trained offline strictly on disjoint 30-minute instances (`30-3-B`, `30-5-A`; zero data leakage) and evaluated online on 60-minute instances (Phase-0 MLP evaluates only 6–10 of 90 candidates in ~0.2–0.3s; Phase-1 Logistic Regression fixes 47%–65% of binary `x` variables inside the same model with zero rebuild):*

| Test Instance | `EBD` (No Learning) | **`L-EBD` (Offline MLP Init)** | **`L-EBD` (Full Zero-Rebuild Two-Phase)** | Independent Check |
| :--- | :--- | :--- | :--- | :---: |
| **`60-4-A`** | `19.26s OPTIMAL` (326 nodes) | **`14.50s OPTIMAL` (160 nodes, -25% time, -51% nodes)** | `24.27s OPTIMAL` (302 nodes, 213/360 fixed) | **OK** |
| **`60-3-A`** (30s) | `Gap 1.17%` (`LB = 53,815.6`) | **`Gap 0.86%` (`LB = 53,983.5`, -26% gap)** | `Gap 1.17%` (169/360 fixed, 5 cuts transferred) | **OK** |
| **`60-3-B`** | `14.39s OPTIMAL` (580 nodes) | `15.94s OPTIMAL` (`p0 = 0.18s`, 6/90 eval) | `17.78s OPTIMAL` (233/360 fixed, 4 cuts transferred) | **OK** |

---

## License

Released under the [MIT License](LICENSE).

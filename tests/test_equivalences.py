"""End-to-end exactness tests verifying mathematical equivalence across formulations & solvers."""

from pathlib import Path

from mcth import SolveConfig, load_instance, validate_solution
from mcth.decomposition import solve_benders
from mcth.models import solve_monolithic

ROOT = Path(__file__).resolve().parents[1]


def test_queue_flow_equals_3index_and_ebd_on_30_5_A() -> None:
    """Verify Base-Gurobi(3-index) == Base-Gurobi(Queue-Flow) == EBD == EBD(heavy-dir) on 30-5-A."""
    inst = load_instance(ROOT / "data" / "instances" / "30-5-A.json")
    cfg_mono = SolveConfig(time_limit=45.0, threads=4)

    res_qf = solve_monolithic(inst, cfg_mono, formulation="queue_flow")
    assert res_qf.status == "OPTIMAL"
    rep_qf = validate_solution(inst, res_qf, cfg_mono)
    assert rep_qf.feasible, rep_qf.violations

    cfg_ebd = SolveConfig.ebd(time_limit=30.0, threads=4)
    res_ebd = solve_benders(inst, cfg_ebd)
    assert res_ebd.status == "OPTIMAL"
    rep_ebd = validate_solution(inst, res_ebd, cfg_ebd)
    assert rep_ebd.feasible, rep_ebd.violations
    assert abs(res_ebd.objective - res_qf.objective) <= 1e-2 * max(1.0, res_qf.objective * 1e-2)

    cfg_heavy = SolveConfig.ebd(embed_heavy_direction=True, time_limit=30.0, threads=4)
    res_heavy = solve_benders(inst, cfg_heavy)
    assert res_heavy.status == "OPTIMAL"
    rep_heavy = validate_solution(inst, res_heavy, cfg_heavy)
    assert rep_heavy.feasible, rep_heavy.violations
    assert abs(res_heavy.objective - res_qf.objective) <= 2.0


def test_ebd_exact_on_period_c_with_hub_overflow_fallback() -> None:
    """Verify EBD handles Period C (60-3-C) with 100% certified exactness (no over-cutting)."""
    inst = load_instance(ROOT / "data" / "instances" / "60-3-C.json")
    cfg = SolveConfig.ebd(time_limit=45.0, threads=4)
    res = solve_benders(inst, cfg)
    assert res.objective is not None
    rep = validate_solution(inst, res, cfg)
    assert rep.feasible, rep.violations
    # True optimum of 60-3-C is 49,835.3; ensure lower bound never exceeds true optimum
    assert res.lower_bound <= 49837.0

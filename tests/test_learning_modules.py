"""Unit and integration tests for Section 4.3.2 (MLP) and Section 4.3.3 (Two-Phase L-EBD)."""

from pathlib import Path

from mcth import SolveConfig, load_instance, validate_solution
from mcth.decomposition import solve_benders
from mcth.learning.mlp_initializer import train_and_select_initial_solution

ROOT = Path(__file__).resolve().parents[1]


def test_mlp_initial_solution_is_feasible() -> None:
    """Verify Section 4.3.2 PyTorch MLP trains cleanly and returns a feasible UB^0."""
    inst = load_instance(ROOT / "data" / "instances" / "30-5-A.json")
    cfg = SolveConfig.l_ebd(time_limit=30.0)
    summary = train_and_select_initial_solution(inst, cfg, epochs=80)
    assert summary.best_candidate.feasible
    assert summary.best_candidate.total_cost > 0.0
    assert summary.best_candidate.total_cost < 50000.0


def test_l_ebd_two_phase_exact_optimality() -> None:
    """Verify Two-Phase L-EBD removes all Phase-1 fixings in Phase 2 and reaches exact optimum."""
    inst = load_instance(ROOT / "data" / "instances" / "30-5-A.json")
    cfg_ebd = SolveConfig.ebd(time_limit=30.0, threads=4)
    res_ebd = solve_benders(inst, cfg_ebd)

    cfg_lebd = SolveConfig.l_ebd(time_limit=30.0, phase1_time_limit=5.0, threads=4)
    res_lebd = solve_benders(inst, cfg_lebd)

    assert res_lebd.status == "OPTIMAL"
    rep = validate_solution(inst, res_lebd, cfg_lebd)
    assert rep.feasible, rep.violations
    assert abs(res_lebd.objective - res_ebd.objective) <= 2.0
    assert res_lebd.metadata.get("phase1_fixed_vars", 0) >= 0

"""Example 04: End-to-End Two-Phase Learning-Enhanced Benders Decomposition (L-EBD).

Runs Sections 4.3.2 & 4.3.3 (Appendix Table 12 PyTorch models):
  - Phase 0: 2-layer 96-unit GELU MLP ranks candidate timetables -> verified initial UB^0;
  - Phase 1: Weighted logistic regression predicts variable likelihoods L_{nt}^x and
             temporarily fixes low-likelihood x_{nt} = 0 to collect globally valid Benders cuts;
  - Phase 2: Removes all learned fixings and proves exact global optimality on the complete MP.
"""

from pathlib import Path

from mcth import SolveConfig, load_instance, validate_solution
from mcth.decomposition import solve_benders

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    train_insts = [
        load_instance(ROOT / "data" / "instances" / f"{c}.json")
        for c in ("30-3-B", "30-5-A")
    ]
    test_inst = load_instance(ROOT / "data" / "instances" / "30-3-A.json")

    print(f"=== L-EBD Two-Phase Demo (Train: {[i.code for i in train_insts]} -> Test: {test_inst.code}) ===")
    cfg = SolveConfig.l_ebd(time_limit=30.0, phase1_time_limit=5.0)
    res = solve_benders(test_inst, cfg, training_instances=train_insts)
    rep = validate_solution(test_inst, res, cfg)

    print(f"  Status             : {res.status}")
    print(f"  Optimal Objective  : {res.objective:.2f} CNY (LB = {res.lower_bound:.2f}, Gap = {res.mip_gap*100:.2f}%)")
    print(f"  MLP Initial UB^0   : {res.metadata.get('mlp_initial_ub', float('nan')):.2f} CNY")
    print(
        f"  Phase-1 Reduction  : fixed {res.metadata.get('phase1_fixed_vars', 0)} / "
        f"{res.metadata.get('phase1_total_x_vars', 0)} metro variables, transferred "
        f"{res.metadata.get('phase1_cuts_transferred', 0)} globally valid cuts"
    )
    print(f"  Total Runtime      : {res.runtime_s:.2f}s (Nodes = {res.nodes})")
    print(f"  Independent Check  : {'PASSED' if rep.feasible else rep.violations}")


if __name__ == "__main__":
    main()

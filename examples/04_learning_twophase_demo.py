"""Example 04: End-to-End Two-Phase Learning-Enhanced Benders Decomposition (L-EBD).

Demonstrates the offline-train / online-solve workflow of Sections 4.3.2 & 4.3.3
(Appendix Table 12 PyTorch models) with zero data leakage (trained strictly on disjoint
30-minute instances, tested on 60-minute instances):
  - Offline Training: Trains the 2-layer 96-unit GELU MLP on candidate grids and the
                      weighted Logistic Regression on exact optimal solutions x^{*,a};
  - Online Phase 0  : MLP ranks all 90 candidates in ~1 ms and simulates ONLY top-K (~0.2-0.3s);
  - Online Phase 1  : Logistic regression predicts likelihoods L_{nt}^x, temporarily fixes
                      low-likelihood variables x_{nt} = 0 on the SAME master model, and
                      transfers globally valid Benders cuts as Lazy=1;
  - Online Phase 2  : Restores full original binary domain and proves exact global optimality.
"""

from pathlib import Path
from time import perf_counter

from mcth import SolveConfig, load_instance, validate_solution
from mcth.decomposition import solve_benders, train_offline_learning_bundle

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    train_insts = [
        load_instance(ROOT / "data" / "instances" / f"{c}.json")
        for c in ("30-3-B", "30-5-A")
    ]
    print(f"=== Offline Training on Disjoint Split: {[i.code for i in train_insts]} ===")
    t_off = perf_counter()
    bundle = train_offline_learning_bundle(train_insts, SolveConfig.l_ebd(), solve_time_limit=15.0)
    print(
        f"  Offline training finished in {perf_counter() - t_off:.2f}s "
        f"(MLP loss = {bundle.mlp.final_loss:.4f}, LR loss = {bundle.lr_model.final_loss:.4f})\n"
    )

    print("=== Online Comparison: EBD vs L-EBD (MLP) vs L-EBD (Full Two-Phase) ===")
    for code, lim in (("60-3-B", 30.0), ("60-4-A", 30.0), ("60-3-A", 30.0)):
        test_inst = load_instance(ROOT / "data" / "instances" / f"{code}.json")
        print(f"\n--- Test Instance: {code} (limit = {lim:.0f}s) ---")
        for label, cfg, bnd in (
            ("EBD (No Learning)", SolveConfig.ebd(time_limit=lim, threads=4), None),
            (
                "L-EBD (MLP Init)",
                SolveConfig.l_ebd(use_likelihood_reduction=False, time_limit=lim, threads=4),
                bundle,
            ),
            (
                "L-EBD (Full Two-Phase)",
                SolveConfig.l_ebd(time_limit=lim, phase1_time_limit=2.0, threads=4),
                bundle,
            ),
        ):
            res = solve_benders(test_inst, cfg, learning_bundle=bnd)
            rep = validate_solution(test_inst, res, cfg)
            gap_s = f"{res.mip_gap * 100:.2f}%" if res.mip_gap is not None else "--"
            extra = ""
            if bnd is not None:
                p0 = res.metadata.get("phase0_runtime_s", 0.0)
                ev = res.metadata.get("mlp_candidates_evaluated", 0)
                ev_tot = res.metadata.get("mlp_total_candidates", 0)
                extra = f" | p0={p0:.2f}s ({ev}/{ev_tot})"
                if cfg.use_likelihood_reduction:
                    fx = res.metadata.get("phase1_fixed_vars", 0)
                    tx = res.metadata.get("phase1_total_x_vars", 0)
                    ct = res.metadata.get("phase1_cuts_transferred", 0)
                    extra += f", fix={fx}/{tx}, cuts={ct}"
            print(
                f"  {label:22s} | {res.status:10s} | Obj={res.objective:8.1f} | LB={res.lower_bound:8.1f} "
                f"| Gap={gap_s:>6s} | Time={res.runtime_s:5.2f}s | Nodes={res.nodes:4d} "
                f"| Valid={'OK' if rep.feasible else 'FAIL'}{extra}"
            )


if __name__ == "__main__":
    main()

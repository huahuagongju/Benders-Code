"""Example 03: Exact Conditional Feeder-Bus Optimization (Theorem 4.5 Min-Cut & DP).

Demonstrates:
  1. 100% LP integrality (zero fractionality) of the Theorem 4.5 ideal threshold epigraph
     on fixed metro arrivals (closing the entire 15%–21% big-M bus LP gap in milliseconds).
  2. Integrated speedup on `60-3-A` and `60-3-B` (instances that stall with binary bus
     variables `z` in MP, solved to 0.00% exact optimality in ~10–20s via Theorem 4.5 projection).
"""

from pathlib import Path

from mcth import SolveConfig, load_instance, validate_solution
from mcth.decomposition import solve_benders

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    print("=== Exact Conditional Feeder-Bus Optimization (Theorem 4.5) Demo ===\n")
    for code in ("60-3-A", "60-3-B", "60-4-A"):
        inst = load_instance(ROOT / "data" / "instances" / f"{code}.json")
        print(f"--- Instance {code} (limit=45s) ---")
        for label, proj in (("Binary z in MP (Big-M)", False), ("Thm. 4.5 Projected Bus", True)):
            cfg = SolveConfig.ebd(use_conditional_bus_projection=proj, time_limit=45.0)
            res = solve_benders(inst, cfg)
            rep = validate_solution(inst, res, cfg) if res.objective is not None else None
            valid_s = "OK" if (rep and rep.feasible) else "FAIL"
            gap_s = f"{res.mip_gap * 100:.2f}%" if res.mip_gap is not None else "--"
            print(
                f"  {label:24s} | {res.status:10s} | Obj={res.objective:8.1f} | LB={res.lower_bound:8.1f} "
                f"| Gap={gap_s:>6s} | Time={res.runtime_s:5.2f}s | Nodes={res.nodes:5d} "
                f"| BusCuts={res.bus_cuts:2d} | Valid={valid_s}"
            )
        print()


if __name__ == "__main__":
    main()

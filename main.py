"""
Entry point: initialise parameters, build grids, run VFI.
"""
import numpy as np
import time

from params import Params
from solver import HousingTenureSolver


def main():
    # Small grids for quick test; increase for production
    p = Params(
        n_z_y=5, n_eps=3, n_h=8, n_b=10, n_a=40, n_z=80,
        max_iter=100, tol=1e-4,
        sigma_xi=0.1,
        kappa_r=0.02, kappa_f=0.03, kappa_o=0.07,
    )

    print("=" * 60)
    print("Housing Tenure Choice Model  —  VFI")
    print("=" * 60)
    print(f"  State space: n_y={p.n_y}, n_h={p.n_h}, n_b={p.n_b}, n_a={p.n_a}")
    print(f"  r={p.r:.3f}, r_b={p.r_b:.3f}, δ={p.delta:.3f}, μ={p.mu:.3f}")
    print(f"  κ_r={p.kappa_r}, κ_f={p.kappa_f}, κ_o={p.kappa_o}")
    print()

    solver = HousingTenureSolver(p)

    t0 = time.time()
    V_r, V_o = solver.solve(verbose=True)
    elapsed = time.time() - t0

    print(f"\nDone in {elapsed:.1f}s")
    print(f"V_r range: [{V_r.min():.3f}, {V_r.max():.3f}]")
    print(f"V_o range: [{V_o.min():.3f}, {V_o.max():.3f}]")

    # Basic sanity: owners should (on average) have higher value than renters
    # at comparable states
    g = solver.grids
    iy_med = p.n_y // 2
    ih_med = p.n_h // 2
    ia_med = p.n_a // 2
    ib_med = p.n_b // 2
    v_r_mid = V_r[iy_med, ih_med, ia_med]
    v_o_mid = V_o[iy_med, ih_med, ib_med, ia_med]
    print(f"\nMedian state: V_renter={v_r_mid:.4f}  V_owner={v_o_mid:.4f}")

    return solver, V_r, V_o


if __name__ == "__main__":
    solver, V_r, V_o = main()

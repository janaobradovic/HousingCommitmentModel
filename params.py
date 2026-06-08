"""Model parameters."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Params:
    # ------------------------------------------------------------------ #
    # Preferences
    # ------------------------------------------------------------------ #
    beta: float = 0.96      # discount factor
    gamma: float = 2.0      # CRRA curvature of composite good
    nu: float = 0.30        # housing share in composite good u(c,h)
    sigma_xi: float = 0.10  # taste-shock scale (logit smoothing of discrete choices)

    # ------------------------------------------------------------------ #
    # Housing
    # ------------------------------------------------------------------ #
    delta: float = 0.02     # depreciation rate of owner-occupied housing
    mu: float = 0.05        # mortgage amortisation rate (fraction of balance per period)
    lam: float = 0.90       # maximum LTV ratio  λ

    # ------------------------------------------------------------------ #
    # Prices (all constant / partial-equilibrium)
    # ------------------------------------------------------------------ #
    p_h: float = 1.0        # owner-occupied house price (per unit h)
    p_r: float = 0.05       # rental flow price (per unit h per period)

    # ------------------------------------------------------------------ #
    # Interest rates
    # ------------------------------------------------------------------ #
    r: float = 0.03         # return on liquid assets
    r_b: float = 0.045      # fixed mortgage rate  r_b ≥ r typically

    # ------------------------------------------------------------------ #
    # Adjustment costs   0 ≤ κ_r ≤ κ_f ≤ κ_o
    # ------------------------------------------------------------------ #
    kappa_r: float = 0.02   # renter moving cost  (fraction of p_r · h')
    kappa_f: float = 0.03   # owner refinancing cost (fraction of p_h · h, no move)
    kappa_o: float = 0.07   # owner move/buy/sell cost (fraction of p_h · h or h')

    # ------------------------------------------------------------------ #
    # Income process  (jump-diffusion in logs)
    #   z_t = rho_y * z_{t-1} + theta_t * eta_t   (persistent component)
    #     theta_t ~ Bernoulli(pi_eta)
    #     eta_t   ~ N(-sigma_eta^2/2, sigma_eta^2)  (mean-corrected log-normal)
    #   eps_t ~ N(-sigma_eps^2/2, sigma_eps^2)      (i.i.d. transitory)
    #   log y_t = z_t + eps_t
    # ------------------------------------------------------------------ #
    rho_y: float = 0.97       # persistence of z
    sigma_eta: float = 0.15   # std dev of log-shock on arrival
    sigma_eps: float = 0.10   # std dev of transitory shock
    pi_eta: float = 0.05      # arrival probability of persistent shock

    n_z_y: int = 7            # grid points for persistent component z
    n_eps: int = 5            # grid points for transitory component eps

    # ------------------------------------------------------------------ #
    # Grid sizes
    # ------------------------------------------------------------------ #
    n_h: int = 12           # housing / rental unit grid
    n_b: int = 20           # LTV ratio  b̃ = b/(p_h · h) grid  (owners only)
    n_a: int = 80           # liquid assets grid
    n_z: int = 160          # assets-on-hand grid  (adjuster problem)

    # ------------------------------------------------------------------ #
    # Grid bounds
    # ------------------------------------------------------------------ #
    a_min: float = 0.0
    a_max: float = 40.0
    h_min: float = 0.2
    h_max: float = 4.0
    z_min: float = -2.0     # assets-on-hand can be negative (negative equity)
    z_max: float = 50.0

    # ------------------------------------------------------------------ #
    # Solver settings
    # ------------------------------------------------------------------ #
    max_iter: int = 2000
    tol: float = 1e-6
    howard_steps: int = 20   # Howard improvement steps before full update

    def __post_init__(self):
        # Derived: flat income grid size (used by solver as n_y)
        self.n_y: int = self.n_z_y * self.n_eps

        assert self.kappa_r <= self.kappa_f <= self.kappa_o, (
            "Need κ_r ≤ κ_f ≤ κ_o")
        assert 0 < self.lam < 1, "LTV limit must be in (0,1)"
        assert self.r_b >= self.r, "Fixed mortgage rate should be ≥ liquid return"

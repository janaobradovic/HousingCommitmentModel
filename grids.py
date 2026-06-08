"""Grid construction and income-process discretisation."""
import numpy as np
from scipy.stats import norm
from params import Params


# --------------------------------------------------------------------------- #
# Stationary distribution of a Markov chain
# --------------------------------------------------------------------------- #

def stationary_markov(Pi, tol=1e-14):
    """Power-iteration for the stationary distribution of transition matrix Pi."""
    n = Pi.shape[0]
    pi = np.full(n, 1.0 / n)
    for _ in range(10_000):
        pi_new = Pi.T @ pi
        if np.max(np.abs(pi_new - pi)) < tol:
            return pi_new
        pi = pi_new
    return pi


# --------------------------------------------------------------------------- #
# Jump-diffusion income process
# --------------------------------------------------------------------------- #

def discretize_z(n_z, rho, sigma_eta, pi_eta, n_std=3):
    """
    Discretise the persistent component  z_t = rho*z_{t-1} + theta_t*eta_t
      theta_t ~ Bernoulli(pi_eta)
      eta_t   ~ N(-sigma_eta^2/2, sigma_eta^2)   [mean-corrected log-normal]

    Transition is a mixture of:
      - point mass at rho*z_{t-1}                      with prob (1-pi_eta)
      - N(rho*z_{t-1} - sigma_eta^2/2, sigma_eta^2)   with prob  pi_eta
    """
    # Unconditional variance of z via law of total variance
    var_innov = pi_eta * sigma_eta**2 + pi_eta * (1 - pi_eta) * (sigma_eta**2 / 2)**2
    sigma_z   = np.sqrt(var_innov / (1 - rho**2))
    z_mean    = pi_eta * (-sigma_eta**2 / 2) / (1 - rho)

    z_grid = np.linspace(z_mean - n_std * sigma_z, z_mean + n_std * sigma_z, n_z)
    dz     = z_grid[1] - z_grid[0]

    Pi_z = np.zeros((n_z, n_z))
    mu_eta = -sigma_eta**2 / 2   # mean of eta conditional on arrival

    lo = np.concatenate([[-np.inf], z_grid[1:] - dz / 2])
    hi = np.concatenate([z_grid[:-1] + dz / 2, [np.inf]])

    for i, z_prev in enumerate(z_grid):
        z_det = rho * z_prev

        # Shock component: normal CDF differences
        prob_shock = (norm.cdf(hi, loc=z_det + mu_eta, scale=sigma_eta)
                      - norm.cdf(lo, loc=z_det + mu_eta, scale=sigma_eta))
        Pi_z[i] += pi_eta * prob_shock

        # No-shock component: linear interpolation of point mass at z_det
        idx = np.clip(np.searchsorted(z_grid, z_det) - 1, 0, n_z - 2)
        w_hi = np.clip((z_det - z_grid[idx]) / dz, 0.0, 1.0)
        Pi_z[i, idx]     += (1 - pi_eta) * (1 - w_hi)
        Pi_z[i, idx + 1] += (1 - pi_eta) * w_hi

    return z_grid, Pi_z


def discretize_eps(n_eps, sigma_eps, n_std=3):
    """
    Discretise the i.i.d. transitory shock  eps_t ~ N(-sigma_eps^2/2, sigma_eps^2).
    Returns grid points and probability weights (no transition matrix needed).
    """
    mu_eps   = -sigma_eps**2 / 2
    eps_grid = np.linspace(mu_eps - n_std * sigma_eps, mu_eps + n_std * sigma_eps, n_eps)
    deps     = eps_grid[1] - eps_grid[0]

    lo = np.concatenate([[-np.inf], eps_grid[1:] - deps / 2])
    hi = np.concatenate([eps_grid[:-1] + deps / 2, [np.inf]])
    pi_eps = (norm.cdf(hi, loc=mu_eps, scale=sigma_eps)
              - norm.cdf(lo, loc=mu_eps, scale=sigma_eps))

    return eps_grid, pi_eps


def discretize_income(n_z_y, n_eps, rho, sigma_eta, sigma_eps, pi_eta, n_std=3):
    """
    Full income discretisation for the jump-diffusion process.

    Returns
    -------
    Y        : (n_z_y, n_eps) income levels  Y = exp(z + eps), normalised to mean 1
    Pi_z     : (n_z_y, n_z_y) transition matrix for the persistent state
    pi_z     : (n_z_y,) stationary distribution of z
    pi_eps   : (n_eps,) i.i.d. weights for the transitory shock
    z_grid   : (n_z_y,) grid for z
    eps_grid : (n_eps,) grid for eps
    """
    z_grid,   Pi_z   = discretize_z(n_z_y, rho, sigma_eta, pi_eta, n_std)
    eps_grid, pi_eps = discretize_eps(n_eps, sigma_eps, n_std)
    pi_z             = stationary_markov(Pi_z)

    Y = np.exp(z_grid[:, None] + eps_grid[None, :])   # (n_z_y, n_eps)
    Y /= pi_z @ Y @ pi_eps                             # normalise unconditional mean to 1

    return Y, Pi_z, pi_z, pi_eps, z_grid, eps_grid


# --------------------------------------------------------------------------- #
# Asset grid (double-log: very fine resolution near a_min)
# --------------------------------------------------------------------------- #

def discretize_assets(a_min, a_max, n_a):
    """
    Double-log asset grid from a_min to a_max with n_a points.
    Provides much finer spacing near a_min than geomspace.
    """
    ubar   = np.log(1 + np.log(1 + a_max - a_min))
    u_grid = np.linspace(0, ubar, n_a)
    return a_min + np.exp(np.exp(u_grid) - 1) - 1


# --------------------------------------------------------------------------- #
# Main grid builder
# --------------------------------------------------------------------------- #

def build_grids(p: Params):
    """
    Build all grids and return as a dict.

    Income state space
    ------------------
    The jump-diffusion process has a 2-D state (z, eps).  We flatten it into
    a single index  iy = iz * n_eps + ie  so the solver's income loop is
    unchanged.  The joint transition matrix is:

        P_y[iz*n_eps + ie, iz'*n_eps + ie'] = Pi_z[iz, iz'] * pi_eps[ie']

    which is just  kron(Pi_z, ones(n_eps,1) @ pi_eps^T).

    Grids returned
    --------------
    y_grid   : (n_y,)         income levels, n_y = n_z_y * n_eps
    P_y      : (n_y, n_y)     joint income transition matrix
    h_grid   : (n_h,)         housing / rental-unit sizes
    b_grid   : (n_b,)         LTV ratio  b̃ ∈ [0, λ]
    a_grid   : (n_a,)         liquid assets  (double-log spacing)
    z_r_grid : (n_z,)         renter assets-on-hand  z = (1+r)·a
    z_o_grid : (n_z,)         owner  assets-on-hand  z = (1+r)·a + p_h(1-δ)h − (1+r_b)·b̃·p_h·h
    """
    # --- Income ---
    Y, Pi_z, pi_z, pi_eps, z_grid_y, eps_grid = discretize_income(
        p.n_z_y, p.n_eps, p.rho_y, p.sigma_eta, p.sigma_eps, p.pi_eta
    )

    # Flatten 2-D income grid to 1-D for the solver
    y_grid = Y.flatten()                                          # (n_y,)

    # Joint transition:  P_y[iz*n_eps+ie, iz'*n_eps+ie'] = Pi_z[iz,iz'] * pi_eps[ie']
    P_y = np.kron(Pi_z, np.outer(np.ones(p.n_eps), pi_eps))      # (n_y, n_y)

    # --- Housing (geometric: denser at low h) ---
    h_grid = np.geomspace(p.h_min, p.h_max, p.n_h)

    # --- LTV (linear) ---
    b_min  = getattr(p, 'b_min', 0.0)
    b_grid = np.linspace(b_min, p.lam, p.n_b)

    # --- Liquid assets (double-log: very fine near 0) ---
    a_grid = discretize_assets(p.a_min, p.a_max, p.n_a)

    # --- Assets-on-hand (linear, wide enough for all state combinations) ---
    z_r_grid = np.linspace(p.z_min, p.z_max, p.n_z)
    z_o_grid = np.linspace(p.z_min, p.z_max, p.n_z)

    return dict(
        y_grid=y_grid,
        P_y=P_y,
        h_grid=h_grid,
        b_grid=b_grid,
        a_grid=a_grid,
        z_r_grid=z_r_grid,
        z_o_grid=z_o_grid,
    )

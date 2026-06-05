"""Grid construction and income-process discretisation."""
import numpy as np
from params import Params


# --------------------------------------------------------------------------- #
# Rouwenhorst discretisation of AR(1)  (Kopecky & Suen 2010)
# --------------------------------------------------------------------------- #

def rouwenhorst(n: int, rho: float, sigma: float):
    """
    Discretise  y' = rho*y + eps,  eps ~ N(0, sigma^2)
    using the Rouwenhorst (1995) method.

    Returns
    -------
    y_grid : (n,)   log-income grid values
    P      : (n,n)  transition matrix  P[i,j] = Prob(y'=j | y=i)
    """
    sigma_y = sigma / np.sqrt(1 - rho**2)   # unconditional std dev
    y_max = np.sqrt(n - 1) * sigma_y
    y_grid = np.linspace(-y_max, y_max, n)

    p = (1 + rho) / 2
    q = p

    # Build transition matrix recursively
    if n == 2:
        P = np.array([[p, 1-p], [1-q, q]])
    else:
        _, P_nm1 = rouwenhorst(n - 1, rho, sigma)
        top_left  = p * np.pad(P_nm1, ((0,1),(0,1)))
        top_right = (1-p) * np.pad(P_nm1, ((0,1),(1,0)))
        bot_left  = (1-q) * np.pad(P_nm1, ((1,0),(0,1)))
        bot_right = q     * np.pad(P_nm1, ((1,0),(1,0)))
        P = top_left + top_right + bot_left + bot_right
        P[1:-1, :] /= 2   # normalise interior rows

    # Row-normalise to remove floating-point drift
    P /= P.sum(axis=1, keepdims=True)
    return y_grid, P


# --------------------------------------------------------------------------- #
# Grids
# --------------------------------------------------------------------------- #

def build_grids(p: Params):
    """
    Build all grids and return as a dict.

    Grids
    -----
    y_grid   : (n_y,)  log-income values
    P_y      : (n_y, n_y)  income transition matrix
    h_grid   : (n_h,)  housing / rental-unit sizes   [shared by owners & renters]
    b_grid   : (n_b,)  LTV ratio  b̃ ∈ [0, λ]        [owners only; renters use b̃=0]
    a_grid   : (n_a,)  liquid assets                  [curved for extra resolution near 0]
    z_o_grid : (n_z,)  owner  assets-on-hand           z = (1+r)a + p_h(1-δ)h - (1+r_b)b̃p_h h
    z_r_grid : (n_z,)  renter assets-on-hand           z = (1+r)a
    """
    # Income
    log_y, P_y = rouwenhorst(p.n_y, p.rho_y, p.sigma_y)
    y_grid = np.exp(log_y)
    y_grid /= y_grid @ np.linalg.matrix_power(P_y, 500)[0]   # normalise to mean 1

    # Housing (curved: denser at low h)
    h_grid = np.geomspace(p.h_min, p.h_max, p.n_h)

    # LTV (linear)
    b_grid = np.linspace(p.b_min if hasattr(p, 'b_min') else 0.0, p.lam, p.n_b)

    # Liquid assets (curved: denser near 0)
    a_grid = np.geomspace(p.a_min + 1e-4, p.a_max, p.n_a) - 1e-4

    # Assets-on-hand grids (linear, wider range to cover all state combinations)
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

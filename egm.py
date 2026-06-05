"""
Endogenous Grid Method (EGM) helpers with upper-envelope correction.

The upper-envelope step is necessary because the discrete tenure choice
creates potential kinks / non-concavities in the value function.

References
----------
Carroll (2006) – EGM
Clausen & Strub (2020) – upper envelope for EGM
Sciacovelli (2024) JMP – application to housing with adjustment costs
"""
import numpy as np
from scipy.interpolate import interp1d


def _interp(x_new, x_old, y_old, left=None, right=None):
    """Linear interpolation with flat extrapolation by default."""
    if left is None:
        left = y_old[0]
    if right is None:
        right = y_old[-1]
    return np.interp(x_new, x_old, y_old, left=left, right=right)


# --------------------------------------------------------------------------- #
# EGM inversion  (endogenous → exogenous grid)
# --------------------------------------------------------------------------- #

def egm_invert(x_endo, y_endo, x_grid, V_endo):
    """
    Invert the EGM mapping  x_endo(a') → x  to get  a'(x)  on x_grid,
    and return both the policy and value function on x_grid.

    When the mapping is non-monotone (due to discrete-choice kinks), multiple
    segments can cover the same x value.  The upper-envelope step keeps the
    one with the highest value.

    Parameters
    ----------
    x_endo  : (n_a,) endogenous grid points (may be non-monotone)
    y_endo  : (n_a,) corresponding a' choices  (= a_grid by construction)
    x_grid  : (n_x,) exogenous grid on which we want the solution
    V_endo  : (n_a,) value function evaluated at each endogenous point

    Returns
    -------
    y_on_grid : (n_x,) policy  a'(x)
    V_on_grid : (n_x,) value function  V(x)
    """
    n_a = len(x_endo)
    n_x = len(x_grid)

    y_on_grid = np.zeros(n_x)
    V_on_grid = np.full(n_x, -np.inf)

    for j in range(n_a - 1):
        x_lo, x_hi = x_endo[j], x_endo[j + 1]
        if x_lo == x_hi:
            continue

        # Indices in x_grid that fall in this segment
        if x_lo < x_hi:
            mask = (x_grid >= x_lo) & (x_grid <= x_hi)
        else:
            mask = (x_grid >= x_hi) & (x_grid <= x_lo)

        if not mask.any():
            continue

        x_seg = x_grid[mask]

        # Linearly interpolate a'
        frac = (x_seg - x_lo) / (x_hi - x_lo)
        y_seg = y_endo[j] + frac * (y_endo[j + 1] - y_endo[j])

        # Linearly interpolate V to compare with candidate already stored
        v_seg = V_endo[j] + frac * (V_endo[j + 1] - V_endo[j])

        # Upper envelope: keep the segment with higher value
        better = v_seg > V_on_grid[mask]
        y_on_grid[mask] = np.where(better, y_seg, y_on_grid[mask])
        V_on_grid[mask] = np.where(better, v_seg, V_on_grid[mask])

    # Handle points in x_grid below the lowest endogenous point → corner a'=0
    below = x_grid < x_endo.min()
    y_on_grid[below] = 0.0
    V_on_grid[below] = V_endo[np.argmin(x_endo)]  # crude; will be overwritten

    # For any x_grid point never covered (above x_endo.max()), extrapolate flat
    uncovered = V_on_grid == -np.inf
    if uncovered.any():
        y_on_grid[uncovered] = y_endo[np.argmax(x_endo)]
        V_on_grid[uncovered] = V_endo[np.argmax(x_endo)]

    # Enforce a' ≥ 0
    y_on_grid = np.maximum(y_on_grid, 0.0)

    return y_on_grid, V_on_grid


# --------------------------------------------------------------------------- #
# Root-finder over a 1-D grid (bracketed search for FOC zeros)
# --------------------------------------------------------------------------- #

def rootfind_on_grid(foc_values, choice_grid, V_values):
    """
    Find all zero-crossings of foc_values on choice_grid, pick the one that
    maximises V_values (to resolve non-concavities).

    Parameters
    ----------
    foc_values   : (n,) first-order condition evaluated at each grid point
    choice_grid  : (n,) grid over the choice variable
    V_values     : (n,) value function at each grid point

    Returns
    -------
    x_star : scalar optimal choice
    v_star : scalar value at x_star
    idx    : int index into choice_grid closest to x_star
    """
    n = len(foc_values)
    candidates = []

    for i in range(n - 1):
        f0, f1 = foc_values[i], foc_values[i + 1]
        if np.isnan(f0) or np.isnan(f1):
            continue
        if f0 * f1 < 0:
            # Linear interpolation for the zero
            alpha = -f0 / (f1 - f0)
            x_star = choice_grid[i] + alpha * (choice_grid[i + 1] - choice_grid[i])
            v_star = V_values[i] + alpha * (V_values[i + 1] - V_values[i])
            idx = i if abs(V_values[i]) >= abs(V_values[i + 1]) else i + 1
            candidates.append((x_star, v_star, idx))

    if not candidates:
        # No interior crossing: take corner that gives higher V
        if foc_values[0] > 0:          # FOC always positive → corner at upper limit
            return choice_grid[-1], V_values[-1], n - 1
        else:                           # FOC always negative → corner at lower limit
            return choice_grid[0], V_values[0], 0

    # Pick the candidate with highest value
    best = max(candidates, key=lambda t: t[1])
    return best


def interp_at(val, grid, arr, axis=0):
    """Interpolate arr along axis at position val in grid (1-D)."""
    idx = np.searchsorted(grid, val, side='right') - 1
    idx = np.clip(idx, 0, len(grid) - 2)
    frac = (val - grid[idx]) / (grid[idx + 1] - grid[idx] + 1e-14)
    return arr[idx] * (1 - frac) + arr[idx + 1] * frac

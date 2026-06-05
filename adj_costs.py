"""
Adjustment costs.

Notation
--------
t  : current tenure  (0 = renter, 1 = owner)
t' : next tenure
h  : current housing size (state)
h' : next housing size (choice)
"""
import numpy as np


# --------------------------------------------------------------------------- #
# Primitive costs
# --------------------------------------------------------------------------- #

def adj_cost_renter(h_prime, kappa_r, p_r):
    """Renter moving to unit of size h':  Φ_r(h') = κ_r · p^r · h'."""
    return kappa_r * p_r * h_prime


def adj_cost_refinance(h, kappa_f, p_h):
    """Owner refinancing (no move):  Φ_f(h) = κ_f · p^h · h."""
    return kappa_f * p_h * h


def adj_cost_owner(h_prime, kappa_o, p_h):
    """Owner buying/selling/moving:  Φ_o(h') = κ_o · p^h · h'."""
    return kappa_o * p_h * h_prime


# --------------------------------------------------------------------------- #
# Compound adjustment cost
# --------------------------------------------------------------------------- #

def adjustment_cost(h, h_prime, t, t_prime, kappa_r, kappa_f, kappa_o, p_r, p_h):
    """
    Total adjustment cost given current and next-period tenure and housing.

    Parameters
    ----------
    h, h_prime : current and next-period housing size
    t, t_prime : current and next-period tenure  (0=renter, 1=owner)
    kappa_r/f/o: adjustment-cost parameters   (κ_r ≤ κ_f ≤ κ_o)
    p_r, p_h   : rental price, owner-occupied house price

    Returns
    -------
    Phi : scalar adjustment cost
    """
    if t == 0 and t_prime == 0:
        # renter → renter: pay rental adjustment cost only if moving
        return adj_cost_renter(h_prime, kappa_r, p_r) if h_prime != h else 0.0

    if t == 0 and t_prime == 1:
        # renter → owner: buying (owner adjustment cost on new unit)
        return adj_cost_owner(h_prime, kappa_o, p_h)

    if t == 1 and t_prime == 0:
        # owner → renter: selling (owner adjustment cost on current unit)
        return adj_cost_owner(h, kappa_o, p_h)

    if t == 1 and t_prime == 1:
        if h_prime == h:
            # owner → owner, same house: refinance cost
            return adj_cost_refinance(h, kappa_f, p_h)
        else:
            # owner → owner, different house: buy/sell cost on new unit
            return adj_cost_owner(h_prime, kappa_o, p_h)

    raise ValueError(f"Invalid tenure values: t={t}, t_prime={t_prime}")


# --------------------------------------------------------------------------- #
# Effective prices seen by the adjuster's inner optimisation
# --------------------------------------------------------------------------- #

def effective_rental_price(t, p_r, p_h, kappa_r, kappa_o, h_cur):
    """
    When next-period tenure is t'=0 (renter), the cost of choosing h' in
    the adjuster problem.

    The cost splits into:
      - a part proportional to h'  → captured by an effective unit price
      - a fixed part (when t=1)    → subtracted from assets-on-hand z

    Returns
    -------
    p_r_eff  : effective flow price per unit of h'
    phi_fixed: fixed component of adjustment cost (depends on current h, not h')
    """
    if t == 0:
        # renter → renter: moving cost κ_r · p_r · h'
        return (1.0 + kappa_r) * p_r, 0.0
    else:
        # owner → renter: selling cost κ_o · p_h · h  (depends on current h)
        return p_r, kappa_o * p_h * h_cur


def effective_house_price(t, p_h, kappa_o):
    """
    When next-period tenure is t'=1 (owner buying h'), the purchase cost is
    (1 + κ_o) · p_h · h'  regardless of whether the household is currently a
    renter or a moving owner (for the moving-owner case the selling proceeds
    are already in z).

    Returns
    -------
    p_h_eff : effective purchase price per unit of h'
    """
    return (1.0 + kappa_o) * p_h

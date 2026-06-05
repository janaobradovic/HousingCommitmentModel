"""
Utility function and mortgage helpers.

Preferences  (Cobb-Douglas composite good)
-------------------------------------------
  u(c, h) = [(c^(1-ν) · h^ν)^(1-γ)] / (1 - γ)   for γ ≠ 1
           = (1-ν)·log(c) + ν·log(h)               for γ = 1

Marginal utilities
  u_c = (1-ν) · c^{(1-ν)(1-γ)-1} · h^{ν(1-γ)}
  u_h = ν     · c^{(1-ν)(1-γ)}   · h^{ν(1-γ)-1}

Inverse marginal utility w.r.t. c (used in EGM)
  u_c = x  ⟹  c = [x / ((1-ν) · h^{ν(1-γ)})]^{1/[(1-ν)(1-γ)-1]}
"""
import numpy as np


def u(c, h, gamma, nu, floor=1e-10):
    """Period utility.  Clamps c, h > 0."""
    c = np.maximum(c, floor)
    h = np.maximum(h, floor)
    comp = c ** (1 - nu) * h ** nu
    if abs(gamma - 1.0) < 1e-12:
        return np.log(comp)
    return comp ** (1 - gamma) / (1 - gamma)


def u_c(c, h, gamma, nu, floor=1e-10):
    """Marginal utility w.r.t. c."""
    c = np.maximum(c, floor)
    h = np.maximum(h, floor)
    return (1 - nu) * c ** ((1 - nu) * (1 - gamma) - 1) * h ** (nu * (1 - gamma))


def u_h(c, h, gamma, nu, floor=1e-10):
    """Marginal utility w.r.t. h."""
    c = np.maximum(c, floor)
    h = np.maximum(h, floor)
    return nu * c ** ((1 - nu) * (1 - gamma)) * h ** (nu * (1 - gamma) - 1)


def inv_u_c(x, h, gamma, nu, floor=1e-10):
    """
    Invert  u_c(c, h) = x  →  c.

    u_c = (1-ν) · c^{α-1} · h^β
    where α = (1-ν)(1-γ),  β = ν(1-γ)
    c^{α-1} = x / [(1-ν) · h^β]
    c = [x / ((1-ν) · h^β)]^{1/(α-1)}
    """
    h = np.maximum(h, floor)
    x = np.maximum(x, floor)
    alpha = (1 - nu) * (1 - gamma)
    beta = nu * (1 - gamma)
    exponent = 1.0 / (alpha - 1.0)   # α - 1 < 0 for γ > 0
    return (x / ((1 - nu) * h ** beta)) ** exponent


# --------------------------------------------------------------------------- #
# Mortgage
# --------------------------------------------------------------------------- #

def mortgage_payment(b, r_b, mu):
    """
    Fixed-rate mortgage payment:  Ψ(b) = (r_b + μ) · b
    This is interest r_b·b plus amortisation μ·b.
    """
    return (r_b + mu) * b


def next_b_tilde(b_tilde, delta, mu):
    """
    Evolution of LTV ratio for a NON-ADJUSTING owner (no price change assumed).

    b̃' = b' / (p_h · h')
       = (1-μ)·b / (p_h · (1-δ)·h)
       = (1-μ)/(1-δ) · b̃
    """
    return (1 - mu) / (1 - delta) * b_tilde


# --------------------------------------------------------------------------- #
# Logit smoothing of discrete choices
# --------------------------------------------------------------------------- #

def logit_vmax(values, sigma):
    """
    Smooth maximum of an array of values via the extreme-value (logit) formula.

    V_smooth = σ · log Σ_k exp(V_k / σ)

    Uses the log-sum-exp trick for numerical stability.
    values : (..., K) array  — last axis indexes discrete alternatives
    """
    vmax = values.max(axis=-1, keepdims=True)
    return sigma * np.log(np.exp((values - vmax) / sigma).sum(axis=-1)) + vmax[..., 0]


def logit_prob(values, sigma):
    """
    Logit choice probabilities  P_k = exp(V_k/σ) / Σ_j exp(V_j/σ).
    values : (..., K)
    Returns: (..., K)
    """
    vmax = values.max(axis=-1, keepdims=True)
    exp_v = np.exp((values - vmax) / sigma)
    return exp_v / exp_v.sum(axis=-1, keepdims=True)

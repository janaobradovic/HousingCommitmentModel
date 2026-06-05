"""
Value-Function Iteration solver for the extended housing tenure-choice model.

State space
-----------
  Renter  (t=0):  s_r = (y, h, a)          b = 0 always
  Owner   (t=1):  s_o = (y, h, b̃, a)       b̃ = b/(p_h·h) ∈ [0, λ]

Discrete choices (smoothed with logit taste shocks, scale σ_ξ)
---------------------------------------------------------------
  Renters:  {non-adjust, adjust}
  Owners:   {non-adjust, refinance, adjust}

  Within adjust: tenure t' ∈ {rent, own} is also logit-smoothed.

Key algorithmic insight (following Sciacovelli 2024 Appendix C)
---------------------------------------------------------------
  The adjuster problem depends only on (y, z) where z is assets-on-hand:
    z_r = (1+r)·a                              (renter)
    z_o = (1+r)·a + p_h·(1-δ)·h − (1+r_b)·b  (owner)
  We solve V^a(y, z) once on a z_grid per iteration.

Derivative strategy
--------------------
  Envelope conditions are used for the non-adjustment problems (numerically
  exact).  For the combined value V = logit-smooth{V^n, V^f, V^a}, we update
  the derivatives Va, Vh, Vb via finite differences of the updated V.  This
  is simpler, avoids bookkeeping errors in the multi-level chain rule, and
  converges reliably.
"""

import numpy as np

from params import Params
from grids import build_grids
from utils import u, u_c, u_h, inv_u_c, mortgage_payment, next_b_tilde, logit_vmax, logit_prob
from egm import egm_invert, rootfind_on_grid


# =========================================================================== #
#  Small helpers
# =========================================================================== #

def _uc(c, h, gam, nu):  return u_c(np.maximum(c, 1e-10), np.maximum(h, 1e-6), gam, nu)
def _uh(c, h, gam, nu):  return u_h(np.maximum(c, 1e-10), np.maximum(h, 1e-6), gam, nu)
def _u(c, h, gam, nu):   return u  (np.maximum(c, 1e-10), np.maximum(h, 1e-6), gam, nu)
def _inv(x, h, gam, nu): return inv_u_c(np.maximum(x, 1e-15), np.maximum(h, 1e-6), gam, nu)


# =========================================================================== #
#  Solver
# =========================================================================== #

class HousingTenureSolver:

    def __init__(self, params: Params):
        self.p = params
        self.grids = build_grids(params)
        self._init_value_functions()

    # ----------------------------------------------------------------------- #
    # Initialisation
    # ----------------------------------------------------------------------- #

    def _init_value_functions(self):
        p = self.p
        g = self.grids

        y_r  = g['y_grid'][:, None, None]          # (ny,1,1)
        h_r  = g['h_grid'][None, :, None]          # (1,nh,1)
        a_r  = g['a_grid'][None, None, :]          # (1,1,na)
        c_r  = np.maximum(y_r + (1+p.r)*a_r - p.p_r*h_r, 1e-10)
        V_r  = _u(c_r, h_r, p.gamma, p.nu) / (1 - p.beta)

        y4   = g['y_grid'][:, None, None, None]
        h4   = g['h_grid'][None, :, None, None]
        b4   = g['b_grid'][None, None, :, None]
        a4   = g['a_grid'][None, None, None, :]
        mp   = mortgage_payment(b4 * p.p_h * h4, p.r_b, p.mu)
        c_o  = np.maximum(y4 + (1+p.r)*a4 - mp, 1e-10)
        V_o  = _u(c_o, h4, p.gamma, p.nu) / (1 - p.beta)

        self.V_r = V_r
        self.V_o = V_o
        self._update_derivatives()

    def _update_derivatives(self):
        """Finite-difference derivatives of current V_r, V_o."""
        g = self.grids
        self.Va_r = np.gradient(self.V_r, g['a_grid'], axis=2)
        self.Vh_r = np.gradient(self.V_r, g['h_grid'], axis=1)
        self.Va_o = np.gradient(self.V_o, g['a_grid'], axis=3)
        self.Vh_o = np.gradient(self.V_o, g['h_grid'], axis=1)
        self.Vb_o = np.gradient(self.V_o, g['b_grid'], axis=2)

    # ----------------------------------------------------------------------- #
    # Step 1: post-decision values  W = β·P·V
    # ----------------------------------------------------------------------- #

    def _compute_W(self):
        P, beta = self.grids['P_y'], self.p.beta

        self.W_r  = beta * np.tensordot(P, self.V_r,  axes=([1],[0]))
        self.Wa_r = beta * np.tensordot(P, self.Va_r, axes=([1],[0]))
        self.Wh_r = beta * np.tensordot(P, self.Vh_r, axes=([1],[0]))

        self.W_o  = beta * np.tensordot(P, self.V_o,  axes=([1],[0]))
        self.Wa_o = beta * np.tensordot(P, self.Va_o, axes=([1],[0]))
        self.Wh_o = beta * np.tensordot(P, self.Vh_o, axes=([1],[0]))
        self.Wb_o = beta * np.tensordot(P, self.Vb_o, axes=([1],[0]))

    # ----------------------------------------------------------------------- #
    # Step 2a: Non-adjustment — renter  (EGM)
    # ----------------------------------------------------------------------- #

    def _solve_nonadjust_renter(self):
        """h'=h, b'=0.  Budget: c + a' = y + (1+r)·a − p_r·h."""
        p = self.p
        g = self.grids
        ny, nh, na = p.n_y, p.n_h, p.n_a
        a_grid, gam, nu = g['a_grid'], p.gamma, p.nu

        Vn_r = np.zeros((ny, nh, na))

        for iy in range(ny):
            y_val = g['y_grid'][iy]
            for ih in range(nh):
                h_val = g['h_grid'][ih]
                rent  = p.p_r * h_val

                Wa    = self.Wa_r[iy, ih, :]
                c_eg  = _inv(Wa, h_val, gam, nu)
                a_end = (c_eg + a_grid + rent - y_val) / (1 + p.r)
                V_end = _u(c_eg, h_val, gam, nu) + self.W_r[iy, ih, :]

                a_pol, _ = egm_invert(a_end, a_grid, a_grid, V_end)
                a_pol    = np.maximum(a_pol, 0.0)
                c_pol    = np.maximum(y_val + (1+p.r)*a_grid - rent - a_pol, 1e-10)

                W_at  = np.interp(a_pol, a_grid, self.W_r[iy, ih, :])
                Vn_r[iy, ih, :] = _u(c_pol, h_val, gam, nu) + W_at

        self.Vn_r = Vn_r

    # ----------------------------------------------------------------------- #
    # Step 2b: Non-adjustment — owner  (EGM with h',b̃' interpolation)
    # ----------------------------------------------------------------------- #

    def _solve_nonadjust_owner(self):
        """h'=(1-δ)·h,  b̃'=(1-μ)/(1-δ)·b̃.
        Budget: c + a' = y + (1+r)·a − (r_b+μ)·b̃·p_h·h."""
        p = self.p
        g = self.grids
        ny, nh, nb, na = p.n_y, p.n_h, p.n_b, p.n_a
        a_grid, h_grid, b_grid = g['a_grid'], g['h_grid'], g['b_grid']
        gam, nu = p.gamma, p.nu

        Vn_o = np.zeros((ny, nh, nb, na))

        for iy in range(ny):
            y_val = g['y_grid'][iy]
            for ih in range(nh):
                h_val = h_grid[ih]
                hp    = (1 - p.delta) * h_val

                ih_f  = np.interp(hp, h_grid, np.arange(nh))
                ih_lo = int(np.clip(np.floor(ih_f), 0, nh-2))
                wh    = ih_f - ih_lo

                for ib in range(nb):
                    b_t  = b_grid[ib]
                    b_v  = b_t * p.p_h * h_val
                    mp   = mortgage_payment(b_v, p.r_b, p.mu)
                    bt_p = next_b_tilde(b_t, p.delta, p.mu)

                    ib_f  = np.interp(bt_p, b_grid, np.arange(nb))
                    ib_lo = int(np.clip(np.floor(ib_f), 0, nb-2))
                    wb    = ib_f - ib_lo

                    def _bil(W4):
                        return ((1-wh)*(1-wb)*W4[iy, ih_lo,   ib_lo,   :]
                              + (  wh)*(1-wb)*W4[iy, ih_lo+1, ib_lo,   :]
                              + (1-wh)*(  wb)*W4[iy, ih_lo,   ib_lo+1, :]
                              + (  wh)*(  wb)*W4[iy, ih_lo+1, ib_lo+1, :])

                    Wa = _bil(self.Wa_o)
                    W  = _bil(self.W_o)

                    c_eg  = _inv(Wa, hp, gam, nu)
                    a_end = (c_eg + a_grid + mp - y_val) / (1 + p.r)
                    V_end = _u(c_eg, hp, gam, nu) + W

                    a_pol, _ = egm_invert(a_end, a_grid, a_grid, V_end)
                    a_pol    = np.maximum(a_pol, 0.0)
                    c_pol    = np.maximum(y_val + (1+p.r)*a_grid - mp - a_pol, 1e-10)
                    W_at     = np.interp(a_pol, a_grid, W)

                    Vn_o[iy, ih, ib, :] = _u(c_pol, hp, gam, nu) + W_at

        self.Vn_o = Vn_o

    # ----------------------------------------------------------------------- #
    # Step 3: Refinancing  (on z_grid, mapped back to state space)
    # ----------------------------------------------------------------------- #

    def _solve_refinance_on_z(self):
        """
        Owner keeps same house h'=(1-δ)h, re-optimises b̃' and a'.

        z_ref = (1+r)·a + p_h·(1-δ)·h − (1+r_b)·b̃·p_h·h
        Budget: c + a' + (1+κ_f)·p_h·h_ref·(1−b̃') = y + z_ref

        Structure mirrors the adjuster problem: for each (iy, ih), compute
        the EGM on z_grid for every b̃' candidate in one pass (nb calls
        to egm_invert each returning nz values), then root-find over b̃'.
        This avoids the slow z-inside-b̃ double loop.
        """
        p = self.p
        g = self.grids
        ny, nh, nb, na = p.n_y, p.n_h, p.n_b, p.n_a
        nz  = p.n_z
        a_grid, h_grid, b_grid, z_grid = g['a_grid'], g['h_grid'], g['b_grid'], g['z_o_grid']
        gam, nu  = p.gamma, p.nu
        p_h_eff  = (1 + p.kappa_f) * p.p_h

        Vf_z  = np.full((ny, nh, nz), -np.inf)

        for iy in range(ny):
            y_val = g['y_grid'][iy]
            for ih in range(nh):
                h_val = h_grid[ih]
                h_ref = (1 - p.delta) * h_val

                ih_f  = np.interp(h_ref, h_grid, np.arange(nh))
                ih_lo = int(np.clip(np.floor(ih_f), 0, nh-2))
                wh    = ih_f - ih_lo

                def _W_at_href(W4):
                    return ((1-wh)*W4[iy, ih_lo, :, :] + wh*W4[iy, ih_lo+1, :, :])

                Wa_h = _W_at_href(self.Wa_o)   # (nb, na)
                Wb_h = _W_at_href(self.Wb_o)
                W_h  = _W_at_href(self.W_o)

                # For each b̃' candidate, run EGM on the full z_grid (nb calls)
                foc_b_z = np.full((nb, nz), np.nan)
                V_b_z   = np.full((nb, nz), -np.inf)

                for ib_p in range(nb):
                    bt_p   = b_grid[ib_p]
                    offset = p_h_eff * h_ref * (1 - bt_p)   # scalar house cost share

                    c_eg   = _inv(Wa_h[ib_p, :], h_ref, gam, nu)
                    z_end  = c_eg + a_grid + offset - y_val   # (na,)
                    V_end  = _u(c_eg, h_ref, gam, nu) + W_h[ib_p, :]

                    # EGM onto z_grid (returns (nz,))
                    a_pol, _ = egm_invert(z_end, a_grid, z_grid, V_end)

                    coh   = y_val + z_grid - offset              # (nz,) cash-on-hand
                    c_pol = np.maximum(coh - a_pol, 1e-10)

                    W_at  = np.interp(a_pol, a_grid, W_h[ib_p, :])
                    Wb_at = np.interp(a_pol, a_grid, Wb_h[ib_p, :])

                    V_b_z[ib_p, :]   = _u(c_pol, h_ref, gam, nu) + W_at
                    foc_b_z[ib_p, :] = (p_h_eff * h_ref * _uc(c_pol, h_ref, gam, nu)
                                        + Wb_at)

                # Root-find over b̃' for each z (loop over nz only)
                for iz in range(nz):
                    _, v_star, _ = rootfind_on_grid(foc_b_z[:, iz], b_grid, V_b_z[:, iz])
                    Vf_z[iy, ih, iz] = v_star

        # Map V^f from (y, h, z_ref) → (y, h, b̃, a)
        Vf_o = np.full((ny, nh, nb, na), -np.inf)
        for iy in range(ny):
            for ih in range(nh):
                h_val = h_grid[ih]
                for ib in range(nb):
                    b_v  = b_grid[ib] * p.p_h * h_val
                    z_ref = (1+p.r)*a_grid + p.p_h*(1-p.delta)*h_val - (1+p.r_b)*b_v
                    Vf_o[iy, ih, ib, :] = np.interp(z_ref, z_grid, Vf_z[iy, ih, :])

        self.Vf_z = Vf_z
        self.Vf_o = Vf_o

    # ----------------------------------------------------------------------- #
    # Step 4: Adjuster problem  (on z_grid)
    # ----------------------------------------------------------------------- #

    def _adjuster_renter_on_z(self, iy, p_r_eff):
        """
        Adjuster → t'=0: optimise (h', a') on z_grid.
        Budget: c + a' + p̃_r · h' = y + z

        Returns V_ar(nz,)
        """
        p, g   = self.p, self.grids
        a_grid, h_grid, z_grid = g['a_grid'], g['h_grid'], g['z_o_grid']
        na, nh, nz = p.n_a, p.n_h, p.n_z
        gam, nu   = p.gamma, p.nu
        y_val = g['y_grid'][iy]

        foc_h_z = np.full((nh, nz), np.nan)
        V_h_z   = np.full((nh, nz), -np.inf)

        for ih_p in range(nh):
            hp     = h_grid[ih_p]
            Wa_row = self.Wa_r[iy, ih_p, :]
            c_eg   = _inv(Wa_row, hp, gam, nu)
            z_end  = c_eg + a_grid + p_r_eff * hp - y_val
            V_end  = _u(c_eg, hp, gam, nu) + self.W_r[iy, ih_p, :]

            # Map z_endo → a'(z_grid)
            a_pol, V_pol = egm_invert(z_end, a_grid, z_grid, V_end)

            coh   = y_val + z_grid - p_r_eff * hp
            c_pol = np.maximum(coh - a_pol, 1e-10)
            W_at  = np.interp(a_pol, a_grid, self.W_r[iy, ih_p, :])
            Wh_at = np.interp(a_pol, a_grid, self.Wh_r[iy, ih_p, :])

            V_h_z[ih_p, :]   = _u(c_pol, hp, gam, nu) + W_at
            foc_h_z[ih_p, :] = (_uh(c_pol, hp, gam, nu) + Wh_at
                                 - p_r_eff * _uc(c_pol, hp, gam, nu))

        V_ar = np.full(nz, -np.inf)
        for iz in range(nz):
            _, v, _ = rootfind_on_grid(foc_h_z[:, iz], h_grid, V_h_z[:, iz])
            V_ar[iz] = v

        return V_ar

    def _adjuster_owner_on_z(self, iy):
        """
        Adjuster → t'=1: optimise (h', b̃', a') on z_grid.
        Budget: c + a' + (1+κ_o)·p_h·h'·(1−b̃') = y + z

        Returns V_ao(nz,)
        """
        p, g   = self.p, self.grids
        a_grid, h_grid, b_grid, z_grid = (g['a_grid'], g['h_grid'],
                                           g['b_grid'], g['z_o_grid'])
        na, nh, nb, nz = p.n_a, p.n_h, p.n_b, p.n_z
        gam, nu    = p.gamma, p.nu
        y_val      = g['y_grid'][iy]
        p_h_eff    = (1 + p.kappa_o) * p.p_h

        foc_h_z = np.full((nh, nz), np.nan)
        V_h_z   = np.full((nh, nz), -np.inf)

        for ih_p in range(nh):
            hp = h_grid[ih_p]

            foc_b_z = np.full((nb, nz), np.nan)
            V_b_z   = np.full((nb, nz), -np.inf)
            c_b_z   = np.zeros((nb, nz))
            a_b_z   = np.zeros((nb, nz))

            for ib_p in range(nb):
                bt_p   = b_grid[ib_p]
                Wa_row = self.Wa_o[iy, ih_p, ib_p, :]
                c_eg   = _inv(Wa_row, hp, gam, nu)
                z_end  = c_eg + a_grid + p_h_eff * hp * (1 - bt_p) - y_val
                V_end  = _u(c_eg, hp, gam, nu) + self.W_o[iy, ih_p, ib_p, :]

                a_pol, V_pol = egm_invert(z_end, a_grid, z_grid, V_end)

                coh   = y_val + z_grid - p_h_eff * hp * (1 - bt_p)
                c_pol = np.maximum(coh - a_pol, 1e-10)
                W_at  = np.interp(a_pol, a_grid, self.W_o[iy, ih_p, ib_p, :])
                Wb_at = np.interp(a_pol, a_grid, self.Wb_o[iy, ih_p, ib_p, :])

                V_b_z[ib_p, :] = _u(c_pol, hp, gam, nu) + W_at
                c_b_z[ib_p, :] = c_pol
                a_b_z[ib_p, :] = a_pol
                foc_b_z[ib_p, :] = p_h_eff * hp * _uc(c_pol, hp, gam, nu) + Wb_at

            # Root-find over b̃' for each z
            c_opt_z = np.zeros(nz)
            b_opt_z = np.zeros(nz)
            a_opt_z = np.zeros(nz)
            for iz in range(nz):
                _, v_b, ib_s = rootfind_on_grid(foc_b_z[:, iz], b_grid, V_b_z[:, iz])
                ib_s = int(np.clip(ib_s, 0, nb-1))
                V_h_z[ih_p, iz] = v_b
                c_opt_z[iz] = c_b_z[ib_s, iz]
                b_opt_z[iz] = b_grid[ib_s]
                a_opt_z[iz] = a_b_z[ib_s, iz]

                # FOC for h' (using envelope of middle problem)
                Wh_at = np.interp(a_opt_z[iz], a_grid,
                                  self.Wh_o[iy, ih_p, ib_s, :])
                foc_h_z[ih_p, iz] = (_uh(c_opt_z[iz], hp, gam, nu)
                                      + Wh_at
                                      - p_h_eff * (1 - b_opt_z[iz])
                                        * _uc(c_opt_z[iz], hp, gam, nu))

        V_ao = np.full(nz, -np.inf)
        for iz in range(nz):
            _, v, _ = rootfind_on_grid(foc_h_z[:, iz], h_grid, V_h_z[:, iz])
            V_ao[iz] = v

        return V_ao

    def _solve_adjuster(self):
        """
        Solve the adjuster on z_grid then interpolate to state grids.

        For each iy, compute:
          V^ar_rr(z) : renter→renter,  effective price (1+κ_r)·p_r
          V^ar_or(z) : owner→renter,   effective price p_r  (selling cost in z)
          V^ao(z)    : adjuster→owner, effective price (1+κ_o)·p_h
        """
        p, g   = self.p, self.grids
        ny, nh, nb, na = p.n_y, p.n_h, p.n_b, p.n_a
        nz     = p.n_z
        a_grid, h_grid, b_grid, z_grid = (g['a_grid'], g['h_grid'],
                                           g['b_grid'], g['z_o_grid'])
        p_r_rr = (1 + p.kappa_r) * p.p_r
        p_r_or = p.p_r

        # Adjuster value on z_grid: shape (ny, nz)
        V_rr = np.full((ny, nz), -np.inf)
        V_or = np.full((ny, nz), -np.inf)
        V_ao = np.full((ny, nz), -np.inf)

        for iy in range(ny):
            print(f"    adjuster iy={iy}/{ny-1}", flush=True)
            V_rr[iy] = self._adjuster_renter_on_z(iy, p_r_rr)
            V_or[iy] = self._adjuster_renter_on_z(iy, p_r_or)
            V_ao[iy] = self._adjuster_owner_on_z(iy)

        # --- Renter states (z_r = (1+r)·a, no h dependence) ---
        Va_r_adj = np.full((ny, nh, na), -np.inf)

        for iy in range(ny):
            z_r = (1 + p.r) * a_grid                          # (na,)
            v_rent = np.interp(z_r, z_grid, V_rr[iy])         # (na,)
            v_own  = np.interp(z_r, z_grid, V_ao[iy])         # (na,)
            vals   = np.stack([v_rent, v_own], axis=-1)        # (na,2)
            v_sm   = logit_vmax(vals, p.sigma_xi)              # (na,)
            for ih in range(nh):
                Va_r_adj[iy, ih, :] = v_sm

        # --- Owner states (z_o depends on h, b̃, a) ---
        Va_o_adj = np.full((ny, nh, nb, na), -np.inf)

        for iy in range(ny):
            for ih in range(nh):
                h_val = h_grid[ih]
                for ib in range(nb):
                    b_t  = b_grid[ib]
                    b_v  = b_t * p.p_h * h_val
                    z_o  = (1+p.r)*a_grid + p.p_h*(1-p.delta)*h_val - (1+p.r_b)*b_v
                    z_ar = z_o - p.kappa_o * p.p_h * h_val    # after selling cost

                    v_rent = np.interp(z_ar, z_grid, V_or[iy])
                    v_own  = np.interp(z_o,  z_grid, V_ao[iy])
                    vals   = np.stack([v_rent, v_own], axis=-1)
                    Va_o_adj[iy, ih, ib, :] = logit_vmax(vals, p.sigma_xi)

        self.Va_r_adj = Va_r_adj
        self.Va_o_adj = Va_o_adj

    # ----------------------------------------------------------------------- #
    # Step 5: Logit discrete choice + value update
    # ----------------------------------------------------------------------- #

    def _combine_discrete_choices(self):
        sigma = self.p.sigma_xi

        # Renter: {non-adjust, adjust}
        vals_r   = np.stack([self.Vn_r, self.Va_r_adj], axis=-1)
        self.V_r = logit_vmax(vals_r, sigma)

        # Owner: {non-adjust, refinance, adjust}
        vals_o   = np.stack([self.Vn_o, self.Vf_o, self.Va_o_adj], axis=-1)
        self.V_o = logit_vmax(vals_o, sigma)

        # Update derivatives via finite differences of new V
        self._update_derivatives()

    # ----------------------------------------------------------------------- #
    # Main loop
    # ----------------------------------------------------------------------- #

    def solve(self, verbose=True):
        """
        Run VFI until convergence.

        Returns
        -------
        V_r : (n_y, n_h, n_a)       renter value function
        V_o : (n_y, n_h, n_b, n_a)  owner value function
        """
        p = self.p

        for it in range(p.max_iter):
            V_r_old = self.V_r.copy()
            V_o_old = self.V_o.copy()

            if verbose:
                print(f"Iter {it}", flush=True)

            self._compute_W()
            self._solve_nonadjust_renter()
            self._solve_nonadjust_owner()
            self._solve_refinance_on_z()
            self._solve_adjuster()
            self._combine_discrete_choices()

            err_r = np.max(np.abs(self.V_r - V_r_old))
            err_o = np.max(np.abs(self.V_o - V_o_old))
            err   = max(err_r, err_o)

            if verbose:
                print(f"  max|ΔV| = {err:.3e}  "
                      f"(renter={err_r:.3e}, owner={err_o:.3e})", flush=True)

            if err < p.tol:
                if verbose:
                    print(f"Converged at iteration {it}.")
                break
        else:
            if verbose:
                print(f"WARNING: not converged (err={err:.2e})")

        return self.V_r, self.V_o

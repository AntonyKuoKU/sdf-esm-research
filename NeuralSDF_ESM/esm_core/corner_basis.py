# =============================================================================
# Corner-adapted basis for reentrant (concave) corners of a rigid room.
# At a wedge of interior angle alpha the Neumann solutions of Helmholtz are
#     J_nu(k r) cos(nu * phi),   nu = n*pi/alpha,  n = 0,1,2,...
# (phi measured from one wall, inside the wedge).  For the L-room corner
# alpha = 3pi/2 -> nu = 2n/3: the n=1 term carries the r^(2/3) gradient
# singularity that smooth equivalent sources cannot represent.
# These functions satisfy Helmholtz EXACTLY, so adding them as extra columns
# keeps Method B's "PDE by construction" property.  They are used together with
# the equivalent sources through the generalized solver `solve_esm_aug`.
# =============================================================================
import numpy as np
from scipy.special import jv, jvp

import method_b_esm as b


class CornerBasis:
    def __init__(self, corner, phi0, alpha, k, n_max):
        """corner: (2,) position; phi0: angle of the first wall direction;
        alpha: interior angle; k: wavenumber; n_max: number of terms n=1..n_max"""
        self.c = np.asarray(corner, float); self.phi0 = phi0; self.alpha = alpha
        self.k = k; self.nu = np.arange(1, n_max+1)*np.pi/alpha

    def _polar(self, r):
        d = r - self.c
        rad = np.linalg.norm(d, axis=1)
        # angle inside the wedge, measured CCW from wall 1; the wrap point of
        # the modulo is placed in the middle of the EXTERIOR gap so that points
        # lying exactly on either wall (phi=0 or phi=alpha) cannot flip by 2pi
        gap = (2*np.pi - self.alpha)/2
        phi = ((np.arctan2(d[:, 1], d[:, 0]) - self.phi0 + gap) % (2*np.pi)) - gap
        return d, rad, phi

    def field(self, r):                       # (N, n_max)
        _, rad, phi = self._polar(r)
        kr = self.k*rad[:, None]
        return jv(self.nu[None, :], kr)*np.cos(self.nu[None, :]*phi[:, None])

    def grad(self, r):                        # (N, n_max, 2)
        d, rad, phi = self._polar(r)
        kr = self.k*rad[:, None]; nu = self.nu[None, :]; ph = phi[:, None]
        dr = self.k*jvp(nu, kr)*np.cos(nu*ph)                       # d/dr
        dphi_over_r = -nu*jv(nu, kr)*np.sin(nu*ph)/rad[:, None]     # (1/r) d/dphi
        er = d/rad[:, None]; ephi = np.stack([-er[:, 1], er[:, 0]], 1)
        return dr[..., None]*er[:, None, :] + dphi_over_r[..., None]*ephi[:, None, :]


def solve_esm_aug(cfg, mics, p_obs, Zes, col, ncol, extra=None):
    """Method B solver with optional extra exact-Helmholtz basis columns.
    Unknowns: [gamma (ES) ; c (extra) ; beta]."""
    src = np.array([cfg.src])
    def field_cols(pts):
        cols = [b.G(pts, Zes, cfg.k)]
        if extra is not None: cols.append(extra.field(pts))
        return np.concatenate(cols, axis=1)
    def bc_cols(pts, nrm):
        cols = [b.bc_rows(pts, nrm, Zes, cfg)]
        if extra is not None:
            g = np.einsum('nbd,nd->nb', extra.grad(pts), nrm)
            bi = b.beta_at(cfg, pts)
            if np.any(bi != 0.0): g = g - 1j*cfg.k*(bi[:, None] if np.ndim(bi) else bi)*extra.field(pts)
            cols.append(g)
        return np.concatenate(cols, axis=1)

    blocks_A, blocks_b = [], []
    if cfg.use_obs_rows:
        A = field_cols(mics); bb = p_obs.copy()
        if cfg.known_strength: bb = bb - cfg.beta_true*b.G(mics, src, cfg.k)[:, 0]
        else: A = np.concatenate([A, b.G(mics, src, cfg.k)], axis=1)
        s = 1/np.sqrt(len(mics)); blocks_A.append(s*A); blocks_b.append(s*bb)
    if cfg.use_bc_rows:
        A = bc_cols(col, ncol); bb = np.zeros(len(col), complex)
        if cfg.known_strength: bb = -cfg.beta_true*b.bc_rows(col, ncol, src, cfg)[:, 0]
        else: A = np.concatenate([A, b.bc_rows(col, ncol, src, cfg)], axis=1)
        s = cfg.w_bc/(cfg.k0*np.sqrt(len(col))); blocks_A.append(s*A); blocks_b.append(s*bb)
    n_unk = max(A.shape[1] for A in blocks_A)
    blocks_A = [np.pad(A, ((0, 0), (0, n_unk - A.shape[1]))) for A in blocks_A]
    A = np.vstack(blocks_A); bb = np.concatenate(blocks_b)
    condA = np.linalg.cond(A) if cfg.compute_cond else np.nan
    Aaug = np.vstack([A, np.sqrt(cfg.lam_reg)*np.eye(n_unk)])
    x, *_ = np.linalg.lstsq(Aaug, np.concatenate([bb, np.zeros(n_unk)]), rcond=None)
    if cfg.known_strength: coef, beta_hat = x, cfg.beta_true
    else: coef, beta_hat = x[:-1], x[-1]
    nB = Zes.shape[0]
    gamma, c = coef[:nB], coef[nB:]

    def est_total(pts, with_direct=True):
        out = b.G(pts, Zes, cfg.k) @ gamma
        if extra is not None: out = out + extra.field(pts) @ c
        if with_direct: out = out + beta_hat*b.G(pts, src, cfg.k)[:, 0]
        return out
    def est_grad(pts):
        out = np.einsum('nbd,b->nd', b.gradG(pts, Zes, cfg.k), gamma)
        if extra is not None: out = out + np.einsum('nbd,b->nd', extra.grad(pts), c)
        return out + beta_hat*b.gradG(pts, src, cfg.k)[:, 0, :]
    return est_total, est_grad, beta_hat, {"cond": condA, "n_es": nB, "n_extra": len(c), "n_col": len(col)}


class MultiBasis:
    """Concatenation of several extra bases (e.g. one CornerBasis per corner)."""
    def __init__(self, parts):
        self.parts = list(parts)
    def field(self, r):
        return np.concatenate([p.field(r) for p in self.parts], axis=1)
    def grad(self, r):
        return np.concatenate([p.grad(r) for p in self.parts], axis=1)


def corner_bases_from_sdf(geo, k, n_terms=2, min_alpha_deg=181.0):
    """Wedge bases at every RE-ENTRANT corner detected from the SDF alone."""
    from geometry_sdf import detect_corners
    parts = [CornerBasis(c["pos"], c["phi0"], c["alpha"], k, n_terms)
             for c in detect_corners(geo) if np.rad2deg(c["alpha"]) > min_alpha_deg]
    return MultiBasis(parts) if parts else None

# Shared pieces of the chapter-4 experiments: the coarse model geometries and the ESM reconstruction model.
import dataclasses
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for d in ("esm_core", "verify_proj", "neural_sdf", "inverse", "realroom"): sys.path.insert(0, str(ROOT/d))
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from corner_basis import corner_bases_from_sdf
from autodelta import auto_discretisation
from rooms_real import REAL, BETA_SET


def model_room(rk, objs, name):
    mk = REAL[rk]; bmean = complex(np.mean(BETA_SET[:6 if rk == "lroom" else 4]))
    if name == "exact":    return mk(objs=objs)
    if name == "flat":     return mk(amp=0.0, objs=objs)
    if name == "noobj":    return mk(objs=False)
    if name == "rigid":    return mk(objs=objs, betas=False)
    if name == "betamean": return mk(objs=objs, beta_override=bmean)
    if name.startswith("shift"): return mk(amp=0.0, objs=objs, shift=float(name[5:])*1e-2)
    if name == "tape":     return mk(amp=0.0, objs=False, betas=False)
    if name == "tape3":    return mk(amp=0.0, objs=False, betas=False, shift=0.03)
    if name.endswith("_int"): return model_room(rk, objs, name[:-4])        # same geometry + interior source layer (Model(interior=True))
    raise KeyError(name)


class Model:
    """ESM blocks for one model geometry at one frequency; reused across mic sets."""
    def __init__(self, R, cfg, pin, nogeo=False, interior=False, int_margin=0.30):
        """interior=True adds a second layer of equivalent sources INSIDE the model room (grid spacing lambda/4 clipped to
        [0.2, 0.5] m, >= int_margin from the walls/objects) to absorb the scattering of objects that are not in the model.
        Their columns also enter the BC rows (their field must satisfy the wall condition too) and get their own Tikhonov
        weight, chosen by leave-one-out together with the BC weight (solve_loo)."""
        self.cfg = cfg; self.src = np.array([cfg.src]); k = cfg.k; self.Zint = None
        if nogeo:
            x0, y0, x1, y1 = R["bbox"]; c = np.array([(x0 + x1)/2, (y0 + y1)/2]); rad = 0.5*np.hypot(x1 - x0, y1 - y0) + 0.5
            nB = max(16, int(np.ceil(2*np.pi*rad/(cfg.wavelength/4)))); th = np.linspace(0, 2*np.pi, nB, endpoint=False)
            self.Z = c + rad*np.stack([np.cos(th), np.sin(th)], 1); self.extra = None; self.Abc = None; self.Nc = 0
        else:
            sdf = R["sdf"](); geo = SDFGeometryProj(sdf, R["bbox"]); loops = geo.oriented_loops(0.0)
            g = auto_discretisation(geo, cfg.wavelength, loops=loops, spacing_mult=0.5); self.Z, col, n = g["Z"], g["col"], g["n"]
            self.extra = corner_bases_from_sdf(geo, k, 2) if R["true_corners"] else None
            cfg_m = dataclasses.replace(cfg, beta_imp=R["beta_imp"])
            Abc = b.bc_rows(col, n, self.Z, cfg_m)
            if self.extra is not None:
                ge = np.einsum('nbd,nd->nb', self.extra.grad(col), n); bi = b.beta_at(cfg_m, col)
                if np.any(bi != 0): ge = ge - 1j*k*(bi[:, None] if np.ndim(bi) else bi)*self.extra.field(col)
                Abc = np.concatenate([Abc, ge], 1)
            if interior:
                sp = float(np.clip(cfg.wavelength/4, 0.2, 0.5)); x0, y0, x1, y1 = R["bbox"]
                xs = np.arange(x0 + sp/2 + 0.0137, x1, sp); ys = np.arange(y0 + sp/2 + 0.0071, y1, sp); X, Y = np.meshgrid(xs, ys); P = np.stack([X.ravel(), Y.ravel()], 1)   # grid offsets avoid coinciding with the evaluation grid
                P = P[sdf(P) < -int_margin]; P = P[np.linalg.norm(P - self.src[0], axis=1) > int_margin]; self.Zint = P
                Abc = np.concatenate([Abc, b.bc_rows(col, n, P, cfg_m)], 1)
            Abc = np.concatenate([Abc, b.bc_rows(col, n, self.src, cfg_m)], 1)     # last column: unknown source amplitude beta
            s = cfg.w_bc/(cfg.k0*np.sqrt(len(col))); self.Abc = s*Abc; self.Nc = len(col)
        self.B = len(self.Z); self.Fpin = self.field_cols(pin)
    def field_cols(self, pts):
        cols = [b.G(pts, self.Z, self.cfg.k)]
        if self.extra is not None: cols.append(self.extra.field(pts))
        if self.Zint is not None: cols.append(b.G(pts, self.Zint, self.cfg.k))
        cols.append(b.G(pts, self.src, self.cfg.k)); return np.concatenate(cols, 1)
    def solve(self, mics, p_obs):
        Aobs = self.field_cols(mics)/np.sqrt(len(mics)); bobs = p_obs/np.sqrt(len(mics)); n = Aobs.shape[1]
        if self.Abc is not None:
            A = np.vstack([Aobs, self.Abc]); rhs = np.concatenate([bobs, np.zeros(self.Nc)]); lam = self.cfg.lam_reg
            x, *_ = np.linalg.lstsq(np.vstack([A, np.sqrt(lam)*np.eye(n)]), np.concatenate([rhs, np.zeros(n)]), rcond=None); return x
        # no geometry: Tikhonov with leave-one-out choice of the regularisation
        AH = Aobs.conj().T; G = AH @ Aobs; g = AH @ bobs; scale = np.real(np.trace(G))/n; best = (np.inf, None)
        for rel in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            lam = rel*scale; H = Aobs @ np.linalg.solve(G + lam*np.eye(n), AH); r = bobs - H @ bobs; h = np.real(np.diag(H))
            loo = np.mean(np.abs(r/(1 - h + 1e-12))**2)
            if loo < best[0]: best = (loo, lam)
        return np.linalg.solve(G + best[1]*np.eye(n), g)
    W_CAND = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
    def solve_loo(self, mics, p_obs):
        """Same as solve, but the BC-block weight (x W_CAND) is chosen by leave-one-microphone-out prediction error
        (hat-matrix shortcut; the BC and Tikhonov rows are fixed 'prior' rows). Returns (x, w)."""
        if self.Abc is None: return self.solve(mics, p_obs), None
        Aobs = self.field_cols(mics)/np.sqrt(len(mics)); bobs = p_obs/np.sqrt(len(mics)); n = Aobs.shape[1]
        if not hasattr(self, "_GB"): self._GB = self.Abc.conj().T @ self.Abc
        AH = Aobs.conj().T; Go = AH @ Aobs; g = AH @ bobs; best = (np.inf, None, None)
        if self.Zint is None: regs = [self.cfg.lam_reg*np.eye(n)]; lam_int = [None]
        else:                                              # separate Tikhonov weight for the interior layer (relative to the obs energy)
            nint = len(self.Zint); mask = np.zeros(n); mask[n - 1 - nint:n - 1] = 1.0; scale = np.real(np.trace(Go))/n
            lam_int = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]; regs = [np.diag(self.cfg.lam_reg + li*scale*mask) for li in lam_int]
        for w in self.W_CAND:
            for li, Rg in zip(lam_int, regs):
                Ginv_AH = np.linalg.solve(Go + w*w*self._GB + Rg, AH); H = Aobs @ Ginv_AH
                r = bobs - H @ bobs; h = np.real(np.diag(H)); loo = np.mean(np.abs(r/(1 - h + 1e-12))**2)
                if loo < best[0]: best = (loo, (w, li), Ginv_AH @ bobs)
        return best[2], best[1]
    def field_at_pin(self, x): return self.Fpin @ x



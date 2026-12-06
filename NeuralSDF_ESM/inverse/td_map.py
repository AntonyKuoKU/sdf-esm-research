# Topological-derivative ("where should a small rigid object be inserted to reduce the mic residual") indicator map,
# summed over frequencies (wideband voting).  Standard tool for NUCLEATION in level-set inverse scattering
# (Dorn & Lesselier 2006): the projection-based geometry layer can move walls but cannot create a new object,
# so a nucleation indicator is needed before any shape / psi refinement.
#   u : current forward solution (estimation mode, mics + BC rows);   r_m = u(x_m) - d_m
#   p : adjoint field = sum_m conj(r_m) G_room(x, x_m)   (G_room = rigid-room Green's function, via BVP solves)
#   small sound-hard disc of radius a at z (2-D):  dJ ~ 2 pi a^2 Re[ 2 grad u(z).grad p(z) - k^2 u(z) p(z) ]
#   indicator I(z) = -dJ / (pi a^2), normalised per frequency, summed over frequencies.  Sign checked numerically.
import sys, dataclasses, copy, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from scene import *
from objroom import solve
from corner_basis import solve_esm_aug


def fields_for_td(sc, cfg, mics, p_obs, fwd):
    """returns (u, grad_u, p, grad_p) callables on points, and the residual at the mics"""
    g = fwd.get(sc, cfg)
    est, est_grad, _, _ = solve_esm_aug(cfg, mics, p_obs, g["Z"], g["col"], g["n"], None)
    r = est(mics) - p_obs
    adj = []
    for m in range(len(mics)):
        c_m = dataclasses.replace(cfg, src=(float(mics[m, 0]), float(mics[m, 1])), use_obs_rows=False, known_strength=True, beta_true=1.0 + 0j)
        e_m, eg_m, _, _ = solve_esm_aug(c_m, mics, p_obs, g["Z"], g["col"], g["n"], None); adj.append((np.conj(r[m]), e_m, eg_m))
    p = lambda x: sum(w*e(x) for w, e, _ in adj); grad_p = lambda x: sum(w*eg(x) for w, _, eg in adj)
    return est, est_grad, p, grad_p, r


def td_indicator(sc, cfgs, obs, fwd, pts, idx=None, normalise=True, excl=0.3, obj_margin=0.15):
    """I(z) per frequency (list) and the sum; pts (N,2) interior points.  Points within `excl` of a microphone or
    of the source are zeroed (the adjoint / forward fields are singular there) before normalisation.  Points inside
    or within `obj_margin` of an object already in `sc` are zeroed too (the fields there are not physical)."""
    idx = range(len(cfgs)) if idx is None else idx; maps = []
    sing = np.vstack([obs.mics, [cfgs[0].src]]); ok = np.min(np.linalg.norm(pts[:, None, :] - sing[None], axis=2), axis=1) > excl
    for k, p in sc.get("objs", []): ok &= obj_sdf(k, p)(pts) > obj_margin
    for i in idx:
        cfg = cfgs[i]; u, gu, p, gp, r = fields_for_td(sc, cfg, obs.mics, obs.p_obs[i], fwd)
        U, GU, P, GP = u(pts), gu(pts), p(pts), gp(pts)
        dJ = 2*np.pi*np.real(2*np.sum(GU*GP, axis=1) - cfg.k**2*U*P)          # per unit a^2
        I = -dJ/np.sum(np.abs(obs.p_obs[i])**2)                                  # positive = inserting a small rigid disc reduces J
        I = np.where(ok, I, 0.0)
        if normalise: I = I/np.max(np.abs(I))
        maps.append(I)
    return maps, np.sum(maps, axis=0)


def interior_grid(sc, h=0.05, margin=0.3):
    xl, yb, xr, yt = sc["room"]; xs = np.arange(xl + margin, xr - margin + 1e-9, h); ys = np.arange(yb + margin, yt - margin + 1e-9, h)
    X, Y = np.meshgrid(xs, ys); return np.stack([X.ravel(), Y.ravel()], 1), X.shape, xs, ys


def peaks(Imap, pts, shape, n_max=6, min_sep=0.6, rel_thr=0.35):
    """local maxima of the summed indicator above rel_thr * max, separated by >= min_sep"""
    order = np.argsort(-Imap); out = []
    for j in order:
        if Imap[j] < rel_thr*Imap[order[0]]: break
        if all(np.hypot(*(pts[j] - pts[k])) > min_sep for k in out): out.append(j)
        if len(out) >= n_max: break
    return [(pts[j], Imap[j]) for j in out]

# =============================================================================
# Inverse problem, slice 1: KNOWN room + UNKNOWN object, estimated jointly with the field.
#   geometry : phi(x) = max(phi_room(x), -phi_obj(x; params))   (CSG difference, exact SDF for a disc)
#   inner    : closed-form ESM solve (corner_basis.solve_esm_aug), unchanged
#   outer    : any optimiser over `params` using one of two data objectives
#              fit : normalised residual of the fitted field at the microphones
#              loo : leave-one-out prediction error at the microphones (robust to over-fitting)
#   metrics  : completion NMSE of the total field on the interior grid (vs FEM), per frequency
# =============================================================================
import sys, dataclasses
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"esm_core")); sys.path.insert(0, str(ROOT/"verify_proj"))
import method_b_esm as b
from geometry_sdf import sdf_shoebox
from geometry_sdf_proj import SDFGeometryProj
from corner_basis import solve_esm_aug, corner_bases_from_sdf


def disc_sdf(c, r):
    c = np.asarray(c, float)
    return lambda p: np.linalg.norm(np.atleast_2d(p) - c, axis=1) - r


def lobe_outline(c, r0, a3, phi, n=240):
    th = np.linspace(0, 2*np.pi, n, endpoint=False); r = r0 + a3*np.cos(3*(th - phi))
    return np.stack([c[0] + r*np.cos(th), c[1] + r*np.sin(th)], 1)


def lobe_sdf(c, r0, a3, phi):
    """exact signed distance to the 3-lobe outline (negative inside), via the dense-polygon SDF"""
    sys.path.insert(0, str(ROOT/"neural_sdf"))
    from rooms_hybrid import PolygonSDF
    return PolygonSDF(lobe_outline(np.asarray(c, float), r0, a3, phi), ds=0.005)


class ObjectRoom:
    """Known shoebox [0,Lx]x[0,Ly] with one parametric object. params=None -> empty room."""
    def __init__(self, Lx=4.0, Ly=6.0, obj="disc", src=(1.3, 2.1)):
        self.Lx, self.Ly, self.obj, self.src = Lx, Ly, obj, src
        self.bbox = (0.0, 0.0, Lx, Ly); self.room = sdf_shoebox(Lx, Ly)

    def obj_sdf(self, params):
        if self.obj == "disc":
            return disc_sdf(params[:2], params[2])
        if self.obj == "lobe3":                       # r(th) = r0 + a3 cos(3 (th - phi)); params = (cx, cy, r0, a3, phi)
            return lobe_sdf(params[:2], params[2], params[3], params[4])
        raise ValueError(self.obj)

    def sdf(self, params):
        if params is None:
            return self.room
        o = self.obj_sdf(np.asarray(params, float)); room = self.room
        return lambda p: np.maximum(room(p), -o(p))

    def geometry(self, params, cfg):
        """Collocation / ES / wedge data for one frequency (cfg sets k and the wavelength)."""
        geo = SDFGeometryProj(self.sdf(params), self.bbox); lam = cfg.wavelength
        Z, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam)
        col, n = geo.level_set(0.0, cfg.col_spacing_frac*lam)
        return dict(Z=Z, col=col, n=n, extra=corner_bases_from_sdf(geo, cfg.k, 2), geo=geo)


class Observations:
    """Microphone data for a list of frequencies (same mic positions for all), plus the FEM truth
    on the interior evaluation grid for completion NMSE."""
    def __init__(self, room_true, true_params, fems, cfgs, M, seed, snr_db=30.0, grid_h=0.04):
        self.cfgs = cfgs; self.fems = fems
        geo_true = SDFGeometryProj(room_true.sdf(true_params), room_true.bbox)
        rng = np.random.default_rng(seed); src = np.array([room_true.src])
        c0 = cfgs[0]
        self.mics = geo_true.sample_interior(M, rng, margin=c0.mic_margin, avoid=src[0], avoid_r=c0.mic_margin)
        pts, _, inside = geo_true.eval_grid(grid_h); self.pin = pts[inside]
        self.mask = np.linalg.norm(self.pin - src[0], axis=1) > c0.mask_radius
        self.p_obs, self.p_gt = [], []
        for cfg, fem in zip(cfgs, fems):
            p_mic = cfg.beta_true*b.G(self.mics, src, cfg.k)[:, 0] + fem.reflected(self.mics)
            ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-snr_db/20)
            self.p_obs.append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)))
            self.p_gt.append(cfg.beta_true*b.G(self.pin, src, cfg.k)[:, 0] + fem.reflected(self.pin))


class ForwardCache:
    """Geometry per (params, frequency) is independent of the microphones: cache it."""
    def __init__(self, room):
        self.room, self.cache = room, {}
    def get(self, params, cfg):
        key = (None if params is None else tuple(np.round(np.asarray(params, float), 6)), round(cfg.f, 3))
        if key not in self.cache: self.cache[key] = self.room.geometry(params, cfg)
        return self.cache[key]


def solve(g, cfg, mics, p_obs):
    est, grad, beta_hat, diag = solve_esm_aug(cfg, mics, p_obs, g["Z"], g["col"], g["n"], g["extra"])
    return est, beta_hat


def objectives(params, obs, fwd, loo=True):
    """Data objectives summed over frequencies (each normalised by the observation energy).
    Returns dict(fit=..., loo=..., per_freq=[...]) in linear units; use 10*log10 for dB."""
    fit_t, loo_t, per = 0.0, 0.0, []
    for cfg, p in zip(obs.cfgs, obs.p_obs):
        g = fwd.get(params, cfg); M = len(obs.mics); e0 = np.sum(np.abs(p)**2)
        est, _ = solve(g, cfg, obs.mics, p); fit = np.sum(np.abs(est(obs.mics) - p)**2)/e0
        lo = np.nan
        if loo:
            err = 0.0
            for i in range(M):
                m = np.arange(M) != i
                est_i, _ = solve(g, cfg, obs.mics[m], p[m]); err += abs(est_i(obs.mics[i:i+1])[0] - p[i])**2
            lo = err/e0
        fit_t += fit; loo_t += lo; per.append(dict(f=cfg.f, fit=float(fit), loo=float(lo)))
    n = len(obs.cfgs)
    return dict(fit=float(fit_t/n), loo=float(loo_t/n), per_freq=per)


def completion(params, obs, fwd):
    """Completion NMSE (dB) of the total field on the interior grid, per frequency and mean."""
    out = []
    for cfg, p, gt in zip(obs.cfgs, obs.p_obs, obs.p_gt):
        g = fwd.get(params, cfg); est, beta_hat = solve(g, cfg, obs.mics, p)
        out.append(float(b.nmse_db(est(obs.pin)[obs.mask], gt[obs.mask])))
    return dict(per_freq=out, mean_dB=float(np.mean(out)))


def make_cfgs(freqs, src=(1.3, 2.1), M=10):
    return [dataclasses.replace(b.Config(), src=src, f=f, M=M, es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=False) for f in freqs]


def db(x): return 10*np.log10(max(x, 1e-30))

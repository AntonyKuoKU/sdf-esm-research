# Shared evaluation of a geometry layer against FEM: geometry errors + BVP + estimation mode.
import time, dataclasses
import numpy as np
import method_b_esm as b
from geometry_sdf import detect_corners
from corner_basis import solve_esm_aug, corner_bases_from_sdf


class Context:
    """Everything evaluate() needs for one room: true SDF/geometry, cfg, FEM fields on the grid."""
    def __init__(self, sdf_true, geo_true, cfg, fem, true_corners=(), zones=None, eval_margin=0.0):
        self.sdf_true, self.geo_true, self.cfg, self.fem = sdf_true, geo_true, cfg, fem
        self.true_corners = list(true_corners); self.zones = zones or {}
        self.src = np.array([cfg.src])
        pts, _, inside = geo_true.eval_grid(0.04); self.pin = pts[inside]
        if eval_margin > 0: self.pin = self.pin[sdf_true(self.pin) < -eval_margin]   # drop grid points on the wall itself (they can fall outside the FEM mesh)
        self.p_refl_gt = fem.reflected(self.pin)
        self.p_gt = cfg.beta_true*b.G(self.pin, self.src, cfg.k)[:, 0] + self.p_refl_gt
        self.mask = np.linalg.norm(self.pin - self.src[0], axis=1) > cfg.mask_radius


def geometry(geo, cfg):
    lam = cfg.wavelength
    Z, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam)
    col, n = geo.level_set(0.0, cfg.col_spacing_frac*lam)
    return Z, col, n, corner_bases_from_sdf(geo, cfg.k, 2)


def evaluate(geo, tag, ctx, seeds=5, extra_override=None, verbose=True):
    cfg = ctx.cfg
    t0 = time.time(); Z, col, n, extra = geometry(geo, cfg); t_geo = time.time() - t0
    if extra_override is not None: extra = extra_override
    dz = np.abs(ctx.sdf_true(col)); dZ = np.abs(ctx.sdf_true(Z) - cfg.delta_frac*cfg.wavelength)
    n_true = ctx.geo_true.normals(col); ang = np.degrees(np.arccos(np.clip(np.sum(n*n_true, 1), -1, 1)))
    cs = [c for c in detect_corners(geo) if c["reentrant"]]
    corners = [dict(pos=[float(c["pos"][0]), float(c["pos"][1])], alpha_deg=float(np.degrees(c["alpha"])),
                    pos_err_mm=(1e3*float(min(np.linalg.norm(c["pos"] - np.array(p)) for p, _ in ctx.true_corners)) if ctx.true_corners else None)) for c in cs]
    zones = {}
    for zname, zfun in ctx.zones.items():
        m = zfun(col); zones[zname] = dict(n=int(m.sum()), zero_rms_mm=1e3*float(np.sqrt(np.mean(dz[m]**2))) if m.any() else None,
                                           zero_max_mm=1e3*float(dz[m].max()) if m.any() else None, normal_rms_deg=float(np.sqrt(np.mean(ang[m]**2))) if m.any() else None)
    cfg_bvp = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
    est, grad, _, diag = solve_esm_aug(cfg_bvp, np.zeros((0, 2)), np.zeros(0), Z, col, n, extra)
    bvp = float(b.nmse_db(est(ctx.pin, with_direct=False), ctx.p_refl_gt))
    tots = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        mics = ctx.geo_true.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=ctx.src[0], avoid_r=cfg.mic_margin)
        p_mic = cfg.beta_true*b.G(mics, ctx.src, cfg.k)[:, 0] + ctx.fem.reflected(mics)
        ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
        p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
        e, g, beta_hat, _ = solve_esm_aug(cfg, mics, p_obs, Z, col, n, extra)
        tots.append(float(b.nmse_db(e(ctx.pin)[ctx.mask], ctx.p_gt[ctx.mask])))
    r = dict(tag=tag, B=len(Z), Nc=len(col), n_wedge=diag["n_extra"], zero_rms_mm=1e3*float(np.sqrt(np.mean(dz**2))), zero_max_mm=1e3*float(dz.max()),
             offset_rms_mm=1e3*float(np.sqrt(np.mean(dZ**2))), normal_rms_deg=float(np.sqrt(np.mean(ang**2))), normal_max_deg=float(ang.max()),
             corners=corners, zones=zones, bvp_refl_dB=bvp, est_total_dB=tots, est_median_dB=float(np.median(tots)), t_geo_s=t_geo)
    if verbose:
        zs = "  ".join(f"{k}: {v['zero_rms_mm']:.2f}/{v['zero_max_mm']:.2f}mm" for k, v in zones.items() if v["zero_rms_mm"] is not None)
        print(f"  {tag:18s} zero-set {r['zero_rms_mm']:.3f}/{r['zero_max_mm']:.2f} mm  normal {r['normal_rms_deg']:.2f}/{r['normal_max_deg']:.1f} deg  "
              f"wedge={r['n_wedge']} corners={[(round(c['pos'][0],3), round(c['pos'][1],3), round(c['alpha_deg'],1)) for c in corners]}  "
              f"offset {r['offset_rms_mm']:.2f}mm  BVP {bvp:7.2f} dB  est {r['est_median_dB']:7.2f} dB  [{zs}]", flush=True)
    return r

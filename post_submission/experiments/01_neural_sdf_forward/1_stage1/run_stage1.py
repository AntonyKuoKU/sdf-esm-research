# Stage 1, first result: neural SDF -> SDFGeometryProj -> solve_esm_aug (solver untouched).
# For each room x mode, train phi_theta and at several checkpoints measure
#   geometry : zero-set deviation of the collocation points |phi_true(col)| (rms/max, mm),
#              offset-surface deviation |phi_true(Z) - delta|, normal angle error, re-entrant corner error
#   field    : BVP reflected-field NMSE vs FEM (paper default), estimation-mode total NMSE (M=10, 5 seeds)
# Baseline  : same pipeline with the analytic SDF.
# Run from esm_core:  python experiments/01_neural_sdf_forward/1_stage1/run_stage1.py [--rooms lroom pillar] [--modes sdf igr]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(ROOT/"lib")); sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b, method_b_anyroom as A
from geometry_sdf import detect_corners
from geometry_sdf_proj import SDFGeometryProj
from corner_basis import solve_esm_aug, corner_bases_from_sdf
from fem_cache import get_fem
from neural_sdf import train_neural_sdf

ap = argparse.ArgumentParser(); ap.add_argument("--rooms", nargs="+", default=["lroom", "pillar"]); ap.add_argument("--modes", nargs="+", default=["sdf", "igr"])
ap.add_argument("--iters", type=int, default=8000); ap.add_argument("--widths", type=int, nargs="+", default=[256]); ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--seeds", type=int, default=5)
args = ap.parse_args()
CKPT = sorted({c for c in (100, 300, 1000, 3000, 10000, 30000) if c <= args.iters} | {args.iters})
TRUE_CORNERS = {"lroom": [((2.0, 3.0), 270.0)], "pillar": []}


def geometry(geo, cfg):
    lam = cfg.wavelength
    Z, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam)
    col, n = geo.level_set(0.0, cfg.col_spacing_frac*lam)
    colH, nH = geo.level_set(0.0, cfg.col_spacing_frac*lam, stagger=0.5)
    return Z, col, n, colH, nH, corner_bases_from_sdf(geo, cfg.k, 2)


def evaluate(geo, tag, room, sdf_true, geo_true, cfg, fem, pin, p_refl_gt, p_gt, mask, src, oracle_corners=False):
    t0 = time.time(); Z, col, n, colH, nH, extra = geometry(geo, cfg); t_geo = time.time() - t0
    if oracle_corners:                       # walls from geo, wedge bases from the true SDF
        extra = corner_bases_from_sdf(geo_true, cfg.k, 2); tag = tag + "+oc"
    dz = np.abs(sdf_true(col)); dZ = np.abs(sdf_true(Z) - cfg.delta_frac*cfg.wavelength)
    n_true = geo_true.normals(col); ang = np.degrees(np.arccos(np.clip(np.sum(n*n_true, 1), -1, 1)))
    cs = [c for c in detect_corners(geo) if c["reentrant"]]
    corner_err = [dict(pos=[float(c["pos"][0]), float(c["pos"][1])], alpha_deg=float(np.degrees(c["alpha"])),
                       pos_err_mm=1e3*float(min(np.linalg.norm(c["pos"] - np.array(p)) for p, _ in TRUE_CORNERS[room])) if TRUE_CORNERS[room] else None) for c in cs]
    est, grad, _, diag = solve_esm_aug(dataclasses.replace(cfg, use_obs_rows=False, known_strength=True), np.zeros((0, 2)), np.zeros(0), Z, col, n, extra)
    bvp = float(b.nmse_db(est(pin, with_direct=False), p_refl_gt))
    tots = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        mics = geo_true.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=src[0], avoid_r=cfg.mic_margin)
        p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics)
        ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
        p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
        e, g, beta_hat, _ = solve_esm_aug(cfg, mics, p_obs, Z, col, n, extra)
        tots.append(float(b.nmse_db(e(pin)[mask], p_gt[mask])))
    # raw SDF error over the padded domain (reporting only)
    x0, y0, x1, y1 = geo_true.bbox; rng = np.random.default_rng(123)
    P = np.array([x0-0.3, y0-0.3]) + rng.random((20000, 2))*np.array([x1-x0+0.6, y1-y0+0.6])
    sdf_err = 1e3*float(np.sqrt(np.mean((geo.sdf(P) - sdf_true(P))**2))); eik = float(np.sqrt(np.mean((np.linalg.norm(geo.grad(P), axis=1) - 1)**2)))
    r = dict(tag=tag, B=len(Z), Nc=len(col), n_wedge=diag["n_extra"], zero_rms_mm=1e3*float(np.sqrt(np.mean(dz**2))), zero_max_mm=1e3*float(dz.max()),
             offset_rms_mm=1e3*float(np.sqrt(np.mean(dZ**2))), offset_max_mm=1e3*float(dZ.max()), normal_rms_deg=float(np.sqrt(np.mean(ang**2))), normal_max_deg=float(ang.max()),
             corners=corner_err, sdf_rms_mm=sdf_err, eikonal_rms=eik, bvp_refl_dB=bvp, est_total_dB=tots, est_median_dB=float(np.median(tots)), t_geo_s=t_geo)
    print(f"  [{room}] {tag:14s} zero-set rms/max {r['zero_rms_mm']:.3f}/{r['zero_max_mm']:.3f} mm  offset rms {r['offset_rms_mm']:.3f} mm  normal rms/max {r['normal_rms_deg']:.2f}/{r['normal_max_deg']:.2f} deg  "
          f"wedge={r['n_wedge']} corners={[(round(c['pos'][0],3), round(c['pos'][1],3), round(c['alpha_deg'],1)) for c in corner_err]}  BVP {bvp:7.2f} dB  est median {r['est_median_dB']:7.2f} dB  (sdf rms {sdf_err:.2f} mm, eik {eik:.3f})", flush=True)
    return r


results = {}
for room in args.rooms:
    R = A.ROOMS[room]; sdf_true, bbox = R["sdf"](), R["bbox"]; src = np.array([R["src"]])
    geo_true = SDFGeometryProj(sdf_true, bbox)
    cfg = dataclasses.replace(b.Config(), src=R["src"], M=10, es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=False)
    fem = get_fem(room, cfg.k); pts, _, inside = geo_true.eval_grid(0.04); pin = pts[inside]
    p_refl_gt = fem.reflected(pin); p_gt = cfg.beta_true*b.G(pin, src, cfg.k)[:, 0] + p_refl_gt
    mask = np.linalg.norm(pin - src[0], axis=1) > cfg.mask_radius
    common = (room, sdf_true, geo_true, cfg, fem, pin, p_refl_gt, p_gt, mask, src)
    results[room] = {"analytic": evaluate(geo_true, "analytic", *common)}
    for mode in args.modes:
        for width in args.widths:
            key = f"{mode}_w{width}"
            print(f"[{room}] training neural SDF, mode={mode}, width={width}, iters={args.iters}, lr={args.lr}", flush=True)
            rows = []
            def cb(nsdf, it, key=key, rows=rows):
                geo = SDFGeometryProj(nsdf.sdf, bbox, grad_fn=nsdf.grad)
                try:
                    rows.append(dict(evaluate(geo, f"{key}@{it}", *common), iters=it))
                    if TRUE_CORNERS[room]:
                        rows.append(dict(evaluate(geo, f"{key}@{it}", *common, oracle_corners=True), iters=it, oracle_corners=True))
                except Exception as e:
                    print(f"  [{room}] {key}@{it}: evaluation failed: {e!r}", flush=True); rows.append(dict(tag=f"{key}@{it}", iters=it, error=repr(e)))
            t0 = time.time()
            nsdf, hist = train_neural_sdf(sdf_true, geo_true, bbox, mode=mode, width=width, iters=args.iters, lr=args.lr, checkpoints=CKPT, callback=cb)
            import torch; torch.save(nsdf.net.state_dict(), HERE/f"net_{room}_{key}.pt")
            results[room][key] = dict(rows=rows, train_s=time.time()-t0, center=nsdf.center.tolist(), scale=nsdf.scale, width=width, iters=args.iters, lr=args.lr, loss_hist=hist[::50])
            (HERE/"stage1_results.json").write_text(json.dumps(results, indent=1) + "\n")
    (HERE/"stage1_results.json").write_text(json.dumps(results, indent=1) + "\n")
print("ALL DONE")

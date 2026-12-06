# Estimation mode (paper default, M=10, SNR 30 dB, 5 seeds): contour layer vs corner-aware projection layer.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, dataclasses
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b, method_b_anyroom as A
from geometry_sdf import SDFGeometry
from geometry_sdf_proj import SDFGeometryProj
from corner_basis import solve_esm_aug, corner_bases_from_sdf
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fem_cache import get_fem
OUT = Path(__file__).resolve().parent; result = {}
for room in ("lroom", "pillar"):
    R = A.ROOMS[room]; sdf, bbox = R["sdf"](), R["bbox"]; src = np.array([R["src"]])
    cfg = dataclasses.replace(b.Config(), src=R["src"], M=10, es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=False)
    fem = get_fem(room, cfg.k); ref = SDFGeometryProj(sdf, bbox)
    pts, _, inside = ref.eval_grid(0.04); pin = pts[inside]
    p_refl_gt = fem.reflected(pin); p_gt = cfg.beta_true*b.G(pin, src, cfg.k)[:, 0] + p_refl_gt
    mask = np.linalg.norm(pin - src[0], axis=1) > cfg.mask_radius
    result[room] = {}
    for name, geo in (("contour g=0.005", SDFGeometry(sdf, bbox, grid_h=0.005)), ("proj-corner g=0.02", SDFGeometryProj(sdf, bbox, grid_h=0.02))):
        lam = cfg.wavelength
        Z, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam); col, n = geo.level_set(0.0, cfg.col_spacing_frac*lam)
        extra = corner_bases_from_sdf(geo, cfg.k, 2); vals = []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            mics = ref.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=src[0], avoid_r=cfg.mic_margin)
            p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics)
            ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
            p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
            t0 = time.time(); est, grad, beta_hat, diag = solve_esm_aug(cfg, mics, p_obs, Z, col, n, extra); t_B = time.time() - t0
            vals.append(dict(seed=seed, nmse_total_dB=float(b.nmse_db(est(pin)[mask], p_gt[mask])),
                             nmse_refl_dB=float(b.nmse_db(est(pin, with_direct=False), p_refl_gt)), beta_err=float(abs(beta_hat - cfg.beta_true)), t_B_ms=1e3*t_B))
        tot = np.array([v["nmse_total_dB"] for v in vals])
        print(f"[{room}] {name:20s} M=10, 20 seeds: total NMSE median {np.median(tot):.2f} [{tot.min():.1f}, {tot.max():.1f}] dB, "
              f"refl median {np.median([v['nmse_refl_dB'] for v in vals]):.2f} dB, beta_err max {max(v['beta_err'] for v in vals):.3f}, t_B {np.mean([v['t_B_ms'] for v in vals]):.0f} ms", flush=True)
        result[room][name] = dict(seeds=vals, median_total_dB=float(np.median(tot)))
(OUT / "estimation_check.json").write_text(json.dumps(result, indent=1) + "\n"); print("ALL DONE")

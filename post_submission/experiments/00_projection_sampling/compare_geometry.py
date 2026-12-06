# Compare the contour-sampled geometry layer (geometry_sdf.SDFGeometry) with the
# projection-sampled layer (geometry_sdf_proj.SDFGeometryProj) on the same solver:
#   (1) how far the points are off the level set, (2) corner detection,
#   (3) BVP reflected-field NMSE vs FEM (paper default es l/4, col l/5),
#   (4) dependence on the extraction grid, (5) estimation mode M=10, seed 0.
# Run from code/code_release:  python experiments/00_projection_sampling/compare_geometry.py
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, dataclasses
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b, method_b_anyroom as A, fem_gt
from geometry_sdf import SDFGeometry, detect_corners
from geometry_sdf_proj import SDFGeometryProj
from corner_basis import solve_esm_aug, corner_bases_from_sdf

OUT = Path(__file__).resolve().parent
LAYERS = [("contour g=0.005", lambda s, bb: SDFGeometry(s, bb, grid_h=0.005)),
          ("contour g=0.0025", lambda s, bb: SDFGeometry(s, bb, grid_h=0.0025)),
          ("proj    g=0.04", lambda s, bb: SDFGeometryProj(s, bb, grid_h=0.04)),
          ("proj    g=0.02", lambda s, bb: SDFGeometryProj(s, bb, grid_h=0.02)),
          ("proj    g=0.01", lambda s, bb: SDFGeometryProj(s, bb, grid_h=0.01))]
result = {}

def geometry(geo, cfg):
    lam = cfg.wavelength
    Z, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam)
    col, n = geo.level_set(0.0, cfg.col_spacing_frac*lam)
    colH, nH = geo.level_set(0.0, cfg.col_spacing_frac*lam, stagger=0.5)
    extra = corner_bases_from_sdf(geo, cfg.k, 2)
    return Z, col, n, colH, nH, extra

for room in ("lroom", "pillar"):
    R = A.ROOMS[room]; sdf, bbox = R["sdf"](), R["bbox"]
    ref_geo = SDFGeometryProj(sdf, bbox)                       # evaluation grid only
    pts, _, inside = ref_geo.eval_grid(0.04); pin = pts[inside]
    src = np.array([R["src"]])
    t0 = time.time(); mesh = R["mesh"](0.02); print(f"[{room}] mesh h=0.02: {time.time()-t0:.1f}s", flush=True)
    result[room] = {}
    for loss in (0.01, 0.001):
        cfg = dataclasses.replace(b.Config(), src=R["src"], loss=loss, use_obs_rows=False, known_strength=True,
                                  es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=True)
        t0 = time.time(); fem = fem_gt.FemRoom(mesh, cfg.k, cfg.src); p_refl_gt = fem.reflected(pin)
        print(f"[{room}] FEM loss={loss}: ndof={fem.ndof} {time.time()-t0:.1f}s", flush=True)
        rows = []
        for name, make in LAYERS:
            geo = make(sdf, bbox)
            t0 = time.time(); Z, col, n, colH, nH, extra = geometry(geo, cfg); t_geo = time.time() - t0
            cs = detect_corners(geo)
            est, grad, _, diag = solve_esm_aug(cfg, np.zeros((0, 2)), np.zeros(0), Z, col, n, extra)
            pr = est(pin, with_direct=False)
            row = dict(layer=name, loss=loss, B=len(Z), Nc=len(col),
                       off_wall_mm=1e3*float(np.abs(sdf(col)).max()),
                       off_offset_mm=1e3*float(np.abs(sdf(Z) - cfg.delta_frac*cfg.wavelength).max()),
                       reentrant=[(round(float(c["pos"][0]), 4), round(float(c["pos"][1]), 4), round(float(np.rad2deg(c["alpha"])), 2))
                                  for c in cs if c["reentrant"]],
                       n_wedge=diag["n_extra"], cond=float(diag["cond"]),
                       nmse_refl_dB=float(b.nmse_db(pr, p_refl_gt)),
                       bc_res=float(b.bc_residual(cfg, colH, nH, est, grad)), t_geo_s=t_geo)
            rows.append(row)
            print(f"  loss={loss:<6} {name}: B={row['B']} Nc={row['Nc']} off_wall={row['off_wall_mm']:.3f}mm "
                  f"off_offset={row['off_offset_mm']:.3f}mm wedge={row['n_wedge']} reentrant={row['reentrant']} "
                  f"NMSE_refl={row['nmse_refl_dB']:7.2f} dB  BCres={row['bc_res']:.2e} cond={row['cond']:.2e} t_geo={t_geo:.2f}s", flush=True)
        result[room][f"bvp_loss{loss}"] = rows

    # estimation mode, paper default, M=10, 5 seeds, contour 0.005 vs proj 0.02
    cfg = dataclasses.replace(b.Config(), src=R["src"], M=10, es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=False)
    fem = fem_gt.FemRoom(mesh, cfg.k, cfg.src)
    p_refl_gt = fem.reflected(pin)
    p_gt = cfg.beta_true*b.G(pin, src, cfg.k)[:, 0] + p_refl_gt
    mask = np.linalg.norm(pin - src[0], axis=1) > cfg.mask_radius
    est_rows = []
    for name, make in (LAYERS[0], LAYERS[3]):
        geo = make(sdf, bbox); Z, col, n, colH, nH, extra = geometry(geo, cfg)
        vals = []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            mics = ref_geo.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=src[0], avoid_r=cfg.mic_margin)
            p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics)
            ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
            p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
            t0 = time.time(); est, grad, beta_hat, diag = solve_esm_aug(cfg, mics, p_obs, Z, col, n, extra); t_B = time.time() - t0
            vals.append(dict(seed=seed, nmse_total_dB=float(b.nmse_db(est(pin)[mask], p_gt[mask])),
                             nmse_refl_dB=float(b.nmse_db(est(pin, with_direct=False), p_refl_gt)),
                             beta_err=float(abs(beta_hat - cfg.beta_true)), t_B_ms=1e3*t_B))
        med = float(np.median([v["nmse_total_dB"] for v in vals]))
        print(f"  estimation M=10 {name}: total NMSE per seed = " + ", ".join(f"{v['nmse_total_dB']:.2f}" for v in vals) +
              f"  (median {med:.2f} dB), beta_err max {max(v['beta_err'] for v in vals):.3f}, t_B {np.mean([v['t_B_ms'] for v in vals]):.0f} ms", flush=True)
        est_rows.append(dict(layer=name, seeds=vals, median_total_dB=med))
    result[room]["estimation_M10"] = est_rows

(OUT / "compare_geometry.json").write_text(json.dumps(result, indent=1) + "\n")
print("ALL DONE")

# Re-run Table 2 rows that need no gmsh (L-room, shoebox) and verify corner detection.
import sys, dataclasses, time, numpy as np
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b, method_b_anyroom as A
from geometry_sdf import SDFGeometry, sdf_shoebox, detect_corners

for room in ("lroom", "pillar"):
    geo = SDFGeometry(A.ROOMS[room]["sdf"](), A.ROOMS[room]["bbox"])
    cs = detect_corners(geo)
    print(f"{room}: corners = " + ", ".join(f"({c['pos'][0]:.3f},{c['pos'][1]:.3f}) {np.rad2deg(c['alpha']):.1f}deg" + ("*" if c["reentrant"] else "") for c in cs), flush=True)

COLS = [("lambda/3, no wedge", 1/3, 1/4, 0), ("lambda/3", 1/3, 1/4, 2), ("lambda/4", 1/4, 1/5, 2), ("lambda/5", 1/5, 1/6, 2)]
cache = {}
for name, es, col, nc in COLS:
    cfg = dataclasses.replace(b.Config(), src=A.ROOMS["lroom"]["src"], use_obs_rows=False, known_strength=True,
                              es_spacing_frac=es, col_spacing_frac=col, compute_cond=False)
    t0 = time.time()
    m = A.run(cfg, "lroom", 0.02, nc, verbose=False, make_plots=False, basis_cache=cache)
    print(f"lroom {name:20s}: NMSE_refl={m['NMSE_refl_dB']:7.2f} NMSE_total={m['NMSE_total_dB']:7.2f} B={m['B']} Nc={m['Nc']} wedge={m['n_corner_fn']} BCres={m['BC_res_est']:.3g} t_geo={m['t_geo_s']:.2f}s t_B={m['t_B_s']*1e3:.0f}ms [{time.time()-t0:.0f}s]", flush=True)
# manuscript default (col lambda/5, es lambda/4) in estimation mode, M=10, seed 0
cfg = dataclasses.replace(b.Config(), src=A.ROOMS["lroom"]["src"], M=10, es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=False)
m = A.run(cfg, "lroom", 0.02, 2, verbose=False, make_plots=False, basis_cache=cache)
print(f"lroom estimation M=10 seed0 (es l/4, col l/5): NMSE_total={m['NMSE_total_dB']:.2f} NMSE_refl={m['NMSE_refl_dB']:.2f} beta_err={m['beta_err']:.3f} BCres={m['BC_res_est']:.3g} t_B={m['t_B_s']*1e3:.0f}ms", flush=True)
m = A.run(dataclasses.replace(cfg, use_bc_rows=False), "lroom", 0.02, 2, verbose=False, make_plots=False, basis_cache=cache)
print(f"lroom estimation M=10 seed0 no-BC: NMSE_total={m['NMSE_total_dB']:.2f} NMSE_refl={m['NMSE_refl_dB']:.2f} beta_err={m['beta_err']:.3f}", flush=True)
for name, es, col, nc in COLS:
    cfg = dataclasses.replace(b.Config(), use_obs_rows=False, known_strength=True, es_spacing_frac=es, col_spacing_frac=col)
    lam = cfg.wavelength; geo = SDFGeometry(sdf_shoebox(cfg.Lx, cfg.Ly), (0, 0, cfg.Lx, cfg.Ly))
    Zes, _ = geo.level_set(cfg.delta_frac*lam, es*lam); c_, n_ = geo.level_set(0.0, col*lam)
    pts, shp = b.eval_grid(cfg); p_gt = b.gt_grid_cached(cfg, pts); src = np.array([cfg.src])
    p_refl = p_gt - cfg.beta_true*b.G(pts, src, cfg.k)[:, 0]
    gamma, bh, _ = b.solve_esm(cfg, np.zeros((0, 2)), np.zeros(0), Zes, c_, n_)
    print(f"shoebox {name:20s}: NMSE_refl={b.nmse_db(b.est_total(pts, gamma, 0.0, Zes, cfg), p_refl):7.2f} B={len(Zes)} Nc={len(c_)}", flush=True)

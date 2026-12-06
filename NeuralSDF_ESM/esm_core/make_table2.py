# =============================================================================
# Reproduces Table 2 of the paper: NMSE of the reflected field [dB] in the
# boundary-value mode (known beta, no microphones) versus the equivalent-source /
# collocation spacing, for the L-shaped room, the pillar room and the shoebox.
#   L-shaped room and pillar room: FEM reference (fem_gt.py, P2, h = 0.02),
#   geometry from the SDF only (geometry_sdf.py), re-entrant corners detected
#   automatically and given n_corner = 2 wedge functions (corner_basis.py).
#   Shoebox: image-source reference through the same SDF layer.
# Columns: (lambda/3, no wedge) | lambda/3 | lambda/4 | lambda/5   [ES spacing;
# collocation spacing is one step finer: lambda/4, lambda/4, lambda/5, lambda/6].
# Run: uv run --with numpy --with scipy --with matplotlib --with scikit-fem --with gmsh python make_table2.py | tee logs/make_table2.log
# =============================================================================
import dataclasses, time, numpy as np
import method_b_esm as b, method_b_anyroom as A
from geometry_sdf import SDFGeometry, sdf_shoebox

COLS = [("lambda/3, no wedge", 1/3, 1/4, 0), ("lambda/3", 1/3, 1/4, 2), ("lambda/4", 1/4, 1/5, 2), ("lambda/5", 1/5, 1/6, 2)]
rows = {}
cache = {}
for room in ("lroom", "pillar"):
    vals = []
    for name, es, col, nc in COLS:
        cfg = dataclasses.replace(b.Config(), src=A.ROOMS[room]["src"], use_obs_rows=False, known_strength=True,
                                  es_spacing_frac=es, col_spacing_frac=col, compute_cond=False)
        t0 = time.time()
        m = A.run(cfg, room, 0.02, nc, verbose=False, make_plots=False, basis_cache=cache)
        vals.append(m["NMSE_refl_dB"])
        print(f"{room:7s} {name:20s}: NMSE_refl={m['NMSE_refl_dB']:7.2f} dB  NMSE_total={m['NMSE_total_dB']:7.2f}  "
              f"B={m['B']} Nc={m['Nc']} wedge_fns={m['n_corner_fn']}  BCres={m['BC_res_est']:.3g}  [{time.time()-t0:.0f}s]", flush=True)
    rows[room] = vals
# shoebox through the SDF layer, image-source reference
vals = []
for name, es, col, nc in COLS:
    cfg = dataclasses.replace(b.Config(), use_obs_rows=False, known_strength=True, es_spacing_frac=es, col_spacing_frac=col)
    lam = cfg.wavelength; geo = SDFGeometry(sdf_shoebox(cfg.Lx, cfg.Ly), (0, 0, cfg.Lx, cfg.Ly))
    Zes, _ = geo.level_set(cfg.delta_frac*lam, es*lam); c_, n_ = geo.level_set(0.0, col*lam)
    pts, shp = b.eval_grid(cfg); p_gt = b.gt_grid_cached(cfg, pts); src = np.array([cfg.src])
    p_refl = p_gt - cfg.beta_true*b.G(pts, src, cfg.k)[:, 0]
    gamma, bh, _ = b.solve_esm(cfg, np.zeros((0, 2)), np.zeros(0), Zes, c_, n_)
    v = b.nmse_db(b.est_total(pts, gamma, 0.0, Zes, cfg), p_refl); vals.append(v)
    print(f"shoebox {name:20s}: NMSE_refl={v:7.2f} dB  B={len(Zes)} Nc={len(c_)}", flush=True)
rows["shoebox"] = vals
print("\n=== Table 2: NMSE of the reflected field [dB], boundary-value mode ===")
print(f"{'room':10s}" + "".join(f"{c[0]:>22s}" for c in COLS))
for r, v in rows.items():
    print(f"{r:10s}" + "".join(f"{x:22.1f}" for x in v))

# Pillar room: (1) Table 2 row re-run (boundary-value mode), (2) FEM mesh convergence h=0.04/0.02/0.01 on gmsh meshes.
import sys, dataclasses, time, numpy as np
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b, method_b_anyroom as A, fem_gt
from geometry_sdf import SDFGeometry

COLS = [("lambda/3, no wedge", 1/3, 1/4, 0), ("lambda/3", 1/3, 1/4, 2), ("lambda/4", 1/4, 1/5, 2), ("lambda/5", 1/5, 1/6, 2)]
cache = {}
print("== Table 2, pillar row (FEM h=0.02) ==", flush=True)
for name, es, col, nc in COLS:
    cfg = dataclasses.replace(b.Config(), src=A.ROOMS["pillar"]["src"], use_obs_rows=False, known_strength=True,
                              es_spacing_frac=es, col_spacing_frac=col, compute_cond=False)
    t0 = time.time()
    m = A.run(cfg, "pillar", 0.02, nc, verbose=False, make_plots=False, basis_cache=cache)
    print(f"pillar {name:20s}: NMSE_refl={m['NMSE_refl_dB']:7.2f} NMSE_total={m['NMSE_total_dB']:7.2f} B={m['B']} Nc={m['Nc']} wedge={m['n_corner_fn']} BCres={m['BC_res_est']:.3g} fem_ndof={m['fem_ndof']} t_B={m['t_B_s']*1e3:.0f}ms [{time.time()-t0:.0f}s]", flush=True)
cfg = dataclasses.replace(b.Config(), src=A.ROOMS["pillar"]["src"], M=10, es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=False)
m = A.run(cfg, "pillar", 0.02, 2, verbose=False, make_plots=False, basis_cache=cache)
print(f"pillar estimation M=10 seed0 (es l/4, col l/5): NMSE_total={m['NMSE_total_dB']:.2f} NMSE_refl={m['NMSE_refl_dB']:.2f} beta_err={m['beta_err']:.3f} t_B={m['t_B_s']*1e3:.0f}ms", flush=True)
m = A.run(dataclasses.replace(cfg, use_bc_rows=False), "pillar", 0.02, 2, verbose=False, make_plots=False, basis_cache=cache)
print(f"pillar estimation M=10 seed0 no-BC: NMSE_total={m['NMSE_total_dB']:.2f} beta_err={m['beta_err']:.3f}", flush=True)

print("== pillar FEM convergence (reflected field, interior points >=3 cm from walls) ==", flush=True)
R = A.ROOMS["pillar"]; geo = SDFGeometry(R["sdf"](), R["bbox"])
cfg = dataclasses.replace(b.Config(), src=R["src"])
pts, shp, inside = geo.eval_grid(cfg.grid_h); pin = pts[geo.inside(pts, margin=0.03)]
sols = {}
for h in (0.04, 0.02, 0.01):
    t0 = time.time(); mesh = R["mesh"](h); t1 = time.time()
    fem = fem_gt.FemRoom(mesh, cfg.k, cfg.src, cfg.beta_true); sols[h] = fem.reflected(pin)
    print(f"  h={h}: ndof={fem.ndof}  mesh {t1-t0:.0f}s, solve {time.time()-t1:.0f}s", flush=True)
d1 = b.nmse_db(sols[0.04], sols[0.02]); d2 = b.nmse_db(sols[0.02], sols[0.01])
p = (d1 - d2)/(20*np.log10(2))
print(f"  pillar: NMSE(h=0.04 vs 0.02) = {d1:.2f} dB;  NMSE(h=0.02 vs 0.01) = {d2:.2f} dB;  observed order p ~ {p:.2f};  est. error of h=0.02 ~ {d2 - 20*np.log10(1-2**(-p)):.1f} dB", flush=True)
np.savez(f"{sys.argv[1]}/fem_convergence_pillar.npz", pin=pin, **{f"h{h}": sols[h] for h in sols})

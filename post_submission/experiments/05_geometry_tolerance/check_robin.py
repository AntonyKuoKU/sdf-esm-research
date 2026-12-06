# Sanity checks for the admittance (Robin) path: ESM with the TRUE geometry vs FEM.
#  (1) plain rect, uniform beta 0.05          (2) plain rect, per-wall beta          (3) full realistic rect (wobble + objects + per-wall beta)
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, time, dataclasses
from pathlib import Path
import numpy as np
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room
from corner_basis import solve_esm_aug, corner_bases_from_sdf
from evalgeo import Context
from autodelta import auto_discretisation
from scene import scene_cfgs
from rooms_real import make_rect

def bvp(R, f, label, fine=True):
    sdf = R["sdf"](); geo = SDFGeometryProj(sdf, R["bbox"]); cfg = scene_cfgs([f], M=10, src=R["src"])[0]
    cfg = dataclasses.replace(cfg, beta_imp=R["beta_imp"], use_obs_rows=False, known_strength=True)
    t0 = time.time(); fem = get_fem_room(R["name"], R, cfg.k); tf = time.time() - t0; ctx = Context(sdf, geo, cfg, fem)
    loops = geo.oriented_loops(0.0); g = auto_discretisation(geo, cfg.wavelength, loops=loops, spacing_mult=0.5 if fine else 1.0)
    Z, col, n = g["Z"], g["col"], g["n"]
    extra = corner_bases_from_sdf(geo, cfg.k, 2) if R["true_corners"] else None
    est, _, _, _ = solve_esm_aug(cfg, np.zeros((0, 2)), np.zeros(0), Z, col, n, extra)
    v = float(b.nmse_db(est(ctx.pin, with_direct=False), ctx.p_refl_gt))
    print(f"{label:55s} {f:5.0f} Hz  FEM ndof {fem.ndof} ({tf:.0f}s)  loops {len(loops)}  B {len(Z)}  BVP {v:6.1f} dB", flush=True); return v

import sys as _s; FINE = "--fine" in _s.argv
for f in (300.0, 500.0):
    R = make_rect(amp=0.0, objs=False, betas=False); R["beta_imp"] = 0.05; R["fem_tag"] = "_ub05"; bvp(R, f, "(1) plain rect, uniform beta 0.05", FINE)
    R = make_rect(amp=0.0, objs=False, betas=True); bvp(R, f, "(2) plain rect, per-wall beta", FINE)
    R = make_rect(amp=0.0, objs=True, betas=False); bvp(R, f, "(3a) rect + 2 objects, rigid", FINE)
    R = make_rect(amp=0.01, objs=False, betas=False); bvp(R, f, "(3b) rect + wobble, rigid", FINE)
    R = make_rect(); bvp(R, f, "(3c) realistic rect: wobble + objects + per-wall beta", FINE)
print("CHECK DONE")

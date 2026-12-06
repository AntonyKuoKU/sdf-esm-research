# (A) Layer comparison with the corner-aware projection layer (grid 0.04/0.02/0.01 should agree),
# (B) sampling-phase sweep: shift all collocation / ES points along the walls by a fraction
#     `stagger` of the spacing and record BVP NMSE, cond, min distance of collocation points
#     to corners. Hypothesis: the "grid sensitivity" seen before is sampling-phase sensitivity.
# Run from code/code_release:  python experiments/00_projection_sampling/phase_sweep.py
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, dataclasses
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b, method_b_anyroom as A
from geometry_sdf import SDFGeometry, detect_corners
from geometry_sdf_proj import SDFGeometryProj
from corner_basis import solve_esm_aug, corner_bases_from_sdf
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fem_cache import get_fem

OUT = Path(__file__).resolve().parent
result = {}

def solve_bvp(geo, cfg, p_refl_gt, pin, stagger=0.0):
    lam = cfg.wavelength
    Z, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam, stagger=stagger)
    col, n = geo.level_set(0.0, cfg.col_spacing_frac*lam, stagger=stagger)
    colH, nH = geo.level_set(0.0, cfg.col_spacing_frac*lam, stagger=stagger + 0.5)
    extra = corner_bases_from_sdf(geo, cfg.k, 2)
    cs = detect_corners(geo)
    cpos = np.array([c["pos"] for c in cs]) if cs else np.zeros((0, 2))
    dmin = float(np.min(np.linalg.norm(col[:, None] - cpos[None], axis=-1))) if len(cpos) else np.nan
    est, grad, _, diag = solve_esm_aug(cfg, np.zeros((0, 2)), np.zeros(0), Z, col, n, extra)
    pr = est(pin, with_direct=False)
    return dict(B=len(Z), Nc=len(col), n_wedge=diag["n_extra"], cond=float(diag["cond"]),
                nmse_refl_dB=float(b.nmse_db(pr, p_refl_gt)), bc_res=float(b.bc_residual(cfg, colH, nH, est, grad)),
                col_to_corner_mm=1e3*dmin, off_wall_mm=1e3*float(np.abs(geo.sdf(col)).max()))

for room in ("lroom", "pillar"):
    R = A.ROOMS[room]; sdf, bbox = R["sdf"](), R["bbox"]
    pts, _, inside = SDFGeometryProj(sdf, bbox).eval_grid(0.04); pin = pts[inside]
    result[room] = {}
    for loss in (0.01, 0.001):
        cfg = dataclasses.replace(b.Config(), src=R["src"], loss=loss, use_obs_rows=False, known_strength=True,
                                  es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=True)
        fem = get_fem(room, cfg.k); p_refl_gt = fem.reflected(pin)
        # (A) layers
        layers = [("contour g=0.005", SDFGeometry(sdf, bbox, grid_h=0.005)),
                  ("contour g=0.0025", SDFGeometry(sdf, bbox, grid_h=0.0025)),
                  ("proj-loop g=0.02", SDFGeometryProj(sdf, bbox, grid_h=0.02, split_at_corners=False)),
                  ("proj-corner g=0.04", SDFGeometryProj(sdf, bbox, grid_h=0.04)),
                  ("proj-corner g=0.02", SDFGeometryProj(sdf, bbox, grid_h=0.02)),
                  ("proj-corner g=0.01", SDFGeometryProj(sdf, bbox, grid_h=0.01))]
        rows = []
        for name, geo in layers:
            t0 = time.time(); r = solve_bvp(geo, cfg, p_refl_gt, pin); r["layer"] = name; r["t_s"] = time.time() - t0; rows.append(r)
            print(f"[{room} loss={loss}] {name:20s} B={r['B']} Nc={r['Nc']} wedge={r['n_wedge']} off_wall={r['off_wall_mm']:.3f}mm "
                  f"col->corner={r['col_to_corner_mm']:.1f}mm NMSE_refl={r['nmse_refl_dB']:7.2f} dB cond={r['cond']:.2e} BCres={r['bc_res']:.2e}", flush=True)
        result[room][f"layers_loss{loss}"] = rows
        # (B) phase sweep on the corner-aware layer
        geo = SDFGeometryProj(sdf, bbox, grid_h=0.02)
        sweep = []
        for st in np.linspace(-0.45, 0.45, 10):
            r = solve_bvp(geo, cfg, p_refl_gt, pin, stagger=float(st)); r["stagger"] = float(st); sweep.append(r)
            print(f"[{room} loss={loss}] stagger={st:+.2f}: Nc={r['Nc']} col->corner={r['col_to_corner_mm']:5.1f}mm "
                  f"NMSE_refl={r['nmse_refl_dB']:7.2f} dB cond={r['cond']:.2e} BCres={r['bc_res']:.2e}", flush=True)
        v = [r["nmse_refl_dB"] for r in sweep]
        print(f"[{room} loss={loss}] phase sweep: NMSE_refl min/median/max = {min(v):.2f} / {np.median(v):.2f} / {max(v):.2f} dB", flush=True)
        result[room][f"phase_loss{loss}"] = sweep

(OUT / "phase_sweep.json").write_text(json.dumps(result, indent=1) + "\n")
print("ALL DONE")

# Why is the star 20-30 dB worse than the L-room / cross even with wedge bases?  Cheap diagnostic at 500 Hz on the
# cached FEM: wedge terms 2/4/6 x delta 6.9/3.4/1.7 cm, and the BVP residual split into "near tips" / "near re-entrant" / rest.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, dataclasses
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room
from corner_basis import solve_esm_aug, corner_bases_from_sdf
from evalgeo import Context
from scene import scene_cfgs
from rooms_gallery import GALLERY
rk = sys.argv[1] if len(sys.argv) > 1 else "star5_r0.5"; f = 500.0
R = GALLERY[rk](); sdf = R["sdf"](); geo = SDFGeometryProj(sdf, R["bbox"]); cfg = scene_cfgs([f], M=10, src=R["src"])[0]; lam = cfg.wavelength
fem = get_fem_room("gal_" + rk, R, cfg.k); ctx = Context(sdf, geo, cfg, fem); cfg_bvp = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
tips = np.array([p for p, a in R["corners"] if a < 180]); reent = np.array([p for p, a in R["corners"] if a > 180])
dt = np.linalg.norm(ctx.pin[:, None] - tips[None], axis=-1).min(1); dr = np.linalg.norm(ctx.pin[:, None] - reent[None], axis=-1).min(1)
zones = {"tip<0.5": dt < 0.5, "reent<0.5": (dr < 0.5) & (dt >= 0.5), "rest": (dt >= 0.5) & (dr >= 0.5)}
print(f"{rk} 500 Hz  pin {len(ctx.pin)}  zones " + ", ".join(f"{k} {m.sum()}" for k, m in zones.items()), flush=True)
out = {}
for nterm in (2, 4, 6):
    extra = corner_bases_from_sdf(geo, cfg.k, nterm)
    for dcm in (6.9, 3.4, 1.7):
        d = dcm/100; Z, _ = geo.level_set(d, min(lam/12, 0.08, 0.8*d)); col, n = geo.level_set(0.0, min(lam/15, 0.064, 0.5*d))
        t0 = time.time(); est, _, _, diag = solve_esm_aug(cfg_bvp, np.zeros((0, 2)), np.zeros(0), Z, col, n, extra)
        pr = est(ctx.pin, with_direct=False); err = np.abs(pr - ctx.p_refl_gt)**2; den = np.mean(np.abs(ctx.p_refl_gt)**2)
        tot = 10*np.log10(err.mean()/den); zs = {k: 10*np.log10(err[m].mean()/den) for k, m in zones.items()}
        out[f"n{nterm}_d{dcm}"] = dict(B=len(Z), Nc=len(col), bvp=float(tot), zones={k: float(v) for k, v in zs.items()})
        print(f"  wedge terms {nterm}  delta {dcm:.1f} cm  B {len(Z):4d} Nc {len(col):4d}  BVP {tot:6.1f} dB  | " + "  ".join(f"{k} {v:6.1f}" for k, v in zs.items()) + f"  ({time.time()-t0:.0f}s)", flush=True)
(HERE/f"gallery_star_diag_{rk}.json").write_text(json.dumps(out, indent=1) + "\n"); print("DIAG DONE")

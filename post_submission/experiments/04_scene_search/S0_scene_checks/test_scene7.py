import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, numpy as np
sys.path.insert(0, "."); from scene import *
from objroom import Observations, solve
from fem_cache import get_fem_room
import method_b_esm as b
cfg = scene_cfgs([500.0])[0]
V = {"B_rect_disc": {"room": TRUE["room"], "objs": [TRUE["objs"][0]], "feats": []},
     "C_rect_box": {"room": TRUE["room"], "objs": [TRUE["objs"][2]], "feats": []},
     "D_rect_feats": {"room": TRUE["room"], "objs": [], "feats": TRUE["feats"]},
     "E_rect_2disc": {"room": TRUE["room"], "objs": TRUE["objs"][:2], "feats": []}}
for name, sc_t in V.items():
    RD = dict(name=name, src=SRC, bbox=scene_bbox(sc_t), mesh=None); fem = get_fem_room(name, RD, cfg.k); sc = Scene(sc_t)
    obs = Observations(sc, sc_t, [fem], [cfg], 10, 0, snr_db=30.0); g = sc.geometry(sc_t, cfg)
    for tag, gg in (("wedge", g), ("no-wedge", dict(g, extra=None))):
        cfg_b = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True); est_b, _ = solve(gg, cfg_b, obs.mics, obs.p_obs[0])
        e = np.abs(est_b(obs.pin) - obs.p_gt[0])**2; gt2 = np.abs(obs.p_gt[0])**2; cb = 10*np.log10(e[obs.mask].sum()/gt2[obs.mask].sum())
        near = scene_sdf(sc_t)(obs.pin) > -0.25
        print(f"{name:13s} {tag:9s}: BVP-only {cb:6.1f} dB  near-boundary {10*np.log10(e[near].sum()/gt2[near].sum()):6.1f}  far {10*np.log10(e[~near].sum()/gt2[~near].sum()):6.1f}  (n_es {len(gg['Z'])}, n_col {len(gg['col'])})", flush=True)
        if gg["extra"] is None: break
    # per-object error
    for k, p in sc_t["objs"]:
        m = obj_sdf(k, p)(obs.pin) < 0.3; print(f"    near {k}: {10*np.log10(e[m].sum()/gt2[m].sum()):6.1f} dB")
# box corner detection details
sc_t = V["C_rect_box"]; from geometry_sdf import detect_corners; from geometry_sdf_proj import SDFGeometryProj
geo = SDFGeometryProj(scene_sdf(sc_t), Scene(sc_t).bbox)
for c in detect_corners(geo): print("corner", np.round(c["pos"], 3), "alpha", round(np.degrees(c["alpha"]), 1), "phi0", round(np.degrees(c["phi0"]), 1))

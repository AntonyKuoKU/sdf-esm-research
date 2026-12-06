import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, numpy as np, time
from scene import *
from objroom import Observations, solve
from fem_cache import get_fem_room
import method_b_esm as b
V = {"scene1v2": TRUE, "C_rect_rbox10": {"room": TRUE["room"], "objs": [TRUE["objs"][2]], "feats": []}, "E_rect_2disc": {"room": TRUE["room"], "objs": TRUE["objs"][:2], "feats": []}}
for name, sc_t in V.items():
    for f in ((100.0, 300.0, 500.0, 700.0, 1000.0) if name == "scene1v2" else (100.0, 300.0, 500.0)):
        cfg = scene_cfgs([f])[0]; fem = get_fem_room(name, dict(name=name, src=SRC, bbox=scene_bbox(sc_t), mesh=None), cfg.k); sc = Scene(sc_t)
        obs = Observations(sc, sc_t, [fem], [cfg], 10, 0, snr_db=30.0); t0 = time.time(); g = sc.geometry(sc_t, cfg); tg = time.time() - t0
        cfg_b = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True); est_b, _ = solve(g, cfg_b, obs.mics, obs.p_obs[0]); est, _ = solve(g, cfg, obs.mics, obs.p_obs[0])
        print(f"{name:14s} f {f:5.0f}: BVP-only {float(b.nmse_db(est_b(obs.pin)[obs.mask], obs.p_gt[0][obs.mask])):6.1f} dB  estimation {float(b.nmse_db(est(obs.pin)[obs.mask], obs.p_gt[0][obs.mask])):6.1f} dB  (n_es {len(g['Z'])}, n_col {len(g['col'])}; geometry {tg:.1f}s)", flush=True)

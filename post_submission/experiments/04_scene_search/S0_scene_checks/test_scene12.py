import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, numpy as np
from scene import *
from objroom import Observations, solve
from fem_cache import get_fem_room
import method_b_esm as b
V = {"A_rect": {"room": TRUE["room"], "objs": [], "feats": []},
     "B_rect_disc": {"room": TRUE["room"], "objs": [TRUE["objs"][0]], "feats": []},
     "E_rect_2disc": {"room": TRUE["room"], "objs": TRUE["objs"][:2], "feats": []},
     "C_rect_rbox10": {"room": TRUE["room"], "objs": [TRUE["objs"][2]], "feats": []},
     "D_rect_feats": {"room": TRUE["room"], "objs": [], "feats": TRUE["feats"]}}
for f in (100.0, 300.0):
    for name, sc_t in V.items():
        cfg = scene_cfgs([f])[0]
        outline = room_outline(sc_t["room"], sc_t["feats"]); holes = [obj_outline(k, p) for k, p in sc_t["objs"]]
        RD = dict(name=name, src=SRC, bbox=scene_bbox(sc_t), mesh=lambda h, o=outline, hh=holes: gmsh_polyline_mesh(o, h, holes=hh)); fem = get_fem_room(name, RD, cfg.k); sc = Scene(sc_t)
        obs = Observations(sc, sc_t, [fem], [cfg], 10, 0, snr_db=30.0); g = sc.geometry(sc_t, cfg)
        cfg_b = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True); est_b, grad_b, _, _ = solve_full = __import__("corner_basis").solve_esm_aug(cfg_b, obs.mics, obs.p_obs[0], g["Z"], g["col"], g["n"], None)
        bc = np.abs(np.einsum("nd,nd->n", grad_b(g["col"]), g["n"]))                     # Neumann residual at collocation
        est, _ = solve(g, cfg, obs.mics, obs.p_obs[0])
        print(f"f {f:4.0f} {name:14s}: BVP-only {float(b.nmse_db(est_b(obs.pin)[obs.mask], obs.p_gt[0][obs.mask])):6.1f} dB  est {float(b.nmse_db(est(obs.pin)[obs.mask], obs.p_gt[0][obs.mask])):6.1f}  BC residual rms {bc.mean():.2e} max {bc.max():.2e}  (n_es {len(g['Z'])}, n_col {len(g['col'])}, delta {cfg.delta_frac*cfg.wavelength:.3f})", flush=True)

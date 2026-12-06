import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, numpy as np
sys.path.insert(0, "."); from scene import *
from objroom import Observations, make_cfgs, solve
from fem_cache import get_fem_room
import method_b_esm as b
def run(name, sc_t, f, **over):
    cfg = dataclasses.replace(make_cfgs([f], src=SRC, M=10)[0], **over)
    outline = room_outline(sc_t["room"], sc_t["feats"]); holes = [obj_outline(k, p) for k, p in sc_t["objs"]]
    RD = dict(name=name, src=SRC, bbox=scene_bbox(sc_t), mesh=lambda h: gmsh_polyline_mesh(outline, h, holes=holes)); fem = get_fem_room(name, RD, cfg.k); sc = Scene(sc_t)
    obs = Observations(sc, sc_t, [fem], [cfg], 10, 0, snr_db=30.0); g = sc.geometry(sc_t, cfg)
    est, _ = solve(g, cfg, obs.mics, obs.p_obs[0]); c = float(b.nmse_db(est(obs.pin)[obs.mask], obs.p_gt[0][obs.mask])); J = 10*np.log10(np.sum(np.abs(est(obs.mics) - obs.p_obs[0])**2)/np.sum(np.abs(obs.p_obs[0])**2))
    # BVP-only solve (no mic rows) for reference
    cfg_b = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True); est_b, _ = solve(g, cfg_b, obs.mics, obs.p_obs[0]); cb = float(b.nmse_db(est_b(obs.pin)[obs.mask], obs.p_gt[0][obs.mask]))
    print(f"{name:13s} f {f:5.0f} {over}: J {J:6.1f}  completion {c:6.1f} dB   BVP-only {cb:6.1f} dB  (n_es {len(g['Z'])}, n_col {len(g['col'])})", flush=True)
B = {"room": TRUE["room"], "objs": [TRUE["objs"][0]], "feats": []}
run("B_rect_disc", B, 500.0)
run("B_rect_disc", B, 500.0, es_spacing_frac=1/6, col_spacing_frac=1/8)
run("B_rect_disc", B, 500.0, es_spacing_frac=1/8, col_spacing_frac=1/10, delta_frac=0.15)
run("B_rect_disc", B, 500.0, lam_reg=1e-6)
run("B_rect_disc", B, 500.0, lam_reg=1e-2)
run("B_rect_disc", B, 1000.0)
run("A_rect", {"room": TRUE["room"], "objs": [], "feats": []}, 500.0)
Bbig = {"room": TRUE["room"], "objs": [["disc", [3.6, 2.9, 0.45]]], "feats": []}
run("B_rect_disc45", Bbig, 500.0)

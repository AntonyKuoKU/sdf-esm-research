import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, time, copy, numpy as np, itertools
sys.path.insert(0, "."); from scene import *
from objroom import Observations, make_cfgs, solve
from fem_cache import get_fem_room
from geometry_sdf_proj import SDFGeometryProj
from corner_basis import corner_bases_from_sdf
import method_b_esm as b
cfgs = make_cfgs([500.0], src=SRC, M=10); cfg = cfgs[0]; lam = cfg.wavelength
def geometry_split(sc_t, bbox, cfg, d_frac=0.5, n_es_min=16, n_col_min=24, es_frac=None, col_frac=None):
    es_frac = es_frac or cfg.es_spacing_frac; col_frac = col_frac or cfg.col_spacing_frac; lam = cfg.wavelength; d = cfg.delta_frac*lam
    room = scene_sdf({"room": sc_t["room"], "objs": [], "feats": sc_t["feats"]}); gr = SDFGeometryProj(room, bbox)
    Z, _ = gr.level_set(d, es_frac*lam); col, n = gr.level_set(0.0, col_frac*lam); Zs, cols, ns = [Z], [col], [n]
    for k, p in sc_t["objs"]:
        o = obj_sdf(k, p); rin = p[2] if k == "disc" else min(p[2], p[3]); per = 2*np.pi*p[2] if k == "disc" else 4*(p[2] + p[3])
        do = min(d, d_frac*rin); go = SDFGeometryProj(lambda q, o=o: -o(q), bbox)
        Zo, _ = go.level_set(-do, min(es_frac*lam, per/n_es_min)); co, no = go.level_set(0.0, min(col_frac*lam, per/n_col_min))
        Zs.append(Zo); cols.append(co); ns.append(no)
    full = SDFGeometryProj(scene_sdf(sc_t), bbox)
    return dict(Z=np.vstack(Zs), col=np.vstack(cols), n=np.vstack(ns), extra=corner_bases_from_sdf(full, cfg.k, 2), geo=full)
for name, sc_t in {"B_rect_disc": {"room": TRUE["room"], "objs": [TRUE["objs"][0]], "feats": []}, "C_rect_box": {"room": TRUE["room"], "objs": [TRUE["objs"][2]], "feats": []}, "E_rect_2disc": {"room": TRUE["room"], "objs": TRUE["objs"][:2], "feats": []}}.items():
    RD = dict(name=name, src=SRC, bbox=scene_bbox(sc_t), mesh=None); fem = get_fem_room(name, RD, cfg.k); sc = Scene(sc_t)
    obs = Observations(sc, sc_t, [fem], cfgs, 10, 0, snr_db=30.0)
    for d_frac, n_es, n_col in [(0.5, 16, 24), (0.5, 24, 36), (0.3, 24, 36), (0.6, 24, 36), (0.5, 32, 48), (0.5, 24, 24)]:
        g = geometry_split(sc_t, sc.bbox, cfg, d_frac, n_es, n_col)
        est, _ = solve(g, cfg, obs.mics, obs.p_obs[0]); c = float(b.nmse_db(est(obs.pin)[obs.mask], obs.p_gt[0][obs.mask])); J = 10*np.log10(np.sum(np.abs(est(obs.mics) - obs.p_obs[0])**2)/np.sum(np.abs(obs.p_obs[0])**2))
        print(f"{name:13s} d_frac {d_frac} n_es_min {n_es:2d} n_col_min {n_col:2d}: J {J:6.1f}  completion {c:6.1f} dB  (n_es {len(g['Z'])}, n_col {len(g['col'])})", flush=True)

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, time, copy, numpy as np
sys.path.insert(0, "."); import scene as S
from scene import *
from objroom import Observations, make_cfgs, objectives, completion
from fem_cache import get_fem_room
variants = {
 "A_rect":        {"room": TRUE["room"], "objs": [], "feats": []},
 "B_rect_disc":   {"room": TRUE["room"], "objs": [TRUE["objs"][0]], "feats": []},
 "C_rect_box":    {"room": TRUE["room"], "objs": [TRUE["objs"][2]], "feats": []},
 "D_rect_feats":  {"room": TRUE["room"], "objs": [], "feats": TRUE["feats"]},
 "E_rect_2disc":  {"room": TRUE["room"], "objs": TRUE["objs"][:2], "feats": []},
}
cfgs = make_cfgs([500.0], src=SRC, M=10)
for name, sc_t in variants.items():
    outline = room_outline(sc_t["room"], sc_t["feats"]); holes = [obj_outline(k, p) for k, p in sc_t["objs"]]
    RD = dict(name=name, src=SRC, bbox=scene_bbox(sc_t), mesh=lambda h, o=outline, hh=holes: gmsh_polyline_mesh(o, h, holes=hh))
    fem = get_fem_room(name, RD, cfgs[0].k); sc = Scene(sc_t)
    obs = Observations(sc, sc_t, [fem], cfgs, 10, 0, snr_db=30.0); fwd = SceneCache(sc)
    r = objectives(sc_t, obs, fwd, loo=False); c = completion(sc_t, obs, fwd); g = fwd.get(sc_t, cfgs[0])
    print(f"{name:14s} J(true) {10*np.log10(r['fit']):6.1f} dB  completion {c['mean_dB']:6.1f} dB  n_col {len(g['col'])} n_es {len(g['Z'])} wedges {0 if g['extra'] is None else len(g['extra'].parts)}", flush=True)

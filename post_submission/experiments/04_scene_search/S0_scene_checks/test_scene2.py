import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, time, copy, numpy as np
sys.path.insert(0, "."); from scene import *
from objroom import Observations, make_cfgs, objectives, completion, solve
from fem_cache import get_fem_room
import method_b_esm as b
RD = true_room_dict(); sc = Scene(TRUE); cfgs = make_cfgs([500.0], src=SRC, M=10); fem = get_fem_room(NAME, RD, cfgs[0].k)
obs = Observations(sc, TRUE, [fem], cfgs, 10, 0, snr_db=30.0); fwd = SceneCache(sc); cfg = cfgs[0]
def comp_of(g):
    est, _ = solve(g, cfg, obs.mics, obs.p_obs[0]); return float(b.nmse_db(est(obs.pin)[obs.mask], obs.p_gt[0][obs.mask]))
g = fwd.get(TRUE, cfg); print("baseline", comp_of(g))
g2 = dict(g); g2["extra"] = None; print("no wedge", comp_of(g2))
# per-loop ES: room walls at delta, objects at min(delta, 0.4*inradius)
from geometry_sdf_proj import SDFGeometryProj
geo = g["geo"]; lam = cfg.wavelength; d = cfg.delta_frac*lam
room_sdf = scene_sdf({"room": TRUE["room"], "objs": [], "feats": TRUE["feats"]}); gr = SDFGeometryProj(room_sdf, sc.bbox)
Zr, _ = gr.level_set(d, cfg.es_spacing_frac*lam); Zs = [Zr]
for k, p in TRUE["objs"]:
    rin = p[2] if k == "disc" else min(p[2], p[3]); do = min(d, 0.4*rin)
    go = SDFGeometryProj(lambda q, o=obj_sdf(k, p): -o(q), sc.bbox); Zo, _ = go.level_set(-do, cfg.es_spacing_frac*lam)   # inside the object: -obj sdf < 0 inside air... level -do of (-obj) = obj sdf = +do?  check sign below
    print(k, "inradius", rin, "delta_obj", round(do, 3), "n_es", len(Zo), "obj sdf at Zo", np.round(obj_sdf(k, p)(Zo)[:3], 3))
    Zs.append(Zo)
g3 = dict(g); g3["Z"] = np.vstack(Zs); print("per-loop offset, with wedge", comp_of(g3)); g4 = dict(g3); g4["extra"] = None; print("per-loop offset, no wedge", comp_of(g4))
print("room ES", len(Zr), "total", len(g3["Z"]))
# where is the error? per-region NMSE
est, _ = solve(g3, cfg, obs.mics, obs.p_obs[0]); e = np.abs(est(obs.pin) - obs.p_gt[0])**2; gt2 = np.abs(obs.p_gt[0])**2
for k, p in TRUE["objs"]:
    m = obj_sdf(k, p)(obs.pin) < 0.3; print(k, "near-object NMSE", 10*np.log10(e[m].sum()/gt2[m].sum()))
m = scene_sdf(TRUE)(obs.pin) > -0.3; print("near walls/objects (<30cm)", 10*np.log10(e[m].sum()/gt2[m].sum()), "far", 10*np.log10(e[~m].sum()/gt2[~m].sum()))

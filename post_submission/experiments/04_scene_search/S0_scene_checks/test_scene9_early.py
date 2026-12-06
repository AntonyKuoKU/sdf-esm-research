import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, numpy as np
sys.path.insert(0, "."); from scene import *
from objroom import Observations, solve
from fem_cache import get_fem_room
from geometry_sdf_proj import SDFGeometryProj
import method_b_esm as b
sc_t = {"room": TRUE["room"], "objs": [TRUE["objs"][0]], "feats": []}; sc = Scene(sc_t); cfg = scene_cfgs([500.0])[0]; lam = cfg.wavelength; d = cfg.delta_frac*lam
fem = get_fem_room("B_rect_disc", dict(name="B_rect_disc", src=SRC, bbox=scene_bbox(sc_t), mesh=None), cfg.k)
obs = Observations(sc, sc_t, [fem], [cfg], 10, 0, snr_db=30.0); cfg_b = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
def bvp(g):
    est_b, _ = solve(g, cfg_b, obs.mics, obs.p_obs[0]); return float(b.nmse_db(est_b(obs.pin)[obs.mask], obs.p_gt[0][obs.mask]))
g = sc.geometry(sc_t, cfg); print("full", bvp(g))
room = scene_sdf({"room": sc_t["room"], "objs": [], "feats": []}); gr = SDFGeometryProj(room, sc.bbox)
Zr, _ = gr.level_set(d, cfg.es_spacing_frac*lam); cr, nr = gr.level_set(0.0, cfg.col_spacing_frac*lam)
k, p = sc_t["objs"][0]; o = obj_sdf(k, p); go = SDFGeometryProj(lambda q: -o(q), sc.bbox)
Zo, _ = go.level_set(-d, cfg.es_spacing_frac*lam); co, no = go.level_set(0.0, cfg.col_spacing_frac*lam)
print("full: n_es", len(g["Z"]), "n_col", len(g["col"]), " split: room es", len(Zr), "col", len(cr), " obj es", len(Zo), "col", len(co))
# which ES of the full geometry are inside the disc?
ins = o(g["Z"]) < 0; print("full ES inside disc", ins.sum(), "at obj sdf", np.round(o(g["Z"][ins])[:3], 3), " split obj ES at obj sdf", np.round(o(Zo)[:3], 3))
print("replace Z only ", bvp(dict(g, Z=np.vstack([Zr, Zo]))))
print("replace col only", bvp(dict(g, col=np.vstack([cr, co]), n=np.vstack([nr, no]))))
print("split both      ", bvp(dict(g, Z=np.vstack([Zr, Zo]), col=np.vstack([cr, co]), n=np.vstack([nr, no]))))
# normals check: full normals at disc collocation vs split normals
cm = o(g["col"]) < 0.01; print("full col normals on disc (first 2)", np.round(g["n"][cm][:2], 3), "pts", np.round(g["col"][cm][:2], 3)); print("split obj normals (first 2)", np.round(no[:2], 3), "pts", np.round(co[:2], 3))
print("room normals full (first)", np.round(g["n"][~cm][:1], 3), np.round(g["col"][~cm][:1], 3), " split", np.round(nr[:1], 3), np.round(cr[:1], 3))
print("sdf at room ES: full", np.round(room(g["Z"][~ins])[:2], 3), " split", np.round(room(Zr[:2]), 3))

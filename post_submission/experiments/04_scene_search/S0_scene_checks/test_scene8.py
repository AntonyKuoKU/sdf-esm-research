import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, numpy as np
sys.path.insert(0, "."); from scene import *
from objroom import Observations, solve
from fem_cache import get_fem_room
from geometry_sdf_proj import SDFGeometryProj
from corner_basis import corner_bases_from_sdf
import method_b_esm as b
which = sys.argv[1]
def bvp(sc_t, name, cfg, g):
    RD = dict(name=name, src=SRC, bbox=scene_bbox(sc_t), mesh=None); fem = get_fem_room(name, RD, cfg.k); sc = Scene(sc_t)
    obs = Observations(sc, sc_t, [fem], [cfg], 10, 0, snr_db=30.0)
    cfg_b = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True); est_b, _ = solve(g, cfg_b, obs.mics, obs.p_obs[0])
    return float(b.nmse_db(est_b(obs.pin)[obs.mask], obs.p_gt[0][obs.mask]))
if which == "box":
    sc_t = {"room": TRUE["room"], "objs": [TRUE["objs"][2]], "feats": []}; sc = Scene(sc_t)
    for es, col, dl, nt in [(1/8, 1/10, 0.15, 2), (1/16, 1/20, 0.08, 2), (1/16, 1/20, 0.08, 4), (1/8, 1/10, 0.15, 6), (1/12, 1/15, 0.10, 3)]:
        cfg = dataclasses.replace(scene_cfgs([500.0])[0], es_spacing_frac=es, col_spacing_frac=col, delta_frac=dl)
        geo = SDFGeometryProj(scene_sdf(sc_t), sc.bbox); lam = cfg.wavelength
        Z, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam); colp, n = geo.level_set(0.0, cfg.col_spacing_frac*lam)
        g = dict(Z=Z, col=colp, n=n, extra=corner_bases_from_sdf(geo, cfg.k, nt), geo=geo)
        print(f"box es 1/{1/es:.0f} col 1/{1/col:.0f} delta {dl} n_terms {nt}: BVP-only {bvp(sc_t, 'C_rect_box', cfg, g):6.1f} dB (n_es {len(Z)}, n_col {len(colp)})", flush=True)
    # rounded box (octagon-ish via polygon with chamfer) to test whether the corners are the problem
    cx, cy, hw, hh = TRUE["objs"][2][1]
else:
    sc_t = {"room": TRUE["room"], "objs": TRUE["objs"][:2], "feats": []}; sc = Scene(sc_t); cfg = scene_cfgs([500.0])[0]; lam = cfg.wavelength; d = cfg.delta_frac*lam
    room = scene_sdf({"room": sc_t["room"], "objs": [], "feats": []}); gr = SDFGeometryProj(room, sc.bbox)
    Zr, _ = gr.level_set(d, cfg.es_spacing_frac*lam); cr, nr = gr.level_set(0.0, cfg.col_spacing_frac*lam)
    for dfr, sfr, cfr in [(0.35, 0.8, 0.5), (0.35, 0.6, 0.4), (0.45, 0.8, 0.5), (0.25, 0.8, 0.5), (0.35, 1.0, 0.6)]:
        Zs, cs, ns = [Zr], [cr], [nr]
        for k, p in sc_t["objs"]:
            o = obj_sdf(k, p); rin = p[2]; do = min(d, dfr*rin); go = SDFGeometryProj(lambda q, o=o: -o(q), sc.bbox)
            Zo, _ = go.level_set(-do, min(cfg.es_spacing_frac*lam, sfr*do)); co, no = go.level_set(0.0, min(cfg.col_spacing_frac*lam, cfr*do)); Zs.append(Zo); cs.append(co); ns.append(no)
            print(f"   {k} r {p[2]}: delta {do:.3f} n_es {len(Zo)} n_col {len(co)}")
        g = dict(Z=np.vstack(Zs), col=np.vstack(cs), n=np.vstack(ns), extra=None, geo=None)
        print(f"2disc split d_frac {dfr} es {sfr}*delta col {cfr}*delta: BVP-only {bvp(sc_t, 'E_rect_2disc', cfg, g):6.1f} dB (n_es {len(g['Z'])}, n_col {len(g['col'])})", flush=True)

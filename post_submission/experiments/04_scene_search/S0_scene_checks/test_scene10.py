# rounded box: truth and model both use a box with filleted corners (radius rf); no wedge basis needed
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, numpy as np
from scene import *
from objroom import Observations, solve
from fem_cache import get_fem_room
from geometry_sdf_proj import SDFGeometryProj
from corner_basis import corner_bases_from_sdf
import method_b_esm as b
def rbox_sdf(cx, cy, hw, hh, rf):
    def f(q):
        q = np.atleast_2d(q); d = np.abs(q - [cx, cy]) - [hw - rf, hh - rf]
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(np.maximum(d[:, 0], d[:, 1]), 0) - rf
    return f
def rbox_outline(cx, cy, hw, hh, rf, n_arc=12):
    pts = []
    for sx, sy, a0 in ((1, -1, -np.pi/2), (1, 1, 0), (-1, 1, np.pi/2), (-1, -1, np.pi)):
        c = np.array([cx + sx*(hw - rf), cy + sy*(hh - rf)]); th = a0 + np.linspace(0, np.pi/2, n_arc)
        pts.append(c + rf*np.stack([np.cos(th), np.sin(th)], 1))
    return np.vstack(pts)
cx, cy, hw, hh = TRUE["objs"][2][1]; room = TRUE["room"]
for rf in (0.05, 0.10):
    name = f"C_rect_rbox{int(rf*100)}"; outline = room_outline(room, []); hole = rbox_outline(cx, cy, hw, hh, rf)
    RD = dict(name=name, src=SRC, bbox=scene_bbox({"room": room}), mesh=lambda h, o=outline, hh_=hole: gmsh_polyline_mesh(o, h, holes=[hh_]))
    sdf = lambda q, rb=rbox_sdf(cx, cy, hw, hh, rf): np.maximum(sdf_box(np.atleast_2d(q), *room), -rb(q))
    class R:  # minimal room adapter
        bbox = scene_bbox({"room": room}, 0.6); src = SRC
        def sdf(self, p): return sdf
    for f in (500.0,):
        cfg = scene_cfgs([f])[0]; fem = get_fem_room(name, RD, cfg.k); obs = Observations(R(), None, [fem], [cfg], 10, 0, snr_db=30.0)
        geo = SDFGeometryProj(sdf, R.bbox); lam = cfg.wavelength
        for es, col, dl in [(1/8, 1/10, 0.15), (1/12, 1/15, 0.10)]:
            c2 = dataclasses.replace(cfg, es_spacing_frac=min(es, 0.10/lam), col_spacing_frac=min(col, 0.08/lam), delta_frac=min(dl, 0.12/lam))
            Z, _ = geo.level_set(c2.delta_frac*lam, c2.es_spacing_frac*lam); colp, n = geo.level_set(0.0, c2.col_spacing_frac*lam)
            ex = corner_bases_from_sdf(geo, c2.k, 2); g = dict(Z=Z, col=colp, n=n, extra=ex, geo=geo)
            cfg_b = dataclasses.replace(c2, use_obs_rows=False, known_strength=True); est_b, _ = solve(g, cfg_b, obs.mics, obs.p_obs[0])
            est, _ = solve(g, c2, obs.mics, obs.p_obs[0])
            print(f"rounded box rf {rf} f {f:.0f} es 1/{1/es:.0f} col 1/{1/col:.0f} delta {dl}: BVP-only {float(b.nmse_db(est_b(obs.pin)[obs.mask], obs.p_gt[0][obs.mask])):6.1f} dB  estimation {float(b.nmse_db(est(obs.pin)[obs.mask], obs.p_gt[0][obs.mask])):6.1f} dB  (n_es {len(Z)}, n_col {len(colp)}, wedges {0 if ex is None else len(ex.parts)})", flush=True)

# =============================================================================
# S1: realistic mixed scene — RECTANGULAR room (4 wall positions unknown) + several OBJECTS
#     (discs / axis-aligned boxes, number and parameters unknown) + WALL FEATURES (smooth bumps
#     or dents on any wall, number and parameters unknown).  All low-dimensional parameters.
#   phi(x) = max( phi_room+features(x),  -phi_obj_1(x), ..., -phi_obj_n(x) )
#   Scene parameters are a dict:
#     {"room": [xl, yb, xr, yt],
#      "objs": [["disc", [cx, cy, r]], ["box", [cx, cy, hw, hh]], ...],
#      "feats": [[wall, [t0, a, W]], ...]}   wall in {"b","r","t","l"}, t0 = coordinate along the wall,
#                                            a > 0 bump INTO the room, a < 0 dent, W half-width
# =============================================================================
import sys, json, copy
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for d in ("esm_core", "verify_proj", "neural_sdf", "inverse"):
    sys.path.insert(0, str(ROOT/d))
from geometry_sdf import sdf_box
from rooms_hybrid import PolygonSDF, bump_profile, gmsh_polyline_mesh
from objroom import disc_sdf

# ---------------------------------------------------------------- truth
RF = 0.10          # fillet radius of "rbox" objects (sharp box corners are not resolvable by the ESM at this scale; see README S1)
TRUE = {"room": [0.0, 0.0, 5.0, 4.0],
        "objs": [["disc", [3.6, 2.9, 0.30]], ["disc", [1.4, 3.0, 0.22]], ["rbox", [3.3, 0.9, 0.35, 0.25]]],
        "feats": [["b", [2.0, 0.08, 0.35]], ["t", [3.9, -0.06, 0.30]]]}
SRC = (1.1, 1.4)
NAME = "scene1"


def room_outline(room, feats, ds=0.01):
    """CCW outline of the rectangle with bump/dent profiles inserted (into the room for a > 0)."""
    xl, yb, xr, yt = room
    walls = {"b": ((xl, yb), (xr, yb), (0, 1)), "r": ((xr, yb), (xr, yt), (-1, 0)),
             "t": ((xr, yt), (xl, yt), (0, -1)), "l": ((xl, yt), (xl, yb), (1, 0))}
    out = []
    for w in "brtl":
        A, B, nin = walls[w]; A, B, nin = np.array(A), np.array(B), np.array(nin, float)
        L = np.linalg.norm(B - A); tdir = (B - A)/L
        n = max(2, int(np.ceil(L/ds))); s = np.linspace(0, L, n, endpoint=False)
        off = np.zeros_like(s)
        for ww, (t0, a, W) in feats:
            if ww != w: continue
            # coordinate along the wall measured in the global axis (x for b/t, y for l/r)
            coord = A[0] + s*tdir[0] if w in "bt" else A[1] + s*tdir[1]
            off += bump_profile((coord - t0)/W, a)
        out.append(A[None] + s[:, None]*tdir[None] + off[:, None]*nin[None])
    return np.vstack(out)


def obj_sdf(kind, p):
    if kind == "disc": return disc_sdf(p[:2], p[2])
    if kind == "box":
        cx, cy, hw, hh = p; return lambda q: sdf_box(np.atleast_2d(q), cx - hw, cy - hh, cx + hw, cy + hh)
    if kind == "rbox":                                    # axis-aligned box with filleted corners (radius RF), exact SDF
        cx, cy, hw, hh = p; rf = min(RF, hw, hh)
        def f(q):
            q = np.atleast_2d(q); d = np.abs(q - [cx, cy]) - [hw - rf, hh - rf]
            return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(np.maximum(d[:, 0], d[:, 1]), 0) - rf
        return f
    raise ValueError(kind)


def obj_outline(kind, p, n=120):
    if kind == "disc":
        th = np.linspace(0, 2*np.pi, n, endpoint=False); return np.stack([p[0] + p[2]*np.cos(th), p[1] + p[2]*np.sin(th)], 1)
    cx, cy, hw, hh = p
    if kind == "box": return np.array([[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]])
    rf = min(RF, hw, hh); pts = []
    for sx, sy, a0 in ((1, -1, -np.pi/2), (1, 1, 0), (-1, 1, np.pi/2), (-1, -1, np.pi)):
        c = np.array([cx + sx*(hw - rf), cy + sy*(hh - rf)]); th = a0 + np.linspace(0, np.pi/2, 12)
        pts.append(c + rf*np.stack([np.cos(th), np.sin(th)], 1))
    return np.vstack(pts)


def scene_sdf(sc):
    """numpy SDF of the room domain (negative inside the air)."""
    feats = sc.get("feats", []); room = sc["room"]
    if feats: base = PolygonSDF(room_outline(room, feats), ds=0.01)
    else:     base = lambda q: sdf_box(np.atleast_2d(q), *room)
    objs = [obj_sdf(k, p) for k, p in sc.get("objs", [])]
    if not objs: return base
    return lambda q: np.maximum(base(q), -np.min([o(q) for o in objs], axis=0))


def scene_bbox(sc, pad=0.0):
    xl, yb, xr, yt = sc["room"]; return (xl - pad, yb - pad, xr + pad, yt + pad)


class Scene:
    """Adapter with the ObjectRoom interface used by objroom.Observations / ForwardCache:
    .sdf(params) with params = scene dict (or None -> `base` scene), .bbox, .src, .geometry(params, cfg)."""
    def __init__(self, base, src=SRC, bbox=None):
        self.base, self.src = base, src; self.bbox = bbox or scene_bbox(base, 0.6)
    def sdf(self, params):
        return scene_sdf(self.base if params is None else params)
    def geometry(self, params, cfg):
        """Collocation / ES data for one frequency.  Object-adaptive discretisation: the room loop (walls +
        features) uses the cfg spacings; each object gets its own offset delta_obj = min(delta, 0.35 r_in,
        0.5 RF for filleted boxes) and proportionally finer spacings, so that the offset loop inside a
        20-40 cm object neither vanishes nor degenerates to sharp corners (see README S1)."""
        from geometry_sdf_proj import SDFGeometryProj
        sc = self.base if params is None else params
        lam = cfg.wavelength; d = cfg.delta_frac*lam; es = cfg.es_spacing_frac*lam; cs = cfg.col_spacing_frac*lam
        rk = (key_of({"room": sc["room"], "objs": [], "feats": sc.get("feats", [])}), round(cfg.f, 3))
        if not hasattr(self, "_room_cache"): self._room_cache = {}
        if rk not in self._room_cache:                                  # room + features loops depend only on (room, feats, f)
            room = scene_sdf({"room": sc["room"], "objs": [], "feats": sc.get("feats", [])}); gr = SDFGeometryProj(room, self.bbox)
            Z, _ = gr.level_set(d, es); col, n = gr.level_set(0.0, cs); self._room_cache[rk] = (Z, col, n)
            if len(self._room_cache) > 64: self._room_cache.pop(next(iter(self._room_cache)))
        Z, col, n = self._room_cache[rk]; Zs, cols, ns = [Z], [col], [n]
        for k, p in sc.get("objs", []):
            o = obj_sdf(k, p); rin = p[2] if k == "disc" else min(p[2], p[3])
            do = min(d, 0.35*rin, 0.5*RF if k == "rbox" else d)
            if do < 0.01: continue                                     # degenerate object: no sources
            go = SDFGeometryProj(lambda q, o=o: -o(q), self.bbox)      # air side negative; +do level lies INSIDE the object
            Zo, _ = go.level_set(do, min(es, 0.8*do)); co, no = go.level_set(0.0, min(cs, 0.5*do))
            Zs.append(Zo); cols.append(co); ns.append(no)
        full = None                                                   # SDFGeometryProj of the full scene is not needed by the solver
        # no wedge bases: the rectangle has only convex corners, objects are discs / filleted boxes, features are smooth
        return dict(Z=np.vstack(Zs), col=np.vstack(cols), n=np.vstack(ns), extra=None, geo=full)


def key_of(sc):
    """hashable key for ForwardCache (rounded to 0.1 mm)"""
    r = lambda v: [round(float(x), 4) for x in v]
    return json.dumps({"room": r(sc["room"]), "objs": [[k, r(p)] for k, p in sc.get("objs", [])], "feats": [[w, r(p)] for w, p in sc.get("feats", [])]}, sort_keys=True)


class SceneCache:
    """LRU cache of geometries keyed by (scene params, frequency); the heavy SDFGeometryProj object is dropped."""
    def __init__(self, scene, maxsize=96):
        from collections import OrderedDict
        self.scene, self.cache, self.maxsize = scene, OrderedDict(), maxsize
    def get(self, params, cfg):
        k = (key_of(self.scene.base if params is None else params), round(cfg.f, 3))
        if k in self.cache: self.cache.move_to_end(k); return self.cache[k]
        g = self.scene.geometry(params, cfg); g = dict(Z=g["Z"], col=g["col"], n=g["n"], extra=None)
        self.cache[k] = g
        if len(self.cache) > self.maxsize: self.cache.popitem(last=False)
        return g


def true_room_dict():
    outline = room_outline(TRUE["room"], TRUE["feats"]); holes = [obj_outline(k, p) for k, p in TRUE["objs"]]
    return dict(name=NAME, src=SRC, bbox=scene_bbox(TRUE), outline=outline, holes=holes,
                mesh=lambda h: gmsh_polyline_mesh(outline, h, holes=holes))


def rough_init(err=(-0.15, 0.20, 0.40, 0.30)):
    """rough room dims only (no objects, no features): walls off by 15-40 cm"""
    return {"room": [TRUE["room"][i] + err[i] for i in range(4)], "objs": [], "feats": []}


def describe(sc):
    s = "room " + str([round(v, 3) for v in sc["room"]])
    for k, p in sc.get("objs", []): s += f" | {k} {[round(v, 3) for v in p]}"
    for w, p in sc.get("feats", []): s += f" | feat {w} {[round(v, 3) for v in p]}"
    return s


def scene_cfgs(freqs, M=10, src=SRC, es_cap=0.08, col_cap=0.064, delta_cap=0.10):
    """ESM discretisation for scenes with SMALL objects: finer than the paper default (lambda/4, lambda/5,
    delta lambda/4), and capped in metres so that the offset loop inside a 20-30 cm object does not vanish
    at low frequency.  delta = min(0.10 lambda, 10 cm); ES spacing = min(lambda/12, 8 cm); col = min(lambda/15, 6.4 cm)."""
    import dataclasses
    from objroom import make_cfgs
    out = []
    for c in make_cfgs(freqs, src=src, M=M):
        lam = c.wavelength
        out.append(dataclasses.replace(c, delta_frac=min(0.10, delta_cap/lam), es_spacing_frac=min(1/12, es_cap/lam), col_spacing_frac=min(1/15, col_cap/lam)))
    return out

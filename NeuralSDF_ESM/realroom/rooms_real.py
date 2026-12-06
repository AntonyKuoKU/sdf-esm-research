# =============================================================================
# "Realistic" reference rooms for the geometry-tolerance study (roadmap v2, Nov 2026).
# Each room = base shape (rect 5x4 / L 4x6-2x3 / ellipse 1.5:1, area ~20 m^2)
#   + wall wobble: smooth random normal displacement, amplitude +-1 cm, correlation ~30 cm, zero at corners
#   + 2 rigid objects (disc r=0.30, filleted box 0.35x0.25) inside the room
#   + per-wall specific admittance beta (complex, frequency independent), objects rigid.
# The FEM of this room is the "truth"; the ESM models will use deliberately coarse geometry (see run_*).
# Room dict: name, label, outline (dense CCW, 1 cm), wall_id (per outline point), holes, sdf(), bbox, src,
#            mesh(h), beta_imp(pts) (callable), fem_tag, chk_pt, base (polygon or ellipse params), betas, objs.
# =============================================================================
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]
for d in ("esm_core", "verify_proj", "neural_sdf", "inverse"): sys.path.insert(0, str(ROOT/d))
from rooms_hybrid import PolygonSDF, gmsh_polyline_mesh
from scene import obj_sdf, obj_outline

WOBBLE_AMP = 0.01     # m, max |displacement|
WOBBLE_CORR = 0.30    # m, shortest wavelength in the profile
DS = 0.01             # outline chord
# typical specific admittances (rho c / Z): concrete ~0.01, plaster ~0.03 (+ reactive part), wood ~0.02, absorber ~0.1
BETA_SET = [0.01 + 0.0j, 0.03 + 0.03j, 0.10 + 0.05j, 0.02 + 0.01j, 0.05 + 0.0j, 0.015 + 0.02j]


def _profile(L, rng, amp=WOBBLE_AMP, corr=WOBBLE_CORR, ds=DS, periodic=False):
    """smooth random profile on [0, L): sine series (zero at both ends) or Fourier series (periodic);
    modes with wavelength >= corr, 1/m spectrum, scaled to max |f| = amp"""
    s = np.arange(0, L, ds); M = max(2, int(2*L/corr)); f = np.zeros_like(s)
    for m in range(1, M + 1):
        if periodic: f += rng.standard_normal()/m*np.sin(2*np.pi*m*s/L) + rng.standard_normal()/m*np.cos(2*np.pi*m*s/L)
        else: f += rng.standard_normal()/m*np.sin(np.pi*m*s/L)
    return s, amp*f/np.abs(f).max()


def _offset_polygon(V, offs):
    """move edge i of a CCW polygon OUTWARD by offs[i] (negative = inward); new vertices = intersections of adjacent offset lines"""
    V = np.asarray(V, float); n = len(V); out = []
    e = np.roll(V, -1, axis=0) - V; nin = np.stack([-e[:, 1], e[:, 0]], 1); nin /= np.linalg.norm(nin, axis=1)[:, None]
    for i in range(n):
        a1 = V[i - 1] - offs[i - 1]*nin[i - 1]; d1 = e[i - 1]; a2 = V[i] - offs[i]*nin[i]; d2 = e[i]
        lam = np.linalg.solve(np.array([d1, -d2]).T, a2 - a1); out.append(a1 + lam[0]*d1)
    return np.array(out)


def _wobbled_polygon(V, rng, amp):
    """CCW polygon -> dense outline displaced along the inward normal by a per-wall profile (zero at corners)"""
    V = np.asarray(V, float); n = len(V); pts, wid = [], []
    for i in range(n):
        a, b_ = V[i], V[(i + 1) % n]; L = np.linalg.norm(b_ - a); e = (b_ - a)/L; nin = np.array([-e[1], e[0]])   # left normal = inward (CCW)
        s, f = _profile(L, rng, amp) if amp > 0 else (np.arange(0, L, DS), np.zeros(int(np.ceil(L/DS))))
        pts.append(a + s[:, None]*e + f[:, None]*nin); wid.append(np.full(len(s), i))
    return np.vstack(pts), np.concatenate(wid)


def _wobbled_ellipse(c, a, b_, rng, amp, n_sector=4):
    th = np.arange(0, 2*np.pi, DS/a); base = np.stack([a*np.cos(th), b_*np.sin(th)], 1)
    nrm = np.stack([np.cos(th)/a, np.sin(th)/b_], 1); nrm /= np.linalg.norm(nrm, axis=1)[:, None]      # outward normal of the ellipse
    L = len(th)*DS
    if amp > 0:
        s_, f_ = _profile(L, rng, amp, periodic=True); f = np.interp(np.linspace(0, L, len(th), endpoint=False), s_, f_)
    else: f = np.zeros(len(th))
    pts = c + base - f[:, None]*nrm; wid = (th/(2*np.pi)*n_sector).astype(int) % n_sector
    return pts, wid


def _make(name, label, outline, wall_id, betas, objs, src, seed_desc, fem_tag):
    outline = np.asarray(outline, float); holes = [obj_outline(k, p) for k, p in objs]
    base = PolygonSDF(outline, ds=DS); osdf = [obj_sdf(k, p) for k, p in objs]
    def sdf(q):
        q = np.atleast_2d(q); v = base(q)
        return np.maximum(v, -np.min([o(q) for o in osdf], axis=0)) if osdf else v
    tree = cKDTree(outline); bwall = np.array([betas[i] for i in wall_id])
    def beta_imp(pts):
        pts = np.atleast_2d(pts); dw, iw = tree.query(pts); out = bwall[iw].astype(complex)
        if osdf:
            do = np.min([np.abs(o(pts)) for o in osdf], axis=0); out[do < dw] = 0.0              # objects rigid
        return out
    lo = outline.min(0) - 0.05; hi = outline.max(0) + 0.05
    assert sdf(np.array([src]))[0] < -0.45, f"{name}: source too close to a wall/object ({sdf(np.array([src]))[0]:.2f} m)"
    return dict(name=name, label=label, outline=outline, wall_id=wall_id, holes=holes, sdf=lambda: sdf, bbox=(lo[0], lo[1], hi[0], hi[1]), src=tuple(src),
                mesh=lambda h: gmsh_polyline_mesh(outline, h, holes=holes), beta_imp=beta_imp, fem_tag=fem_tag, chk_pt=(src[0] + 0.2, src[1] + 0.1),
                betas=list(betas), objs=objs, holes_sdf=osdf, desc=seed_desc, corners=[], true_corners=[])


def make_rect(seed=0, amp=WOBBLE_AMP, objs=True, betas=True, shift=0.0, beta_override=None, objs_override=None, tag_extra=""):
    rng = np.random.default_rng(seed); V = [[0, 0], [5, 0], [5, 4], [0, 4]]
    if shift: V = _offset_polygon(V, shift*np.array([1, -1, 1, -1]))
    out, wid = _wobbled_polygon(V, rng, amp)
    ob = [["disc", [3.6, 2.9, 0.30]], ["rbox", [3.3, 0.9, 0.35, 0.25]]] if objs else []
    if objs_override is not None: ob = objs_override
    bt = BETA_SET[:4] if betas else [0.0]*4
    if beta_override is not None: bt = [beta_override]*4
    r = _make("real_rect", "矩形 5×4（壁の起伏 ±1 cm，物体 2，壁ごとの反射率）", out, wid, bt, ob, (1.1, 1.4), f"seed {seed}", f"_rb{int(betas)}o{int(objs)}w{int(1e3*amp)}s{seed}{tag_extra}")
    r["base"] = dict(kind="poly", verts=V); return r


def make_lroom(seed=0, amp=WOBBLE_AMP, objs=True, betas=True, shift=0.0, beta_override=None):
    rng = np.random.default_rng(seed + 10); V = [[0, 0], [4, 0], [4, 3], [2, 3], [2, 6], [0, 6]]
    if shift: V = _offset_polygon(V, shift*np.array([1, -1, 1, -1, 1, -1]))
    out, wid = _wobbled_polygon(V, rng, amp)
    ob = [["disc", [1.0, 4.6, 0.30]], ["rbox", [2.9, 1.1, 0.35, 0.25]]] if objs else []
    bt = BETA_SET[:6] if betas else [0.0]*6
    if beta_override is not None: bt = [beta_override]*6
    r = _make("real_lroom", "L 形 4×6−2×3（同上）", out, wid, bt, ob, (1.3, 2.1), f"seed {seed}", f"_rb{int(betas)}o{int(objs)}w{int(1e3*amp)}s{seed}")
    r["base"] = dict(kind="poly", verts=np.asarray(V).tolist()); r["true_corners"] = [((float(V[3][0]), float(V[3][1])), 270.0)]; return r


def make_ellipse(seed=0, amp=WOBBLE_AMP, objs=True, betas=True, area=20.0, ratio=1.5, shift=0.0, beta_override=None):
    rng = np.random.default_rng(seed + 20); b_ = np.sqrt(area/(np.pi*ratio)); a = ratio*b_; c = np.array([a + 0.1, b_ + 0.1])
    out, wid = _wobbled_ellipse(c, a + shift, b_ - shift, rng, amp)
    ob = [["disc", [c[0] + 1.3, c[1] + 0.6, 0.30]], ["rbox", [c[0] + 0.2, c[1] - 1.1, 0.35, 0.25]]] if objs else []
    bt = BETA_SET[:4] if betas else [0.0]*4
    if beta_override is not None: bt = [beta_override]*4
    r = _make("real_ellipse", "楕円 1.5:1（同上，壁は 4 区間）", out, wid, bt, ob, tuple(c + (-0.7, -0.4)), f"seed {seed}", f"_rb{int(betas)}o{int(objs)}w{int(1e3*amp)}s{seed}")
    r["base"] = dict(kind="ellipse", c=c.tolist(), a=float(a), b=float(b_)); return r


REAL = {"rect": make_rect, "lroom": make_lroom, "ellipse": make_ellipse}
ORDER = ["rect", "lroom", "ellipse"]

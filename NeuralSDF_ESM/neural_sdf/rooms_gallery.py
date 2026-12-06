# =============================================================================
# Empty-room shape gallery (advisor 2026-11-04: drop the interior objects, try many room shapes).
# Every room: area ~ 20 m^2 (comparable with the 5 x 4 m scene), CCW dense outline (5 mm chords),
# exact signed distance (PolygonSDF), gmsh FEM mesh, a source well inside, and the list of
# (corner position, interior angle in degrees) for the table.  No objects, no wall features.
# =============================================================================
import numpy as np
from rooms_hybrid import PolygonSDF, gmsh_polyline_mesh

AREA = 20.0


def _close_dense(v, ds=0.005):
    """densify a CCW polygon (vertices only) to <= ds chords; returns open polyline (last != first)"""
    v = np.asarray(v, float); out = []
    for a, b in zip(v, np.roll(v, -1, axis=0)):
        n = max(int(np.ceil(np.linalg.norm(b - a)/ds)), 1)
        out.append(a + (b - a)[None]*np.arange(n)[:, None]/n)
    return np.vstack(out)


def _interior_angles(v):
    """interior angle (deg) at each vertex of a CCW simple polygon (>180 = re-entrant)"""
    v = np.asarray(v, float); a = np.roll(v, 1, axis=0) - v; b = np.roll(v, -1, axis=0) - v
    cr = b[:, 0]*a[:, 1] - b[:, 1]*a[:, 0]; ang = np.degrees(np.arctan2(cr, np.sum(a*b, 1))) % 360.0   # CCW: turn from b to a
    return ang


def _polygon_area(v):
    v = np.asarray(v, float); x, y = v[:, 0], v[:, 1]
    return 0.5*abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _room(name, verts, src, ds=0.005, corners="auto", smooth=False, label=""):
    verts = np.asarray(verts, float)
    x, y = verts[:, 0], verts[:, 1]
    if 0.5*(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) < 0: verts = verts[::-1]
    outline = _close_dense(verts, ds) if not smooth else verts
    sdf = PolygonSDF(outline)
    lo = outline.min(0) - 0.05; hi = outline.max(0) + 0.05
    if corners == "auto" and not smooth:
        ang = _interior_angles(verts); corners = [((float(p[0]), float(p[1])), float(a)) for p, a in zip(verts, ang)]
    elif smooth: corners = []
    assert sdf(np.array([src]))[0] < -0.45, f"{name}: source too close to the wall ({sdf(np.array([src]))[0]:.2f} m)"
    return dict(name=name, label=label or name, outline=outline, sdf=lambda: PolygonSDF(outline), bbox=(lo[0], lo[1], hi[0], hi[1]), src=tuple(src),
                mesh=lambda h: gmsh_polyline_mesh(outline, h), corners=corners, area=float(_polygon_area(outline)), holes=[], true_corners=[],
                chk_pt=(float(src[0]) + 0.2, float(src[1]) + 0.1))


# --- smooth group -------------------------------------------------------------------------
def make_circle(area=AREA, ds=0.005):
    R = np.sqrt(area/np.pi); c = np.array([R + 0.1, R + 0.1])
    th = np.arange(0, 2*np.pi, ds/R); v = c + R*np.stack([np.cos(th), np.sin(th)], 1)
    return _room("circle", v, c + (-0.6, -0.4), smooth=True, label="円")


def make_ellipse(area=AREA, ratio=1.5, ds=0.005):
    b_ = np.sqrt(area/(np.pi*ratio)); a = ratio*b_; c = np.array([a + 0.1, b_ + 0.1])
    th = np.arange(0, 2*np.pi, ds/a); v = c + np.stack([a*np.cos(th), b_*np.sin(th)], 1)
    return _room("ellipse", v, c + (-0.7, -0.4), smooth=True, label="楕円 1.5:1")


def make_rounded_rect(Lx=5.0, Ly=4.0, R=0.5, ds=0.005):
    cs = [(Lx - R, R, -np.pi/2), (Lx - R, Ly - R, 0.0), (R, Ly - R, np.pi/2), (R, R, np.pi)]
    pts = []
    for cx, cy, t0 in cs:
        th = np.linspace(t0, t0 + np.pi/2, max(int(np.ceil((np.pi/2)*R/ds)), 2), endpoint=False)
        pts.append(np.stack([cx + R*np.cos(th), cy + R*np.sin(th)], 1))
    v = np.vstack(pts); v = v[np.r_[True, np.linalg.norm(np.diff(v, axis=0), axis=1) > 1e-9]]
    v = _close_dense(v, ds)
    return _room("rounded_rect", v, (1.1, 1.4), smooth=True, label="角丸矩形 R50")


# --- convex polygons ----------------------------------------------------------------------
def make_rect(Lx=5.0, Ly=4.0):
    return _room("rect", [[0, 0], [Lx, 0], [Lx, Ly], [0, Ly]], (1.1, 1.4), label="矩形 5×4（90°）")


def make_triangle(area=AREA):
    s = np.sqrt(4*area/np.sqrt(3)); h = s*np.sqrt(3)/2
    v = [[0, 0], [s, 0], [s/2, h]]; c = np.array([s/2, h/3])
    return _room("triangle", v, c + (-0.6, -0.3), label="正三角形（60°）")


def make_hexagon(area=AREA):
    s = np.sqrt(2*area/(3*np.sqrt(3))); c = np.array([s + 0.1, s*np.sqrt(3)/2 + 0.1])
    th = np.arange(6)*np.pi/3; v = c + s*np.stack([np.cos(th), np.sin(th)], 1)
    return _room("hexagon", v, c + (-0.7, -0.4), label="正六角形（120°）")


# --- re-entrant group ---------------------------------------------------------------------
def make_lroom(Lx=4.0, Ly=6.0, cx=2.0, cy=3.0):
    r = _room("lroom", [[0, 0], [Lx, 0], [Lx, cy], [cx, cy], [cx, Ly], [0, Ly]], (1.3, 2.1), label="L 形（270°）")
    r["true_corners"] = [((cx, cy), 270.0)]; return r


def make_cross(L=6.0, w=2.0):
    a = (L - w)/2  # arm length
    v = [[a, 0], [a + w, 0], [a + w, a], [L, a], [L, a + w], [a + w, a + w], [a + w, L], [a, L], [a, a + w], [0, a + w], [0, a], [a, a]]
    r = _room("cross", v, (L/2 - 0.5, L/2 - 0.3), label="十字（270° × 4）")
    r["true_corners"] = [((float(p[0]), float(p[1])), 270.0) for p in [[a + w, a], [a + w, a + w], [a, a + w], [a, a]]]; return r


def make_star(area=AREA, n=5, ratio=0.5, tag=None):
    """regular n-pointed star, inner/outer radius ratio; area = n * Ro * Ri * sin(pi/n)"""
    Ro = np.sqrt(area/(n*ratio*np.sin(np.pi/n))); Ri = ratio*Ro; c = np.array([Ro + 0.1, Ro + 0.1])
    th = np.pi/2 + np.arange(2*n)*np.pi/n; rr = np.where(np.arange(2*n) % 2 == 0, Ro, Ri)
    v = c + np.stack([rr*np.cos(th), rr*np.sin(th)], 1)
    r = _room(tag or f"star{n}_r{ratio}", v, c + (0.0, -0.3), label=f"{n} 角星 Ri/Ro={ratio}")
    ang = _interior_angles(v); r["true_corners"] = [((float(p[0]), float(p[1])), float(a)) for p, a in zip(v, ang) if a > 180]; return r


GALLERY = {"circle": make_circle, "ellipse": make_ellipse, "rounded_rect": make_rounded_rect,
           "rect": make_rect, "triangle": make_triangle, "hexagon": make_hexagon,
           "lroom": make_lroom, "cross": make_cross, "star5_r0.5": lambda: make_star(ratio=0.5), "star5_r0.6": lambda: make_star(ratio=0.6)}
ORDER = list(GALLERY)

if __name__ == "__main__":
    for k in ORDER:
        R = GALLERY[k](); ang = sorted({round(a, 1) for _, a in R["corners"]})
        print(f"{k:14s} area {R['area']:5.2f}  bbox {tuple(round(x, 2) for x in R['bbox'])}  src {R['src']}  sdf(src) {R['sdf']()(np.array([R['src']]))[0]:.2f}  angles {ang}  n_out {len(R['outline'])}")

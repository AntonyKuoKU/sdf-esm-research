# =============================================================================
# Generic SDF geometry layer for Method B (and A): everything Method B needs
# from the room geometry is derived from a signed-distance callable alone.
#   * boundary points        = zero level set  {phi = 0}   (marching squares)
#   * equivalent sources     = offset level set {phi = +delta}
#   * outward normals        = grad(phi)/|grad(phi)|   (finite differences)
#   * interior tests, mics, evaluation grid = sign of phi
# Works for analytic SDFs (shoebox, disk, L-room, union/difference via
# min/max) and, unchanged, for a learned SDF (Phase C).
# =============================================================================
import numpy as np
from contourpy import contour_generator


def sdf_box(pts, x0, y0, x1, y1):
    """Exact SDF of an axis-aligned box (negative inside)."""
    x, y = pts[:, 0], pts[:, 1]
    c = np.array([(x0+x1)/2, (y0+y1)/2]); h = np.array([(x1-x0)/2, (y1-y0)/2])
    q = np.abs(pts - c) - h
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.maximum(q[:, 0], q[:, 1]), 0.0)
    return outside + inside


def sdf_union(*sdfs):
    return lambda pts: np.min([s(pts) for s in sdfs], axis=0)


def sdf_difference(a, b):
    return lambda pts: np.maximum(a(pts), -b(pts))


def sdf_shoebox(Lx, Ly):
    return lambda pts: sdf_box(pts, 0.0, 0.0, Lx, Ly)


def sdf_lroom(Lx, Ly, cx, cy):
    """L-shaped room: [0,Lx]x[0,Ly] with the corner {x>cx, y>cy} removed."""
    return sdf_union(lambda p: sdf_box(p, 0.0, 0.0, Lx, cy),
                     lambda p: sdf_box(p, 0.0, 0.0, cx, Ly))


class SDFGeometry:
    def __init__(self, sdf, bbox, grid_h=0.005, margin=0.5):
        """sdf: callable (N,2)->(N,); bbox=(x0,y0,x1,y1) enclosing the room;
        grid_h: marching-squares grid step; margin: extra room around bbox."""
        self.sdf, self.bbox, self.grid_h, self.margin = sdf, bbox, grid_h, margin

    # --- differential geometry from the SDF only ---------------------------
    def grad(self, pts, eps=1e-5):
        g = np.empty_like(pts)
        for d in range(2):
            e = np.zeros(2); e[d] = eps
            g[:, d] = (self.sdf(pts + e) - self.sdf(pts - e)) / (2*eps)
        return g

    def normals(self, pts):
        g = self.grad(pts)
        return g / np.linalg.norm(g, axis=1, keepdims=True)

    # --- level sets ----------------------------------------------------------
    def level_set(self, level, spacing, stagger=0.0):
        """Points on {phi = level}, ~uniformly spaced along the curve(s), plus
        outward normals. stagger in [0,1): shift by a fraction of `spacing`."""
        x0, y0, x1, y1 = self.bbox
        m = self.margin + max(level, 0.0)
        xs = np.arange(x0 - m, x1 + m + self.grid_h, self.grid_h)
        ys = np.arange(y0 - m, y1 + m + self.grid_h, self.grid_h)
        X, Y = np.meshgrid(xs, ys)
        Z = self.sdf(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
        lines = contour_generator(X, Y, Z).lines(level)
        P = []
        for ln in lines:
            ln = np.asarray(ln)
            if np.linalg.norm(ln[0] - ln[-1]) > 1e-9:            # close open loops
                ln = np.vstack([ln, ln[:1]])
            seg = np.linalg.norm(np.diff(ln, axis=0), axis=1)
            s = np.concatenate([[0.0], np.cumsum(seg)])
            n = max(int(np.floor(s[-1] / spacing)), 1)
            t = ((np.arange(n) + 0.5 + stagger) % n) / n * s[-1]
            P.append(np.stack([np.interp(t, s, ln[:, 0]), np.interp(t, s, ln[:, 1])], 1))
        P = np.concatenate(P)
        return P, self.normals(P)

    # --- interior ------------------------------------------------------------
    def inside(self, pts, margin=0.0):
        return self.sdf(pts) < -margin

    def sample_interior(self, n, rng, margin=0.0, avoid=None, avoid_r=0.0):
        x0, y0, x1, y1 = self.bbox
        out = []
        while len(out) < n:
            p = np.array([x0, y0]) + rng.random(2) * np.array([x1 - x0, y1 - y0])
            if self.sdf(p[None])[0] < -margin and \
               (avoid is None or np.linalg.norm(p - avoid) > avoid_r):
                out.append(p)
        return np.array(out)

    def eval_grid(self, h):
        x0, y0, x1, y1 = self.bbox
        xs = np.arange(x0 + h/2, x1, h); ys = np.arange(y0 + h/2, y1, h)
        X, Y = np.meshgrid(xs, ys)
        pts = np.stack([X.ravel(), Y.ravel()], 1)
        return pts, X.shape, self.inside(pts, margin=1e-9)


# ---------------------------------------------------------------------------
# Corner detection from the SDF alone (turning angle of the zero level set)
# ---------------------------------------------------------------------------
def _oriented_loops(geo, level=0.0):
    """Closed polylines of {phi=level}, oriented so the ROOM is on the left."""
    if hasattr(geo, "oriented_loops"):          # projection-sampled layer (geometry_sdf_proj)
        return geo.oriented_loops(level)
    x0, y0, x1, y1 = geo.bbox; m = geo.margin
    xs = np.arange(x0 - m, x1 + m + geo.grid_h, geo.grid_h)
    ys = np.arange(y0 - m, y1 + m + geo.grid_h, geo.grid_h)
    X, Y = np.meshgrid(xs, ys)
    Z = geo.sdf(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
    loops = []
    for ln in contour_generator(X, Y, Z).lines(level):
        ln = np.asarray(ln)
        if np.linalg.norm(ln[0] - ln[-1]) < 1e-9:
            ln = ln[:-1]
        # orientation test: left normal of the first segment must point inside
        t = ln[1] - ln[0]; t /= np.linalg.norm(t)
        left = np.array([-t[1], t[0]])
        probe = (ln[0] + ln[1])/2 + 3*geo.grid_h*left
        if geo.sdf(probe[None])[0] > 0:
            ln = ln[::-1]
        loops.append(ln)
    return loops


def detect_corners(geo, window=0.03, min_turn_deg=25.0, far=4):
    """Corners of {phi=0}: returns a list of dicts
        {pos (2,), alpha (interior angle, rad), phi0 (angle of the wall that
         bounds the interior when sweeping CCW), reentrant (bool)}.
    A corner is a local maximum of the turning angle between the mean tangent
    over `window` metres before and after a vertex."""
    out = []
    for ln in _oriented_loops(geo):
        n = len(ln)
        seg = np.diff(np.vstack([ln, ln[:1]]), axis=0)
        s = np.linalg.norm(seg, axis=1)
        k = max(int(np.ceil(window / max(s.mean(), 1e-12))), 2)
        turn = np.zeros(n)
        t_in, t_out = np.zeros((n, 2)), np.zeros((n, 2))
        for i in range(n):
            a = ln[(i - k) % n]; b = ln[i]; c = ln[(i + k) % n]
            ti = b - a; to = c - b
            ti /= np.linalg.norm(ti); to /= np.linalg.norm(to)
            t_in[i], t_out[i] = ti, to
            turn[i] = np.arctan2(ti[0]*to[1] - ti[1]*to[0], ti @ to)   # signed, +left
        cand = np.where(np.abs(turn) > np.deg2rad(min_turn_deg))[0]
        used = np.zeros(n, bool)
        for i in cand[np.argsort(-np.abs(turn[cand]))]:
            if used[i]:
                continue
            lo, hi = i - 2*k, i + 2*k
            idx = np.arange(lo, hi + 1) % n
            used[idx] = True
            # refine corner position: intersection of the two wall LINES, each fitted (SVD) on a
            # window [k, far*k] samples away from the corner so that the corner-cutting vertices of
            # the coarse contour (non-axis-aligned walls: 3-5 mm chords) do not bias the direction.
            # The old tangents t_in/t_out over +-k included those vertices: 4-10 mm position error
            # and 1-8 deg angle error on a 5-point star, which cost 11 dB of BVP accuracy (2026-11-10).
            def _fit(idx):
                P = ln[idx % n]; m = P.mean(0); _, _, vt = np.linalg.svd(P - m); return m, vt[0]
            m1, d1 = _fit(np.arange(i - far*k, i - k + 1)); m2, d2 = _fit(np.arange(i + k, i + far*k + 1))
            if d1 @ (ln[i] - ln[(i - far*k) % n]) < 0: d1 = -d1
            if d2 @ (ln[(i + far*k) % n] - ln[i]) < 0: d2 = -d2
            A = np.array([d1, -d2]).T
            pos = ln[i]
            if abs(np.linalg.det(A)) > 1e-6:
                lam = np.linalg.solve(A, m2 - m1); pos = m1 + lam[0]*d1
            ang_out = np.arctan2(d2[1], d2[0])
            ang_back = np.arctan2(-d1[1], -d1[0])
            alpha = (ang_back - ang_out) % (2*np.pi)
            out.append({"pos": pos, "alpha": float(alpha), "phi0": float(ang_out),
                        "reentrant": bool(alpha > np.pi + 1e-3)})
    return out

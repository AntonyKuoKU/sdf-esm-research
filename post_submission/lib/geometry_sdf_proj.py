# =============================================================================
# Projection-sampled SDF geometry layer (drop-in for geometry_sdf.SDFGeometry).
#
# The original layer takes every boundary / offset point from a marching-squares
# contour on a fixed grid (grid_h), so point positions carry an O(grid_h)
# interpolation error and depend on the grid (cf. the pillar diagnostic where
# grid_h 0.005 -> 0.0025 changed the BVP NMSE).  Here the grid is used ONLY to
# get the topology and ordering of the level set (a coarse 2 cm grid suffices);
# every point is then moved onto {phi = level} exactly by Newton projection
#       x <- x - (phi(x) - level) * grad(phi)(x) / |grad(phi)(x)|^2 ,
# the polyline is refined by projected midpoint insertion down to `refine_h`,
# and the arc-length resampled points are projected once more.  The result is
# independent of the coarse grid to projection tolerance (~1e-9 m), and every
# step is differentiable w.r.t. the SDF parameters for fixed combinatorics,
# which is what the inverse problem needs later.
#
# Normals come from an optional `grad_fn` (autodiff for a neural SDF); without
# it, central finite differences as before.
# =============================================================================
import numpy as np
from contourpy import contour_generator

from geometry_sdf import SDFGeometry


class SDFGeometryProj(SDFGeometry):
    def __init__(self, sdf, bbox, grid_h=0.02, margin=0.5, grad_fn=None,
                 refine_h=0.005, tol=1e-9, max_iter=25, max_refine=14,
                 split_at_corners=True, corner_window=0.03, corner_min_turn_deg=25.0):
        """sdf: callable (N,2)->(N,); bbox: enclosing box; grid_h: COARSE grid
        used only for level-set topology; grad_fn: optional callable (N,2)->(N,2)
        (e.g. autodiff) for grad(phi); refine_h: max polyline segment length;
        tol: projection tolerance on |phi - level| in metres."""
        super().__init__(sdf, bbox, grid_h=grid_h, margin=margin)
        self.grad_fn, self.refine_h, self.tol = grad_fn, refine_h, tol
        self.max_iter, self.max_refine = max_iter, max_refine
        self.split_at_corners = split_at_corners
        self.corner_window, self.corner_min_turn_deg = corner_window, corner_min_turn_deg

    # --- gradient / normals --------------------------------------------------
    def grad(self, pts, eps=1e-5):
        if self.grad_fn is not None:
            return np.asarray(self.grad_fn(pts))
        return super().grad(pts, eps)

    # --- projection onto a level set -----------------------------------------
    def project(self, pts, level=0.0):
        """Newton projection of pts onto {phi = level}. Returns (points, info)."""
        x = np.array(pts, dtype=float, copy=True)
        res = self.sdf(x) - level
        for it in range(self.max_iter):
            act = np.abs(res) > self.tol
            if not act.any():
                break
            g = self.grad(x[act])
            gg = np.maximum(np.sum(g*g, axis=1), 0.25)       # |grad| < 0.5 (kinks, medial axis): damp
            step = (res[act] / gg)[:, None] * g
            # a true SDF moves exactly |res|; never move more than 2|res| (robustness for non-SDFs)
            sn = np.linalg.norm(step, axis=1); cap = 2.0*np.abs(res[act]) + 1e-12
            step *= np.minimum(1.0, cap/np.maximum(sn, 1e-30))[:, None]
            x[act] -= step
            res[act] = self.sdf(x[act]) - level
        info = {"iters": it + 1, "max_res": float(np.abs(res).max()) if len(res) else 0.0}
        return x, info

    # --- level sets ----------------------------------------------------------
    def _coarse_loops(self, level):
        """Closed polylines of {phi = level} from the coarse grid (topology only)."""
        x0, y0, x1, y1 = self.bbox
        m = self.margin + max(level, 0.0)
        xs = np.arange(x0 - m, x1 + m + self.grid_h, self.grid_h)
        ys = np.arange(y0 - m, y1 + m + self.grid_h, self.grid_h)
        X, Y = np.meshgrid(xs, ys)
        Z = self.sdf(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
        loops = []
        for ln in contour_generator(X, Y, Z).lines(level):
            ln = np.asarray(ln, dtype=float)
            if np.linalg.norm(ln[0] - ln[-1]) < 1e-9:
                ln = ln[:-1]
            if len(ln) >= 3:
                loops.append(ln)
        return loops

    def _refine_loop(self, ln, level):
        """Project vertices onto the level set, then insert projected midpoints
        until every segment is shorter than refine_h. Closed polyline (no repeat)."""
        ln, _ = self.project(ln, level)
        for _ in range(self.max_refine):
            nxt = np.roll(ln, -1, axis=0)
            seg = np.linalg.norm(nxt - ln, axis=1)
            long = seg > self.refine_h
            if not long.any():
                break
            if len(ln) > 200000:
                raise RuntimeError(f"_refine_loop: polyline exploded to {len(ln)} vertices (projection not converging)")
            mid, _ = self.project(0.5*(ln[long] + nxt[long]), level)
            out = []
            j = 0
            for i in range(len(ln)):
                out.append(ln[i])
                if long[i]:
                    out.append(mid[j]); j += 1
            ln = np.array(out)
        # drop (near-)duplicate consecutive vertices created by projection
        keep = np.linalg.norm(np.roll(ln, -1, axis=0) - ln, axis=1) > 10*self.tol
        return ln[keep]

    def oriented_loops(self, level=0.0):
        """Closed, refined polylines of {phi = level}, oriented so that the
        ROOM (phi < 0) is on the left. Used by geometry_sdf.detect_corners."""
        loops = []
        for ln in self._coarse_loops(level):
            t = ln[1] - ln[0]; t /= np.linalg.norm(t)
            left = np.array([-t[1], t[0]])
            probe = (ln[0] + ln[1])/2 + 3*self.grid_h*left
            if self.sdf(probe[None])[0] > level:
                ln = ln[::-1]
            loops.append(self._canonical_start(self._refine_loop(ln, level), level))
        return loops

    def _canonical_start(self, ln, level):
        """Rotate a closed polyline so that it starts at the first crossing of the
        ray {y = y_c, x > x_c} from the loop's area centroid, inserted as a vertex.
        A transversal ray crossing is a well-conditioned, grid-independent origin
        for loops without corners (circles, offset arcs); the nearest-to-anchor
        point is not (its tangential position is ill-conditioned)."""
        p, q = ln, np.roll(ln, -1, axis=0)
        cross = p[:, 0]*q[:, 1] - q[:, 0]*p[:, 1]
        area = 0.5*cross.sum()
        if abs(area) < 1e-12:
            return ln
        cx = np.sum((p[:, 0] + q[:, 0])*cross) / (6*area)
        cy = np.sum((p[:, 1] + q[:, 1])*cross) / (6*area)
        dy = q[:, 1] - p[:, 1]
        hit = ((p[:, 1] - cy)*(q[:, 1] - cy) <= 0) & (np.abs(dy) > 1e-15)
        t = np.zeros(len(p)); t[hit] = (cy - p[hit, 1]) / dy[hit]
        x = p[:, 0] + t*(q[:, 0] - p[:, 0])
        cand = np.where(hit & (x > cx))[0]
        if len(cand) == 0:
            return ln
        i = int(cand[np.argmin(x[cand])])
        c0, _ = self.project(np.array([[x[i], cy]]), level)
        out = np.vstack([c0, ln[i+1:], ln[:i+1]])
        keep = np.linalg.norm(np.roll(out, -1, axis=0) - out, axis=1) > 10*self.tol
        keep[0] = True
        return out[keep]

    def corner_k(self, seg, i, nloc=20):
        """vertex half-window for the wall-line fit at corner i: corner_window metres measured with the LOCAL chord length
        (mean of the segments within nloc vertices), not the loop mean.  With a curved residual elsewhere on the loop the
        refinement makes the mean chord much shorter than the chords near the (straight) corner, the global k then reaches
        1-2 dm along the wall, the fitted lines pick up the residual and the snap test fails (5-4 (d), 12/10).  Identical to
        the old global k for polygons (uniform chords)."""
        n = len(seg); idx = (np.arange(i - nloc, i + nloc + 1)) % n
        return max(int(np.ceil(self.corner_window/max(seg[idx].mean(), 1e-12))), 2)

    def corner_indices(self, ln, level=0.0):
        """Indices of corner vertices of a refined closed polyline (local maxima
        of the turning angle between mean tangents over `corner_window` metres),
        and the polyline with those vertices snapped to the wall-line intersection."""
        n = len(ln)
        seg = np.linalg.norm(np.roll(ln, -1, axis=0) - ln, axis=1)
        k = max(int(np.ceil(self.corner_window / max(seg.mean(), 1e-12))), 2)
        ti = ln - np.roll(ln, k, axis=0); to = np.roll(ln, -k, axis=0) - ln
        ti /= np.linalg.norm(ti, axis=1, keepdims=True); to /= np.linalg.norm(to, axis=1, keepdims=True)
        turn = np.arctan2(ti[:, 0]*to[:, 1] - ti[:, 1]*to[:, 0], np.sum(ti*to, axis=1))
        cand = np.abs(turn) > np.deg2rad(self.corner_min_turn_deg)
        if not cand.any():
            return [], ln
        # group consecutive candidates (circularly) and keep the arg-max of each group
        idx = np.where(cand)[0]
        breaks = np.where(np.diff(idx) > 1)[0] + 1
        groups = np.split(idx, breaks)
        if len(groups) > 1 and idx[0] == 0 and idx[-1] == n - 1:
            groups[0] = np.concatenate([groups[-1], groups[0]]); groups.pop()
        corners = sorted(int(g[np.argmax(np.abs(turn[g]))]) for g in groups)
        ln = ln.copy()
        for i in corners:                       # snap to the intersection of the two wall lines,
            k = self.corner_k(seg, i)           # fitted on windows that exclude the corner-cutting vertices
            p1 = ln[(i - 2*k) % n]; d1 = ln[(i - k) % n] - p1
            p2 = ln[(i + 2*k) % n]; d2 = p2 - ln[(i + k) % n]
            d1 /= np.linalg.norm(d1); d2 /= np.linalg.norm(d2)
            A = np.array([d1, -d2]).T
            if abs(np.linalg.det(A)) > 1e-6:
                pos = p1 + np.linalg.solve(A, p2 - p1)[0]*d1
                if abs(self.sdf(pos[None])[0] - level) < 100*self.tol and np.linalg.norm(pos - ln[i]) < 2*self.refine_h:
                    ln[i] = pos
        return corners, ln

    @staticmethod
    def _resample(poly, spacing, stagger, closed, n=None):
        """Arc-length resampling of one polyline. Points at (j+0.5+stagger)/n of the
        length; for an open segment, points falling on an end (|stagger|>=0.5) are dropped.
        n: fixed point count (overrides the one derived from spacing; keeps the sampling
        continuous in the geometry parameters when the segment length drifts)."""
        seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)]); L = s[-1]
        if n is None: n = max(int(np.floor(L / spacing)) if closed else int(round(L / spacing)), 1)
        t = (np.arange(n) + 0.5 + stagger) / n
        t = (t % 1.0) * L if closed else t[(t > 1e-9) & (t < 1 - 1e-9)] * L
        return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)

    def level_set(self, level, spacing, stagger=0.0, counts=None):
        """Points on {phi = level}, ~uniformly spaced along the curve(s), plus
        outward normals. With split_at_corners, each wall between two corners is
        sampled separately (symmetric about the wall, no point on a corner), so
        the sampling is deterministic and grid independent; otherwise the whole
        loop is sampled from its canonical start vertex as in SDFGeometry.
        counts: optional list of per-segment point counts (from a previous call's
        self.last_counts) to freeze the discretisation across small geometry changes;
        ignored (recomputed) if the number of segments differs."""
        segs = []
        for ln in self.oriented_loops(level):
            corners = []
            if self.split_at_corners:
                corners, ln = self.corner_indices(ln, level)
            if len(corners) == 0:
                segs.append((np.vstack([ln, ln[:1]]), True))
                continue
            n = len(ln)
            for a, b_ in zip(corners, corners[1:] + [corners[0] + n]):
                segs.append((ln[np.arange(a, b_ + 1) % n], False))
        if counts is not None and len(counts) != len(segs): counts = None
        P, used = [], []
        for i, (poly, closed) in enumerate(segs):
            pts = self._resample(poly, spacing, stagger, closed, n=None if counts is None else int(counts[i]))
            P.append(pts); used.append(len(pts) if closed else int(counts[i]) if counts is not None else None)
        # record the counts actually used (open segments: n before dropping end points)
        if counts is None:
            used = []
            for poly, closed in segs:
                seg = np.linalg.norm(np.diff(poly, axis=0), axis=1); L = seg.sum()
                used.append(max(int(np.floor(L / spacing)) if closed else int(round(L / spacing)), 1))
        self.last_counts = list(used)
        P, _ = self.project(np.concatenate(P), level)
        return P, self.normals(P)

    # --- diagnostics ----------------------------------------------------------
    def level_residual(self, pts, level=0.0):
        """max |phi(pts) - level| in metres (how far the points are off the curve)."""
        return float(np.abs(self.sdf(pts) - level).max())

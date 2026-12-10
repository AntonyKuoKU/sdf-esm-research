# =============================================================================
# Analytic (autograd) sampling map  S: params -> (Z, col, n)   — torch mirror of SDFGeometryProj.level_set.
#
# The numpy level-set sampler (lib/geometry_sdf_proj.py) is "fixed combinatorics + continuous operations":
#   marching squares on a coarse grid (topology, vertex ORDER)      -> combinatorial, taken from numpy as is
#   Newton projection of every vertex onto {phi = level}             -> continuous: straight-through projection in torch
#   canonical start vertex (ray from the centroid)                   -> continuous: centroid + chord crossing in torch
#   corner detection (indices) and snapping (line intersection)      -> indices from numpy, intersection in torch
#   arc-length resampling with FROZEN per-segment counts             -> continuous: cumulative lengths + linear interpolation in torch
#   final projection + normals grad phi / |grad phi|                 -> straight-through projection in torch (create_graph)
# so the resampled points come out as torch tensors that are differentiable w.r.t. every tensor phi.phi_fn depends on
# (CSG parameters, residual coefficients, network weights), with the tangential sliding of the resampled points included.
# At the current parameters the torch points coincide with the numpy ones to the projection tolerance; the gradient is the
# derivative of the sampling map that forward_backward(sampling_grad="fd") / likelihood_torch.value_and_grad estimated by
# finite differences of the samples (one geometry() call per parameter).  Checked in experiments/06_identification/5-4prep_torch_sampler/gradcheck_tsampler.py.
# Corner rule (12/02): a corner of the zero set is well defined only when it SNAPS (intersection of the two wall lines, exact for
# straight walls).  If a residual bends a wall up to a skeleton corner the snap test fails, the corner vertex is just the polyline
# vertex of maximal turning, and its position along the curve depends on how the marching-squares vertices slide on the grid ->
# J(w) is smooth but autograd (normal motion of the fixed vertices) and the re-extracted FD differ (2x on the end coefficients).
# => residuals must vanish within r0 of the skeleton corners (gate, as neural_sdf/hybrid_sdf.HybridSDF): then every coefficient
#    matches FD to 1.000 (gradcheck_tsampler.py test 6, K = 40, 0.64 s vs 6.4 s for the FD of the samples).
# =============================================================================
import numpy as np, torch


def st_project(phi_fn, P, level, steps=2):
    """Straight-through Newton projection of P (N,2 tensor) onto {phi = level}; returns (P_t, grad phi at P_t).
    At a point already on the level set the derivative w.r.t. the SDF parameters is the exact implicit one,
    dx/dp = -(dphi/dp) grad phi / |grad phi|^2 (normal velocity of the level set)."""
    if not P.requires_grad: P = P.detach().clone().requires_grad_(True)
    for _ in range(steps):
        y = phi_fn(P); gr, = torch.autograd.grad(y, P, torch.ones_like(y), create_graph=True)
        gg = torch.clamp((gr*gr).sum(1), min=0.25)                       # same damping as SDFGeometryProj.project
        P = P - ((y - level)/gg)[:, None]*gr
    y = phi_fn(P); gr, = torch.autograd.grad(y, P, torch.ones_like(y), create_graph=True)
    return P, gr


def _centroid(X):
    """area centroid of a closed polygon (shoelace), X (n,2) without the repeated first vertex"""
    p, q = X, torch.roll(X, -1, 0); cross = p[:, 0]*q[:, 1] - q[:, 0]*p[:, 1]; area = 0.5*cross.sum()
    return torch.stack([((p[:, 0] + q[:, 0])*cross).sum(), ((p[:, 1] + q[:, 1])*cross).sum()])/(6*area), area


def canonical_start_t(phi_fn, ln_np, Xt, level):
    """SDFGeometryProj._canonical_start in torch: the loop ln_np (numpy, already canonical: ln[0] = crossing of the ray
    {y = y_c, x > x_c} from the centroid, inserted as a vertex) -> replace vertex 0 by the crossing of the chord
    (ln[-1], ln[1]) with y = y_c(Xt) and project it.  If ln[0] is not such a crossing (degenerate loop), Xt is returned."""
    if len(ln_np) < 4: return Xt
    c, area = _centroid(torch.as_tensor(ln_np[1:]))
    if abs(float(area)) < 1e-12 or abs(float(c[1]) - ln_np[0, 1]) > 1e-6 or ln_np[0, 0] <= float(c[0]): return Xt
    c, _ = _centroid(Xt[1:]); a, b_ = Xt[-1], Xt[1]
    dy = b_[1] - a[1]
    if abs(float(dy.detach())) < 1e-12: return Xt
    t = (c[1] - a[1])/dy; c0 = (a + t*(b_ - a))[None]
    c0, _ = st_project(phi_fn, c0, level, steps=2)
    return torch.cat([c0, Xt[1:]], 0)


def snap_corners_t(Xt, corners, ks, snapped):
    """SDFGeometryProj.corner_indices snapping in torch: corner vertex i -> intersection of the two wall lines fitted on the
    windows (i-2k, i-k) and (i+k, i+2k) of Xt (k per corner, geo.corner_k); only the corners `snapped` (bool per corner,
    decided in numpy) are moved."""
    n = len(Xt); idx, pos = [], []
    for i, k, s in zip(corners, ks, snapped):
        if not s: continue
        p1 = Xt[(i - 2*k) % n]; d1 = Xt[(i - k) % n] - p1; p2 = Xt[(i + 2*k) % n]; d2 = p2 - Xt[(i + k) % n]
        d1 = d1/torch.linalg.norm(d1); d2 = d2/torch.linalg.norm(d2)
        A = torch.stack([d1, -d2], 1); sol = torch.linalg.solve(A, p2 - p1)
        idx.append(i); pos.append(p1 + sol[0]*d1)
    if not idx: return Xt
    return Xt.index_put((torch.as_tensor(idx),), torch.stack(pos))


def resample_t(poly, spacing, stagger, closed, n):
    """SDFGeometryProj._resample in torch (poly (m,2) tensor, closed polylines repeat the first vertex)."""
    seg = torch.sqrt(((poly[1:] - poly[:-1])**2).sum(1) + 1e-30)
    s = torch.cat([torch.zeros(1, dtype=poly.dtype), torch.cumsum(seg, 0)]); L = s[-1]
    if n is None:
        Ln = float(L.detach()); n = max(int(np.floor(Ln/spacing)) if closed else int(round(Ln/spacing)), 1)
    t = (torch.arange(n, dtype=poly.dtype) + 0.5 + stagger)/n
    t = (t % 1.0)*L if closed else t[(t > 1e-9) & (t < 1 - 1e-9)]*L
    idx = torch.searchsorted(s.detach(), t.detach(), right=True).clamp(1, len(s) - 1)
    w = (t - s[idx - 1])/(s[idx] - s[idx - 1]).clamp_min(1e-30)
    return poly[idx - 1] + w[:, None]*(poly[idx] - poly[idx - 1]), n


def level_set_t(phi_fn, geo, level, spacing, stagger=0.0, counts=None, split=True, loops=None):
    """torch mirror of geo.level_set(level, spacing, stagger, counts) with geo.split_at_corners = split.
    Returns (P_t (N,2), n_t (N,2), counts_used).  loops: geo.oriented_loops(level) if already computed."""
    if loops is None: loops = geo.oriented_loops(level)
    segs, used = [], []
    for ln in loops:
        Xt, _ = st_project(phi_fn, torch.as_tensor(ln), level, steps=1)
        Xt = canonical_start_t(phi_fn, ln, Xt, level)
        corners = []
        if split:
            corners, ln2 = geo.corner_indices(ln, level)
            if corners:
                seg = np.linalg.norm(np.roll(ln, -1, axis=0) - ln, axis=1); ks = [geo.corner_k(seg, i) for i in corners]
                Xt = snap_corners_t(Xt, corners, ks, [bool(np.any(ln2[i] != ln[i])) for i in corners])
        if len(corners) == 0:
            segs.append((torch.cat([Xt, Xt[:1]], 0), True)); continue
        n = len(ln)
        for a, b_ in zip(corners, corners[1:] + [corners[0] + n]):
            segs.append((Xt[torch.as_tensor(np.arange(a, b_ + 1) % n)], False))
    if counts is not None and len(counts) != len(segs): counts = None
    P = []
    for i, (poly, closed) in enumerate(segs):
        pts, n_used = resample_t(poly, spacing, stagger, closed, None if counts is None else int(counts[i]))
        P.append(pts); used.append(n_used)
    P = torch.cat(P, 0)
    P, gr = st_project(phi_fn, P, level, steps=2)
    n_t = gr/torch.clamp(torch.linalg.norm(gr, dim=1, keepdim=True), min=1e-9)
    return P, n_t, used

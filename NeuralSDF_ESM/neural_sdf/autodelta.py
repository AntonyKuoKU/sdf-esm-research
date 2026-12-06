# =============================================================================
# F1 step 4: object-adaptive ESM discretisation FROM THE SDF ALONE (no parametric knowledge).
#   For every zero loop, estimate the local inradius of the solid side by marching along the
#   outward normal (into phi > 0) until the disc centred on the ray touches another part of the
#   zero set (distance to the nearest loop vertex < ray length), i.e. the medial axis is crossed.  A disc of radius r gives r everywhere, a
#   filleted box gives min(hw, hh) on the flat sides and R_fillet on the fillets, the room
#   walls (unbounded exterior) give r_max.  Then, per loop,
#       delta = min(0.10 lambda, delta_cap, 0.25 p10(r_in))        (p10 = 10th percentile along the loop)
#       ES spacing = min(lambda/12, es_cap, 0.8 delta),  collocation = min(lambda/15, col_cap, 0.5 delta)
#   without knowing which loop is a disc, a box or the room.  The fraction 0.25 was chosen on the true
#   scene (run_f1_step4 scan): the manual S-series rule (0.35 r for discs, R_fillet/2 for boxes) was too
#   coarse for the filleted box, BVP improves monotonically down to ~0.25 r_in and plateaus there.
# =============================================================================
import numpy as np
from scipy.spatial import cKDTree


def ray_inradius(pts, n, tree, step=0.005, rmax=0.5, tol_rel=0.03, tol_abs=0.003):
    """For each point x with unit direction n: the ray length s at which the disc of radius s centred at
    x + s n first touches another part of the zero set (distance to the nearest vertex in `tree` < s minus
    tol_rel*s + tol_abs); rmax if it never does.  n = outward normal gives the inradius of the solid side,
    n = -normal the inradius of the air side."""
    S = np.arange(step, rmax + step/2, step)
    Y = (pts[:, None, :] + S[None, :, None]*n[:, None, :]).reshape(-1, 2)
    dist = tree.query(Y)[0].reshape(len(pts), len(S))
    bad = (S[None, :] - dist) > tol_rel*S[None, :] + tol_abs
    first = np.where(bad.any(1), bad.argmax(1), len(S))
    return np.where(first < len(S), S[np.minimum(first, len(S) - 1)], rmax)


def loop_inradius(geo, loop, sample=0.02, step=0.005, rmax=0.5, tol_rel=0.03, tol_abs=0.003, tree=None):
    """Local inradius of the solid side along one closed zero loop, from the ZERO LOOPS ALONE
    (ray_inradius along the outward normal; `tree` = cKDTree over all refined loop vertices).  Using the
    loop vertices instead of phi itself makes the estimate independent of how well the network's phi
    behaves INSIDE the objects (pure-IGR nets are no distance function there)."""
    pts = geo._resample(np.vstack([loop, loop[:1]]), sample, 0.0, closed=True)
    pts, _ = geo.project(pts, 0.0); n = geo.normals(pts)
    if tree is None: tree = cKDTree(loop)
    return pts, ray_inradius(pts, n, tree, step, rmax, tol_rel, tol_abs)


def auto_discretisation(geo, lam, delta_cap=0.10, es_cap=0.08, col_cap=0.064, frac_p10=0.25,
                        delta_min=0.01, rmax=0.5, loops=None, verbose=False, room_caps=True, spacing_mult=1.0):
    """Per-loop object-adaptive ES / collocation sets from the SDF alone.
    Returns dict(Z, col, n, loops=[{delta, es, cs, r_med, r_p10, r_min, length, n_Z, n_col, skipped}])."""
    if loops is None: loops = geo.oriented_loops(0.0)
    d_room = min(0.10*lam, delta_cap)
    V = np.vstack(loops); lab = np.concatenate([np.full(len(L), i) for i, L in enumerate(loops)]); tree = cKDTree(V)
    info = []; stats = []
    for i, L in enumerate(loops):
        pts, r = loop_inradius(geo, L, rmax=rmax, tree=tree)
        r_med, r_p10, r_min = float(np.median(r)), float(np.percentile(r, 10)), float(r.min())
        d = min(d_room, frac_p10*r_p10)
        length = float(np.sum(np.linalg.norm(np.diff(np.vstack([L, L[:1]]), axis=0), axis=1)))
        es, cs = min(lam/12, es_cap), min(lam/15, col_cap)
        if room_caps or d < d_room: es, cs = min(es, 0.8*d), min(cs, 0.5*d)     # finer spacings for small deltas
        es, cs = es*spacing_mult, cs*spacing_mult                                  # 0.5 = the 'fine' variant (0.4 delta / 0.25 delta)
        e = dict(delta=d, es=es, cs=cs, r_med=r_med, r_p10=r_p10, r_min=r_min,
                 length=length, skipped=bool(d < delta_min), n_Z=0, n_col=0)
        info.append(e); stats.append((pts, r))
        if verbose: print(f"  loop {i}: len {length:.2f} m  r_in med {r_med*100:.1f} p10 {r_p10*100:.1f} min {r_min*100:.1f} cm -> delta {d*100:.1f} cm" + ("  (skipped)" if e["skipped"] else ""))
    # nearest-loop labelling of any point set
    owner = lambda P: lab[tree.query(P)[1]]
    Zs, cols, ns = [], [], []; cache = {}
    def lset(level, sp):
        key = (round(level, 6), round(sp, 6))
        if key not in cache: cache[key] = geo.level_set(level, sp)
        return cache[key]
    for i, e in enumerate(info):
        if e["skipped"]: continue
        Z, _ = lset(e["delta"], e["es"]); m = owner(Z) == i; Zs.append(Z[m]); e["n_Z"] = int(m.sum())
        c, n = lset(0.0, e["cs"]); m = owner(c) == i; cols.append(c[m]); ns.append(n[m]); e["n_col"] = int(m.sum())
    emp = np.zeros((0, 2))
    return dict(Z=np.vstack(Zs) if Zs else emp, col=np.vstack(cols) if cols else emp, n=np.vstack(ns) if ns else emp, loops=info, inradius=stats)

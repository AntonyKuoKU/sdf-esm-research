# =============================================================================
# Differentiable forward problem for geometry estimation (adjoint + implicit projection).
#
#   phi(x; p)  : any torch-differentiable SDF (parametric CSG, hybrid skeleton + neural residual ...)
#   geometry   : sampled in numpy with SDFGeometryProj (projection layer), as in the forward experiments
#   inner      : closed-form ESM solve  c* = argmin ||A(P) c - b||^2 + lam ||c||^2   (rows: obs + BC, scaled)
#   outer loss : J*(P) = min_c ...  -> envelope theorem:  dJ*/dP = 2 Re[ r^H (dA/dP) c* ],  r = A c* - b
#                dA/dP analytic (Hankel identities) for ES positions Z, collocation points col, normals n
#   to params  : implicit function theorem through the projection -> first-order "straight-through" step
#                P_t = P_np - (phi(P_np) - level) grad phi / |grad phi|^2 ;  n_t = grad phi / |grad phi|
#                S = sum dJ/dP . P_t  -> autograd  -> dJ/dp
#   Checked against finite differences in gradcheck_diffesm.py.
# =============================================================================
import sys, dataclasses
from pathlib import Path
import numpy as np
import torch
from scipy.special import hankel1
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"lib")); 
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from corner_basis import corner_bases_from_sdf


# ----------------------------------------------------------------------------- torch SDF wrapper
class TorchPhi:
    """phi_fn(x_m: (N,2) tensor in metres) -> (N,) tensor in metres, built from `params` (list of tensors)."""
    def __init__(self, phi_fn, params, bbox):
        self.phi_fn, self.params, self.bbox = phi_fn, list(params), bbox
        self.frozen = None                         # dict: freeze the level-set point counts per frequency (set to {} to start freezing; None = off)
        self.geom_params = None                    # indices into params that move the geometry (None = all); used by forward_backward(sampling_grad="fd")
        self.wedges = True                         # False: no wedge (corner) basis columns; their detector flips on filleted object corners -> 0.1 % jumps of J
        self.corner_min_turn = 25.0                # corner detection threshold (deg) for the collocation layer; 45 keeps filleted object corners from flipping between "corner"/"no corner" as they move
        self.z_split = True                        # False: sample the charge layer {phi = delta} as whole loops (no corner split; the offset curve has rounded corners whose detection flips with tiny wall moves -> 1-2 cm jumps of Z)
        self.autodelta = False                     # True: per-loop delta / spacings from the inradius (autodelta.auto_discretisation) instead of the global delta_frac*lambda; needed for small objects (5-3 (e))
        self.spacing_mult = 1.0                    # autodelta spacing multiplier (tol_model uses 0.5; 1.0 already reaches the wobble floor, see 5-3 (e))
    def sdf(self, pts):
        with torch.no_grad():
            return self.phi_fn(torch.as_tensor(np.atleast_2d(pts), dtype=torch.float64)).numpy()
    def grad(self, pts):
        x = torch.as_tensor(np.atleast_2d(pts), dtype=torch.float64).requires_grad_(True)
        y = self.phi_fn(x); g, = torch.autograd.grad(y, x, torch.ones_like(y))
        g = torch.nan_to_num(g.detach(), nan=0.0); g = g.numpy(); bad = np.linalg.norm(g, axis=1) < 1e-9
        if bad.any(): g[bad] = [1.0, 0.0]                      # degenerate point (e.g. exactly at a disc centre): any unit vector, it is far from the level set anyway
        return g
    def geometry(self, cfg, grid_h=0.02):
        geo = SDFGeometryProj(self.sdf, self.bbox, grid_h=grid_h, grad_fn=self.grad, corner_min_turn_deg=self.corner_min_turn); lam = cfg.wavelength
        key = round(float(np.real(cfg.k)), 6); fz = None if self.frozen is None else self.frozen.get(key)
        if self.autodelta: return self._geometry_autodelta(cfg, geo, key, fz)
        geo.split_at_corners = self.z_split
        Z, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam, counts=None if fz is None else fz[0]); cZ = geo.last_counts
        geo.split_at_corners = True
        col, n = geo.level_set(0.0, cfg.col_spacing_frac*lam, counts=None if fz is None else fz[1]); cc = geo.last_counts
        if self.frozen is not None and fz is None: self.frozen[key] = (cZ, cc)
        return dict(Z=Z, col=col, n=n, extra=corner_bases_from_sdf(geo, cfg.k, 2) if self.wedges else None, geo=geo, counts=(cZ, cc))
    def _geometry_autodelta(self, cfg, geo, key, fz):
        """Per-loop charge-layer offset and spacings (neural_sdf/autodelta.auto_discretisation, as the forward experiments'
        tol_model): small objects get delta ~ inradius/4 and finer spacings instead of the global delta_frac*lambda (0.1 m cap),
        which leaves ~17 sources per object and a 15 % BC residual at 200-300 Hz (see realroom/README 5-3 (e)).
        Frozen per frequency: the per-loop (delta, es, cs) and the per-segment counts of every level_set call, assigned to the
        current loops by nearest centroid -> the sampling map stays continuous while the objects move."""
        from scipy.spatial import cKDTree
        from autodelta import auto_discretisation
        lam = cfg.wavelength; loops = geo.oriented_loops(0.0); cent = np.array([L.mean(0) for L in loops])
        if fz is None:
            ga = auto_discretisation(geo, lam, loops=loops, spacing_mult=self.spacing_mult)
            info = [(e["delta"], e["es"], e["cs"], e["skipped"]) for e in ga["loops"]]; cent0 = cent; counts = {}
        else: info, cent0, counts = fz
        assign = [int(np.argmin(np.linalg.norm(cent0 - c, axis=1))) for c in cent]        # loop i -> frozen info index
        V = np.vstack(loops); lab = np.concatenate([np.full(len(L), i) for i, L in enumerate(loops)]); tree = cKDTree(V)
        owner = lambda P: lab[tree.query(P)[1]]
        cache = {}
        def lset(level, sp, split):
            k2 = (round(level, 6), round(sp, 6))
            if k2 not in cache:
                geo.split_at_corners = split; pts = geo.level_set(level, sp, counts=counts.get(k2)); cache[k2] = (pts, list(geo.last_counts))
            return cache[k2][0]
        Zs, cols, ns = [], [], []
        for i in range(len(loops)):
            d, es, cs, sk = info[assign[i]]
            if sk: continue
            Z, _ = lset(d, es, self.z_split); m = owner(Z) == i; Zs.append(Z[m])
            c, n = lset(0.0, cs, True); m = owner(c) == i; cols.append(c[m]); ns.append(n[m])
        if self.frozen is not None and fz is None: self.frozen[key] = (info, cent0, {k2: v[1] for k2, v in cache.items()})
        emp = np.zeros((0, 2))
        return dict(Z=np.vstack(Zs) if Zs else emp, col=np.vstack(cols) if cols else emp, n=np.vstack(ns) if ns else emp,
                    extra=corner_bases_from_sdf(geo, cfg.k, 2) if self.wedges else None, geo=geo, counts=None, loops=info)
    def geometry_t(self, cfg, grid_h=0.02):
        """geometry() with the ANALYTIC sampling map (lib/tsampler.py): the same points (to the projection tolerance) plus
        g["Zt"], g["colt"], g["nt"] = torch tensors differentiable w.r.t. every tensor phi_fn depends on (autograd through the
        projection, the canonical start, the corner snapping and the arc-length resampling with frozen counts).  Replaces the
        finite differences of the sampling map (one geometry() per parameter) -> usable for SDF residuals with hundreds of
        coefficients.  Requires frozen counts (self.frozen, switched on here).  Wedge bases (self.wedges): detected from the SDF in
        numpy and returned as `extra`; likelihood_torch evaluates their columns at the differentiable points (lib/corner_basis_t.py), the
        corner itself is a constant -> exact for residual weights (gated away from the corners), FD needed for the skeleton (12/14)."""
        from tsampler import level_set_t
        if self.frozen is None: self.frozen = {}
        geo = SDFGeometryProj(self.sdf, self.bbox, grid_h=grid_h, grad_fn=self.grad, corner_min_turn_deg=self.corner_min_turn); lam = cfg.wavelength
        key = round(float(np.real(cfg.k)), 6); fz = self.frozen.get(key); loops_at = {}
        def oloops(level):
            lv = round(level, 9)
            if lv not in loops_at: loops_at[lv] = geo.oriented_loops(level)
            return loops_at[lv]
        if not self.autodelta:
            Zt, _, cZ = level_set_t(self.phi_fn, geo, cfg.delta_frac*lam, cfg.es_spacing_frac*lam, counts=None if fz is None else fz[0], split=self.z_split, loops=oloops(cfg.delta_frac*lam))
            colt, nt, cc = level_set_t(self.phi_fn, geo, 0.0, cfg.col_spacing_frac*lam, counts=None if fz is None else fz[1], split=True, loops=oloops(0.0))
            if fz is None: self.frozen[key] = (cZ, cc)
            return dict(Z=Zt.detach().numpy(), col=colt.detach().numpy(), n=nt.detach().numpy(), Zt=Zt, colt=colt, nt=nt, extra=corner_bases_from_sdf(geo, cfg.k, 2) if self.wedges else None, geo=geo, counts=(cZ, cc))
        from scipy.spatial import cKDTree
        from autodelta import auto_discretisation
        loops = oloops(0.0); cent = np.array([L.mean(0) for L in loops])
        if fz is None:
            ga = auto_discretisation(geo, lam, loops=loops, spacing_mult=self.spacing_mult)
            info = [(e["delta"], e["es"], e["cs"], e["skipped"]) for e in ga["loops"]]; cent0 = cent; counts = {}
        else: info, cent0, counts = fz
        assign = [int(np.argmin(np.linalg.norm(cent0 - c, axis=1))) for c in cent]
        V = np.vstack(loops); lab = np.concatenate([np.full(len(L), i) for i, L in enumerate(loops)]); tree = cKDTree(V)
        owner = lambda P: lab[tree.query(P)[1]]
        cache = {}
        def lset(level, sp, split):
            k2 = (round(level, 6), round(sp, 6))
            if k2 not in cache:
                P, n, used = level_set_t(self.phi_fn, geo, level, sp, counts=counts.get(k2), split=split, loops=oloops(level)); cache[k2] = (P, n, used)
            return cache[k2][0], cache[k2][1]
        Zs, cols, ns = [], [], []
        for i in range(len(loops)):
            d, es, cs, sk = info[assign[i]]
            if sk: continue
            Z, _ = lset(d, es, self.z_split); m = torch.as_tensor(owner(Z.detach().numpy()) == i); Zs.append(Z[m])
            c, n = lset(0.0, cs, True); m = torch.as_tensor(owner(c.detach().numpy()) == i); cols.append(c[m]); ns.append(n[m])
        if fz is None: self.frozen[key] = (info, cent0, {k2: v[2] for k2, v in cache.items()})
        emp = torch.zeros((0, 2))
        Zt = torch.cat(Zs, 0) if Zs else emp; colt = torch.cat(cols, 0) if cols else emp; nt = torch.cat(ns, 0) if ns else emp
        return dict(Z=Zt.detach().numpy(), col=colt.detach().numpy(), n=nt.detach().numpy(), Zt=Zt, colt=colt, nt=nt, extra=corner_bases_from_sdf(geo, cfg.k, 2) if self.wedges else None, geo=geo, counts=None, loops=info)


# ----------------------------------------------------------------------------- assembly (mirrors solve_esm_aug, beta unknown, rigid)
def assemble(cfg, mics, p_obs, g, beta_col=None):
    """rows: [obs ; BC].  BC operator = dp/dn - j k beta(col) p  (Robin); beta_col = (Nc,) complex or None (rigid).
    Stores the unscaled BC field matrix F_bc (pressure of every column at the collocation points) in g."""
    Z, col, n, extra = g["Z"], g["col"], g["n"], g["extra"]; src = np.array([cfg.src]); M, Nc = len(mics), len(col)
    s_obs, s_bc = 1/np.sqrt(M), cfg.w_bc/(cfg.k0*np.sqrt(Nc)); cfg0 = dataclasses.replace(cfg, beta_imp=0.0)
    cols_obs = [b.G(mics, Z, cfg.k)] + ([extra.field(mics)] if extra is not None else []) + [b.G(mics, src, cfg.k)]
    cols_bc = [b.bc_rows(col, n, Z, cfg0)] + ([np.einsum('nbd,nd->nb', extra.grad(col), n)] if extra is not None else []) + [b.bc_rows(col, n, src, cfg0)]
    Abc = np.concatenate(cols_bc, 1)
    if beta_col is not None:
        F_bc = np.concatenate([b.G(col, Z, cfg.k)] + ([extra.field(col)] if extra is not None else []) + [b.G(col, src, cfg.k)], 1)
        Abc = Abc - 1j*cfg.k*np.asarray(beta_col)[:, None]*F_bc; g["F_bc"] = F_bc
    g["beta_col"] = beta_col
    A = np.vstack([s_obs*np.concatenate(cols_obs, 1), s_bc*Abc])
    bb = np.concatenate([s_obs*p_obs, np.zeros(Nc, complex)])
    return A, bb, s_obs, s_bc


def solve(A, bb, lam):
    n_unk = A.shape[1]
    Aaug = np.vstack([A, np.sqrt(lam)*np.eye(n_unk)])
    c, *_ = np.linalg.lstsq(Aaug, np.concatenate([bb, np.zeros(n_unk)]), rcond=None)
    r = A @ c - bb
    return c, r, float(np.sum(np.abs(r)**2) + lam*np.sum(np.abs(c)**2))


# ----------------------------------------------------------------------------- adjoint: dJ*/d(geometry)
def _h(k, d):
    kd = k*d; H0 = hankel1(0, kd); H1 = hankel1(1, kd); H1p = H0 - H1/kd
    return H0, H1, H1p


def dJ_dgeometry(cfg, mics, g, c, r, s_obs, s_bc):
    """returns dJ/dZ (B,2), dJ/dcol (Nc,2), dJ/dn (Nc,2) for J = ||A c - b||^2 (+ lam||c||^2, no geometry dependence).
    With g["beta_col"] set (Robin BC), the derivatives of the -j k beta p term are included and g["dJ_dbeta"] = (Nc,) complex
    with Re = dJ/d(Re beta_q), Im = dJ/d(Im beta_q)."""
    Z, col, n, extra = g["Z"], g["col"], g["n"], g["extra"]; k = cfg.k; src = np.array([cfg.src])
    M, B, Nc = len(mics), len(Z), len(col); nx = 0 if extra is None else extra.field(mics[:1]).shape[1]
    cZ, cX, beta = c[:B], c[B:B+nx], c[B+nx]
    r_obs, r_bc = r[:M], r[M:]
    dZ = np.zeros((B, 2)); dcol = np.zeros((Nc, 2)); dn = np.zeros((Nc, 2))
    bq = g.get("beta_col"); robin = bq is not None
    if robin:
        bq = np.asarray(bq); p_col = g["F_bc"] @ c                                        # pressure of the current solution at col
        gb = 2*(np.conj(r_bc)*s_bc*(-1j*k)*p_col); g["dJ_dbeta"] = np.real(gb) + 1j*np.real(gb*1j)   # d/dRe, d/dIm
    # --- observation rows: A_ms = s_obs G(mic_m, z_s);  dG/dz = -dG/dr = +(j/4) k H1 e,  e = (mic - z)/d
    diff = mics[:, None, :] - Z[None, :, :]; d = np.linalg.norm(diff, axis=-1); e = diff/d[..., None]
    _, H1, _ = _h(k, d)
    dG_dz = (0.25j*k*H1/1.0)[..., None]*e                       # (M,B,2)
    w = (np.conj(r_obs)[:, None]*cZ[None, :])                    # (M,B)
    dZ += 2*np.real(np.sum(s_obs*w[..., None]*dG_dz, axis=0))
    # --- BC rows with equivalent sources: g = n . dG/dr(col, z) = -(j/4) k H1(kd) (n.e),  e = (col - z)/d
    diff = col[:, None, :] - Z[None, :, :]; d = np.linalg.norm(diff, axis=-1); e = diff/d[..., None]
    H0, H1, H1p = _h(k, d); ne = np.einsum('qd,qsd->qs', n, e)
    dg_dn = (-0.25j*k*H1)[..., None]*e                                                   # (Nc,B,2)
    dg_dcol = (-0.25j*k) * ((k*H1p*ne)[..., None]*e + (H1/d)[..., None]*(n[:, None, :] - ne[..., None]*e))
    if robin: dg_dcol = dg_dcol + (-1j*k*bq)[:, None, None]*(-0.25j*k*H1)[..., None]*e        # -j k beta dG/dcol
    w = (np.conj(r_bc)[:, None]*cZ[None, :])                                            # (Nc,B)
    dn += 2*np.real(np.sum(s_bc*w[..., None]*dg_dn, axis=1)); dcol += 2*np.real(np.sum(s_bc*w[..., None]*dg_dcol, axis=1))
    dZ += 2*np.real(np.sum(s_bc*w[..., None]*(-dg_dcol), axis=0))
    # --- BC rows with the direct source (z = src fixed): same formulas, coefficient beta
    diff = col - src; d = np.linalg.norm(diff, axis=-1); e = diff/d[:, None]
    H0, H1, H1p = _h(k, d); ne = np.einsum('qd,qd->q', n, e)
    dg_dn = (-0.25j*k*H1)[:, None]*e
    dg_dcol = (-0.25j*k)*((k*H1p*ne)[:, None]*e + (H1/d)[:, None]*(n - ne[:, None]*e))
    if robin: dg_dcol = dg_dcol + (-1j*k*bq)[:, None]*(-0.25j*k*H1)[:, None]*e
    w = np.conj(r_bc)*beta
    dn += 2*np.real(s_bc*w[:, None]*dg_dn); dcol += 2*np.real(s_bc*w[:, None]*dg_dcol)
    # --- wedge columns (constant field at mics; BC rows depend on col and n): d/dn = grad, d/dcol by central differences
    if extra is not None:
        Gq = extra.grad(col)                                                             # (Nc,nx,2)
        w = np.conj(r_bc)[:, None]*cX[None, :]                                           # (Nc,nx)
        dn += 2*np.real(np.sum(s_bc*w[..., None]*Gq, axis=1))
        eps = 1e-6
        for dd in range(2):
            ev = np.zeros(2); ev[dd] = eps
            dgrad = (np.einsum('nbd,nd->nb', extra.grad(col + ev), n) - np.einsum('nbd,nd->nb', extra.grad(col - ev), n))/(2*eps)
            if robin: dgrad = dgrad + (-1j*k*bq)[:, None]*(extra.field(col + ev) - extra.field(col - ev))/(2*eps)
            dcol[:, dd] += 2*np.real(np.sum(s_bc*w*dgrad, axis=1))
    return dZ, dcol, dn


# ----------------------------------------------------------------------------- full step: J and dJ/dparams for a list of frequencies
def forward_backward(phi, cfgs, mics, p_obs_list, geoms=None, want_grad=True, beta_fn=None, sampling_grad=None, fd_h=1e-5):
    """returns J_total (float), per-frequency J (list), grads (list of tensors like phi.params), geoms.
    beta_fn(col_np) -> torch complex (Nc,) wall admittance at the collocation points, built from tensors in phi.params
    (piecewise constant per wall: the wall assignment carries no gradient). None = rigid.
    sampling_grad: None = straight-through projection (normal motion of the sample points only; exact at fixed sampling);
    "fd" = finite differences of the whole sampling map (Z, col, n) w.r.t. each geometry parameter (phi.geom_params), contracted
    with the adjoint dJ/dZ, dJ/dcol, dJ/dn -> the gradient of J as actually evaluated (includes the tangential sliding of the
    resampled points).  Needs phi.frozen (continuous sampling); switched on here if it is None.
    "torch" = the same gradient through the analytic sampling map (phi.geometry_t, lib/tsampler.py): one backward instead of
    one geometry() per parameter; for SDF residuals / networks with many coefficients."""
    if sampling_grad in ("fd", "torch") and phi.frozen is None: phi.frozen = {}
    if geoms is None: geoms = [phi.geometry_t(cfg) if sampling_grad == "torch" else phi.geometry(cfg) for cfg in cfgs]
    J_tot, Js = 0.0, []
    gfd = [torch.zeros_like(p) for p in phi.params]
    for p in phi.params: p.grad = None
    for cfg, p_obs, g in zip(cfgs, p_obs_list, geoms):
        bt = None if beta_fn is None else beta_fn(g["col"])
        A, bb, s_obs, s_bc = assemble(cfg, mics, p_obs, g, beta_col=None if bt is None else bt.detach().numpy()); c, r, J = solve(A, bb, cfg.lam_reg)
        e0 = float(np.sum(np.abs(p_obs)**2))*s_obs**2                     # normalise by scaled observation energy
        J_tot += J/e0; Js.append(J/e0)
        if not want_grad: continue
        dZ, dcol, dn = [x/e0 for x in dJ_dgeometry(cfg, mics, g, c, r, s_obs, s_bc)]
        lam = cfg.wavelength
        if sampling_grad == "fd":
            # finite differences of the sampling map (frozen counts -> continuous), contracted with the adjoint
            idxs = range(len(phi.params)) if phi.geom_params is None else phi.geom_params
            for pi in idxs:
                p = phi.params[pi]
                for flat in range(p.numel()):
                    with torch.no_grad(): p.view(-1)[flat] += fd_h
                    try: g1 = phi.geometry(cfg)
                    finally:
                        with torch.no_grad(): p.view(-1)[flat] -= fd_h
                    if len(g1["Z"]) != len(g["Z"]) or len(g1["col"]) != len(g["col"]): continue      # topology/count changed: no contribution (rare)
                    gfd[pi].view(-1)[flat] += (np.sum(dZ*(g1["Z"] - g["Z"])) + np.sum(dcol*(g1["col"] - g["col"])) + np.sum(dn*(g1["n"] - g["n"])))/fd_h
            S = torch.zeros((), dtype=torch.float64)
        elif sampling_grad == "torch":
            # analytic sampling map (tsampler): the sample tensors carry the autograd graph to phi.params
            S = torch.sum(torch.as_tensor(dZ)*g["Zt"]) + torch.sum(torch.as_tensor(dcol)*g["colt"]) + torch.sum(torch.as_tensor(dn)*g["nt"])
        else:
            # straight-through projection (first-order implicit derivative) and differentiable normals
            def proj(P_np, level):
                P = torch.as_tensor(P_np, dtype=torch.float64).requires_grad_(True)
                y = phi.phi_fn(P); gr, = torch.autograd.grad(y, P, torch.ones_like(y), create_graph=True)
                Pt = P - ((y - level)/torch.clamp(torch.sum(gr*gr, 1), min=1e-12))[:, None]*gr
                return Pt, gr
            Zt, _ = proj(g["Z"], cfg.delta_frac*lam); colt, gr = proj(g["col"], 0.0)
            nt = gr/torch.clamp(torch.sqrt(torch.sum(gr*gr, 1, keepdim=True)), min=1e-6)
            S = torch.sum(torch.as_tensor(dZ)*Zt) + torch.sum(torch.as_tensor(dcol)*colt) + torch.sum(torch.as_tensor(dn)*nt)
        if bt is not None:
            gb = g["dJ_dbeta"]/e0; S = S + torch.sum(torch.as_tensor(np.real(gb))*bt.real + torch.as_tensor(np.imag(gb))*bt.imag)
        if S.requires_grad: S.backward(retain_graph=(sampling_grad == "torch"))
    grads = [None if p.grad is None else torch.nan_to_num(p.grad.detach().clone(), nan=0.0, posinf=0.0, neginf=0.0) for p in phi.params]   # a single degenerate sample point must not poison the sum
    if sampling_grad == "fd": grads = [(torch.zeros_like(p) if gr is None else gr) + gf for p, gr, gf in zip(phi.params, grads, gfd)]
    return J_tot, Js, grads, geoms


def completion_nmse(phi, cfgs, mics, p_obs_list, pin, p_gt_list, mask, geoms=None):
    from corner_basis import solve_esm_aug
    if geoms is None: geoms = [phi.geometry(cfg) for cfg in cfgs]
    out = []
    for cfg, p_obs, g, gt in zip(cfgs, p_obs_list, geoms, p_gt_list):
        est, _, _, _ = solve_esm_aug(cfg, mics, p_obs, g["Z"], g["col"], g["n"], g["extra"])
        out.append(float(b.nmse_db(est(pin)[mask], gt[mask])))
    return out


# ----------------------------------------------------------------------------- torch SDF building blocks
def box_sdf_t(p, x0, y0, x1, y1):
    """exact box SDF with a well-defined gradient ON the walls: outside-corner region uses the norm,
    everywhere else the max of the two half-plane distances (gradient = wall normal)."""
    c = torch.stack([(x0 + x1)/2, (y0 + y1)/2]); hh = torch.stack([(x1 - x0)/2, (y1 - y0)/2])
    q = (p - c).abs() - hh
    corner = (q[..., 0] > 0) & (q[..., 1] > 0)
    qp = torch.clamp(q, min=0)
    outside = torch.sqrt(torch.sum(qp*qp, -1) + 1e-30)
    return torch.where(corner, outside, torch.maximum(q[..., 0], q[..., 1]))


def lroom_sdf_t(p, Lx, Ly, cx, cy):
    z = torch.zeros((), dtype=p.dtype)
    return torch.minimum(box_sdf_t(p, z, z, Lx, cy), box_sdf_t(p, z, z, cx, Ly))


def disc_room_phi(theta):
    """known shoebox 4x6 with a disc pillar; theta = tensor (cx, cy, r) with requires_grad"""
    def phi(p):
        z = torch.zeros((), dtype=p.dtype)
        room = box_sdf_t(p, z, z, torch.tensor(4.0, dtype=p.dtype), torch.tensor(6.0, dtype=p.dtype))
        obj = torch.linalg.norm(p - theta[:2].to(p.dtype), dim=-1) - theta[2].to(p.dtype)
        return torch.maximum(room, -obj)
    return phi


def rect_robin_model(theta, betas):
    """Rectangle (x0, y0, x1, y1) = theta (tensor, requires_grad) with one complex admittance per wall,
    betas = (4, 2) real tensor [[Re, Im] ...] in the order bottom (y=y0), right (x=x1), top (y=y1), left (x=x0)
    (same order as realroom.rooms_real.make_rect).  Returns (phi_fn, beta_fn, params)."""
    def phi(p): return box_sdf_t(p, theta[0], theta[1], theta[2], theta[3])
    def beta_fn(col_np):
        x0, y0, x1, y1 = theta.detach().numpy(); col = np.atleast_2d(col_np)
        d = np.stack([np.abs(col[:, 1] - y0), np.abs(col[:, 0] - x1), np.abs(col[:, 1] - y1), np.abs(col[:, 0] - x0)], 1)
        wid = torch.as_tensor(np.argmin(d, axis=1))
        return torch.complex(betas[wid, 0], betas[wid, 1])
    return phi, beta_fn, [theta, betas]


def rbox_sdf_t(p, cx, cy, hw, hh, rf=0.10):
    """axis-aligned box with filleted corners (radius rf), exact SDF (same as inverse.scene.obj_sdf 'rbox')"""
    rf = torch.minimum(torch.minimum(torch.as_tensor(rf, dtype=p.dtype), hw), hh)
    d = (p - torch.stack([cx, cy])).abs() - torch.stack([hw - rf, hh - rf])
    return torch.sqrt(torch.sum(torch.clamp(d, min=0)**2, -1) + 1e-30) + torch.clamp(torch.maximum(d[..., 0], d[..., 1]), max=0) - rf


def rect_objs_robin_model(theta, betas, disc, rbox):
    """Rectangle + per-wall admittance (as rect_robin_model) + a rigid disc (cx, cy, r) + a rigid filleted box (cx, cy, hw, hh),
    all unknown.  beta = 0 on the objects.  Returns (phi_fn, beta_fn, params)."""
    def phi(p):
        room = box_sdf_t(p, theta[0], theta[1], theta[2], theta[3])
        o1 = torch.linalg.norm(p - disc[:2], dim=-1) - disc[2]; o2 = rbox_sdf_t(p, rbox[0], rbox[1], rbox[2], rbox[3])
        return torch.maximum(room, -torch.minimum(o1, o2))
    def beta_fn(col_np):
        x0, y0, x1, y1 = theta.detach().numpy(); col = np.atleast_2d(col_np); dn, rn = disc.detach().numpy(), rbox.detach().numpy()
        dw = np.stack([np.abs(col[:, 1] - y0), np.abs(col[:, 0] - x1), np.abs(col[:, 1] - y1), np.abs(col[:, 0] - x0)], 1)
        d1 = np.abs(np.linalg.norm(col - dn[:2], axis=1) - dn[2]); q = np.abs(col - rn[:2]) - rn[2:]; d2 = np.abs(np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(np.maximum(q[:, 0], q[:, 1]), 0))
        wid = torch.as_tensor(np.argmin(dw, axis=1)); on_obj = torch.as_tensor(np.minimum(d1, d2) < dw.min(1))
        bt = torch.complex(betas[wid, 0], betas[wid, 1]); return torch.where(on_obj, torch.zeros_like(bt), bt)
    return phi, beta_fn, [theta, betas, disc, rbox]


def rect_scene_model(theta, betas, objs):
    """Rectangle + per-wall admittance + any number of rigid objects, objs = list of ("disc", tensor(cx, cy, r)) /
    ("rbox", tensor(cx, cy, hw, hh)).  Generalises rect_objs_robin_model.  Returns (phi_fn, beta_fn, params)."""
    def phi(p):
        room = box_sdf_t(p, theta[0], theta[1], theta[2], theta[3])
        if not objs: return room
        o = [torch.linalg.norm(p - t[:2], dim=-1) - t[2] if k == "disc" else rbox_sdf_t(p, t[0], t[1], t[2], t[3]) for k, t in objs]
        om = o[0]
        for oi in o[1:]: om = torch.minimum(om, oi)
        return torch.maximum(room, -om)
    def beta_fn(col_np):
        x0, y0, x1, y1 = theta.detach().numpy(); col = np.atleast_2d(col_np)
        dw = np.stack([np.abs(col[:, 1] - y0), np.abs(col[:, 0] - x1), np.abs(col[:, 1] - y1), np.abs(col[:, 0] - x0)], 1)
        wid = torch.as_tensor(np.argmin(dw, axis=1)); bt = torch.complex(betas[wid, 0], betas[wid, 1])
        if not objs: return bt
        do = []
        for k, t in objs:
            tn = t.detach().numpy()
            if k == "disc": do.append(np.abs(np.linalg.norm(col - tn[:2], axis=1) - tn[2]))
            else: q = np.abs(col - tn[:2]) - tn[2:]; do.append(np.abs(np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(np.maximum(q[:, 0], q[:, 1]), 0)))
        on_obj = torch.as_tensor(np.min(do, axis=0) < dw.min(1)); return torch.where(on_obj, torch.zeros_like(bt), bt)
    return phi, beta_fn, [theta, betas] + [t for _, t in objs]


# ----------------------------------------------------------------------------- phase-less (magnitude-only) observations
def phaseless_targets(cfg, mics, y, g, beta_col, phase, iters=2):
    """Magnitude-only data y = |p_obs|.  Returns complex targets y*exp(j*phase) whose phase is re-assigned from the
    model's own prediction (Gerchberg-Saxton alternation, warm-started from `phase`).  At the fixed point the complex
    residual p - y e^{j arg p} equals the gradient of sum (|p| - y)^2, so forward_backward with these targets returns the
    exact value and adjoint gradient of the magnitude loss (holding the targets fixed), see realroom/README 5-3."""
    for _ in range(iters):
        pt = y*np.exp(1j*phase)
        A, bb, s_obs, s_bc = assemble(cfg, mics, pt, g, beta_col=beta_col); c, r, J = solve(A, bb, cfg.lam_reg)
        phase = np.angle((A[:len(mics)] @ c)/s_obs)
    return y*np.exp(1j*phase), phase


# ----------------------------------------------------------------------------- band-energy (frequency-averaged, phase-less) observations
def bandenergy_targets(cfgs, mics, yb, geoms, beta_cols, targets, iters=2):
    """Band-energy data yb_m = sqrt(mean_f |p_obs_m(f)|^2) over the frequencies in cfgs (phase AND spectral shape discarded,
    one real number per microphone).  targets = per-frequency complex warm-start targets.  Each pass solves every frequency
    with the current targets, reads the model field p_m(f) at the mics and rescales it per mic so that its band rms equals
    yb_m (the model's own phase and spectral shape are kept).  At the fixed point the residual p - t = p (1 - yb/sqrt(E))
    equals Nf * d/dp* of sum_m (sqrt(E_m) - yb_m)^2 with E_m = mean_f |p_m(f)|^2, so forward_backward with these targets
    returns the adjoint gradient of the band-rms-amplitude loss (same device as phaseless_targets)."""
    for _ in range(iters):
        ph = []
        for cfg, g, bc, t in zip(cfgs, geoms, beta_cols, targets):
            A, bb, s_obs, s_bc = assemble(cfg, mics, t, g, beta_col=bc); c, r, J = solve(A, bb, cfg.lam_reg)
            ph.append((A[:len(mics)] @ c)/s_obs)
        P = np.array(ph); E = np.sqrt(np.mean(np.abs(P)**2, axis=0))                     # (Nf,M), band rms per mic
        targets = [p*(yb/np.maximum(E, 1e-12)) for p in P]
    return targets

# 3-D equivalent source method for the shoebox room with ONE RIGID OBJECT OF UNKNOWN SHAPE (3-D counterpart of 06_identification 5-4 (b)(d)).
# The object surface is star-shaped about a centre c:   x(u) = c + rho(u) u,  u on the unit sphere,
#   rho(u) = r + psi(u)              psi = residual: "nn" (MLP of u, ../12_3d_bump/esm3d_res.ResidualMLP3, last layer zero -> starts as the sphere)
#                                                    or "sh" (real spherical harmonics of degree 2..L, the 3-D version of the 2-D Fourier residual;
#                                                    degrees 0 and 1 are left out because they duplicate r and c)
#   rho(u) = rounded box             "shape": the true form with centre and side lengths unknown (edge radius and rotation told), shape3d.rho_t
#   rho(u) = r                       "sphere": no residual
# Collocation points: Fibonacci directions u_i, x_i = c + rho(u_i) u_i; outward normal of the object n ~ u - (I - u u^T) grad_u rho / rho (exact for
# any star-shaped surface, autograd); area per point (4 pi / N) rho^2 / (n . u).  Sources: c + (1 - frac) rho(u_j) u_j inside the object.
# Walls, Green function, likelihood, leave-one-out reconstruction: ../09_3d_shoebox/esm3d.py, ../15_3d_object/esm3d_obj.py.
import math
import numpy as np, torch
import sys as _sys; from pathlib import Path as _Path
_H = _Path(__file__).resolve().parent
for _p in (_H.parent/"09_3d_shoebox", _H.parent/"15_3d_object", _H.parent/"12_3d_bump"): _sys.path.insert(0, str(_p))
import esm3d as E, esm3d_obj as EO, esm3d_res as ER
import shape3d as S
RD, CD = E.RD, E.CD; sphere_dirs = EO.sphere_dirs; fit_loo = EO.fit_loo


class SHBasis:
    """real spherical harmonics of degree lmin..L as functions of the unit vector u (differentiable in u): monomials of degree <= L restricted
    to the sphere, minus their projection on degree < lmin, orthonormalised on a dense Fibonacci lattice (mean of each basis function^2 = 1)"""
    def __init__(self, L=6, lmin=2, n_fit=6000, device="cpu"):
        self.ex = [(a, b, L_ - a - b) for L_ in range(L + 1) for a in range(L_ + 1) for b in range(L_ + 1 - a)]
        self.lo = [e for e in self.ex if sum(e) < lmin]; U = sphere_dirs(n_fit).numpy()
        Mon = self._mon_np(U, self.ex); Lo = self._mon_np(U, self.lo); C = np.linalg.lstsq(Lo, Mon, rcond=None)[0]; Res = Mon - Lo @ C
        u_, s_, vt = np.linalg.svd(Res, full_matrices=False); r = (L + 1)**2 - lmin**2; assert s_[r - 1] > 1e-8*s_[0] and (r == len(s_) or s_[r] < 1e-8*s_[0]), (s_[r - 2:r + 2], r)
        T = vt[:r].T/s_[:r]*math.sqrt(n_fit); self.n = r
        self.C = torch.tensor(C, dtype=RD, device=device); self.T = torch.tensor(T, dtype=RD, device=device)
    @staticmethod
    def _mon_np(U, ex): return np.stack([U[:, 0]**a*U[:, 1]**b*U[:, 2]**c for a, b, c in ex], 1)
    def _mon(self, U, ex): return torch.stack([U[:, 0]**a*U[:, 1]**b*U[:, 2]**c for a, b, c in ex], 1)
    def __call__(self, U): return (self._mon(U, self.ex) - self._mon(U, self.lo) @ self.C) @ self.T


class ObjectModel:
    """kind: "sphere" | "nn" | "sh" | "shape";  params: skel (c, r) or (c, half) and the residual parameters (list `res_params`)"""
    def __init__(self, kind, c0, r0, device, pe=4, width=64, depth=3, s_out=0.10, L=6, edge_r=0.1, deg=0.0, seed=0):
        self.kind, self.dev, self.edge_r, self.deg = kind, device, edge_r, deg
        if kind == "shape": self.skel = torch.tensor([*c0, r0, r0, r0], dtype=RD, device=device).requires_grad_(True)       # centre + half side lengths
        else: self.skel = torch.tensor([*c0, r0], dtype=RD, device=device).requires_grad_(True)                             # centre + radius
        self.net, self.sh, self.res_params = None, None, []
        if kind == "nn": self.net = ER.ResidualMLP3(pe=pe, width=width, depth=depth, s_out=s_out, seed=seed, device=device); self.res_params = self.net.params
        if kind == "sh": self.sh = SHBasis(L=L, device=device); self.a = torch.zeros(self.sh.n, dtype=RD, device=device).requires_grad_(True); self.res_params = [self.a]
    @property
    def params(self): return self.res_params                                     # for ER.StepCap
    def n_res(self): return sum(p.numel() for p in self.res_params)
    def centre(self): return self.skel[:3]
    def psi(self, U):
        if self.kind == "nn": return self.net(U)
        if self.kind == "sh": return self.sh(U) @ self.a
        return torch.zeros(len(U), dtype=RD, device=U.device)
    def rho(self, U):
        if self.kind == "shape": return S.rho_t(U, self.skel[:3], self.skel[3:], self.edge_r, self.deg)
        return self.skel[3] + self.psi(U)
    def surface(self, U):
        """-> points x (N,3), outward normals of the OBJECT (N,3), area per point (N,), rho (N,); differentiable in the parameters"""
        outer = torch.is_grad_enabled()
        if self.kind == "shape":                         # true form: normal from the gradient of its signed distance (exact; rho_t only has exact first derivatives)
            with torch.enable_grad():
                r = self.rho(U.detach()); x = self.skel[:3] + r[:, None]*U.detach(); xin = x if x.requires_grad else x.detach().requires_grad_(True)
                g, = torch.autograd.grad(S.sdf_t(xin, self.skel[:3], self.skel[3:], self.edge_r, self.deg).sum(), xin, create_graph=outer)
            if not outer: r, x, g = r.detach(), x.detach(), g.detach()
            n = g/torch.linalg.norm(g, dim=1, keepdim=True); return x, n, (4*math.pi/len(U))*r*r/(n*U.detach()).sum(-1), r
        with torch.enable_grad():
            Uv = U.detach().clone().requires_grad_(True); r = self.rho(Uv); g, = torch.autograd.grad(r.sum(), Uv, create_graph=outer, allow_unused=True)
            if g is None: g = torch.zeros_like(Uv)
        if not outer: r, g = r.detach(), g.detach()
        Uc = U.detach(); gt = g - (g*Uc).sum(-1, keepdim=True)*Uc; n = Uc - gt/r[:, None]; n = n/torch.linalg.norm(n, dim=1, keepdim=True)
        return self.skel[:3] + r[:, None]*Uc, n, (4*math.pi/len(U))*r*r/(n*Uc).sum(-1), r
    def points(self, Us, Uc, frac):
        """-> sources inside (Ns,3), collocation points (Nc,3), normals pointing INTO the object (= outward normals of the air domain), areas"""
        x, n, a, _ = self.surface(Uc); rs = self.rho(Us); return self.skel[:3] + (1 - frac)*rs[:, None]*Us, x, -n, a


def blocks(theta, betas, opts, k, mics, src, sp_s, sp_c, delta, obj_rel=1.0):
    """A_obs (M, N_s + 1), A_bc (N_c, N_s + 1) (rows area-weighted), sources Z; opts = ObjectModel.points(...) or None (object ignored);
    obj_rel: extra factor on the object's boundary rows (object weight / wall weight; 1 = the same weight as the walls)"""
    Z, _, _ = E.face_points(theta, sp_s, offset=delta); col, n, fid = E.face_points(theta, sp_c); bt = torch.complex(betas[fid, 0], betas[fid, 1]); a = EO.face_areas(theta, fid)
    if opts is not None:
        Zo, co, no, ao = opts; Z = torch.cat([Z, Zo]); col = torch.cat([col, co]); n = torch.cat([n, no]); bt = torch.cat([bt, torch.zeros(len(co), dtype=CD, device=bt.device)]); a = torch.cat([a, ao])
    w = torch.sqrt(a/a.mean()).to(CD)[:, None]
    if opts is not None and obj_rel != 1.0: w = w*torch.cat([torch.ones(len(col) - len(opts[1]), 1, dtype=CD, device=w.device), torch.full((len(opts[1]), 1), obj_rel, dtype=CD, device=w.device)])
    return torch.cat([E.G(mics, Z, k), E.G(mics, src, k)], 1), w*torch.cat([E.bc_rows(col, n, Z, k, bt), E.bc_rows(col, n, src, k, bt)], 1), Z


def bvp_field(theta, betas, opts, k, pts, src, geo, reg=1e-8):
    """forward problem (boundary condition only, unit source) -> total field at pts, (Z, q, relative BC residual)"""
    A_obs, A_bc, Z = blocks(theta, betas, opts, k, pts, src, *geo); Nc = A_bc.shape[0]; s = 1.0/(abs(k)*math.sqrt(Nc))
    q = E.solve_reg(s*A_bc[:, :-1], -s*A_bc[:, -1], reg); r = float(torch.linalg.norm(A_bc[:, :-1] @ q + A_bc[:, -1])/torch.linalg.norm(A_bc[:, -1])); return A_obs[:, :-1] @ q + A_obs[:, -1], (Z, q, r)


_TRUTH = {}
def shape_metrics(om, spec, U):
    """surface error of the model against the true rounded box: |true signed distance| at the model's surface points (RMS, max) [mm],
    centroid and volume of the star-shaped model ((3/4) int rho^4 u / int rho^3, (1/3) int rho^3 over the sphere) vs the truth.
    Computed on the device of the model; one device -> host copy of five numbers."""
    key = (spec, str(U.device))
    if key not in _TRUTH:
        s = S.parse(spec); _TRUTH[key] = (torch.tensor(s["c"], dtype=RD, device=U.device), torch.tensor(s["size"]/2, dtype=RD, device=U.device), s["r"], s["deg"], S.volume(spec))
    ct, ht, r_e, deg, V = _TRUTH[key]
    with torch.no_grad():
        x, _, _, r = om.surface(U); d = S.sdf_t(x, ct, ht, r_e, deg).abs(); w = 4*math.pi/len(U); c = om.skel[:3]
        vol = w*(r**3).sum()/3; cen = c + 0.75*(w*((r**4)[:, None]*U).sum(0))/(w*(r**3).sum())
        v = torch.stack([1e3*torch.sqrt((d*d).mean()), 1e3*d.max(), 100*(vol/V - 1), 1e3*torch.linalg.norm(cen - ct), 1e3*torch.linalg.norm(c - ct)]).tolist()
    return dict(zip(("surf_rms_mm", "surf_max_mm", "vol_err_pct", "centroid_err_mm", "centre_err_mm"), v))


class StepCapGPU:
    """trust region on psi as ../12_3d_bump/esm3d_res.StepCap (max |delta psi| on the reference points <= cap after each step, at most two
    rescalings, the second accepted within 1.2 cap), but without any device -> host copy: the rescaling factors are computed on the device and
    always applied (factor 1 when the step is inside the region).  n_capped is a device tensor."""
    def __init__(self, om, cap): self.om, self.cap = om, cap; self.n = 0; self.n_capped = torch.zeros((), dtype=torch.int64, device=om.skel.device)
    def before(self, fn):
        with torch.no_grad(): self.fn = fn; self.psi0 = fn(); self.p0 = [p.detach().clone() for p in self.om.params]
    def _scale(self, a):
        for p, q in zip(self.om.params, self.p0): p.copy_(q + a*(p - q))
    def after(self):
        with torch.no_grad():
            self.n += 1; d = (self.fn() - self.psi0).abs().max(); fin = torch.isfinite(d); over = (~fin) | (d > self.cap)
            self._scale(torch.where(over, torch.where(fin, self.cap/d, torch.zeros_like(d)), torch.ones_like(d)))
            d2 = (self.fn() - self.psi0).abs().max(); again = over & (d2 > 1.2*self.cap)
            self._scale(torch.where(again, torch.where(torch.isfinite(d2), self.cap/d2, torch.zeros_like(d2)), torch.ones_like(d2)))
            self.n_capped += over.to(torch.int64)


def fit_loo_gpu(A_obs, A_bc, y, k, F, reg=1e-10, weights=EO.W_CAND):
    """= ../15_3d_object/esm3d_obj.fit_loo (boundary-condition weight chosen by leave-one-microphone-out), all candidate weights in one batch
    on the device -> field at the output points, index of the chosen weight (device tensor)"""
    M, (Nc, N) = A_obs.shape[0], A_bc.shape; s_bc = 1.0/(abs(k)*math.sqrt(Nc)); dev = A_obs.device
    R = torch.linalg.qr(torch.cat([s_bc*A_bc, math.sqrt(reg)*torch.eye(N, dtype=CD, device=dev)], 0), mode="r").R
    X = torch.linalg.solve_triangular(R.mH, A_obs.mH, upper=False); Sm = (X.mH @ X)/M; b = y/math.sqrt(M)
    w2 = torch.tensor(weights, dtype=RD, device=dev)**2; Ainv = torch.linalg.inv(Sm[None] + w2[:, None, None]*torch.eye(M, dtype=CD, device=dev)[None])
    a = Ainv @ b; loo = (a.abs()/torch.real(torch.diagonal(Ainv, dim1=1, dim2=2))).pow(2).mean(1); i = torch.argmin(loo)
    c = torch.linalg.solve_triangular(R, (X @ a[i])[:, None], upper=True)[:, 0]/math.sqrt(M); return F @ c, i

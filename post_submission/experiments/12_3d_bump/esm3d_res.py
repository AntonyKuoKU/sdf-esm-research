# 3-D equivalent source method for the shoebox with a RESIDUAL on the walls: wall surface = box face pushed into the room by psi.
# 3-D counterpart of the 2-D hybrid SDF  phi = phi_skeleton(theta) + gate * psi(u; w)  (lib/tsampler.py, lib/nnres.py).
#   collocation : grid points P of the box face (esm3d.face_points), moved to  X = P - psi(P) n   (n = outward normal of the face)
#   normal      : n + grad_t psi, normalised  (grad_t = in-plane gradient, by autograd; second-order graph kept for the optimisation)
#   sources     : unchanged, on the faces of the box inflated by delta
#   gate        : psi is multiplied by a smooth step of the in-plane distance to the nearest edge of the face (0 within r_in, 1 beyond r0),
#                 so that the faces still meet along the edges of the box
# psi_fn(P, fid, theta) -> (N,) heights in metres, positive INTO the room.  Imports Green function, likelihood and solvers from esm3d.
import math
import torch
import sys as _sys; from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent, _Path(__file__).resolve().parent.parent/"09_3d_shoebox"):
    if (_p/"esm3d.py").exists(): _sys.path.insert(0, str(_p)); break
import esm3d as E
RD, CD = E.RD, E.CD


def bump_profile(rho, W, a):
    """C-infinity bump a exp(1 - 1 / (1 - (rho / W)^2)) (0 for rho >= W), as lib/rooms_hybrid.bump_profile"""
    u2 = (rho/W)**2; m = u2 < 1; return torch.where(m, a*torch.exp(1.0 - 1.0/(1.0 - torch.where(m, u2, torch.zeros_like(u2)))), torch.zeros_like(u2))


def true_features(feats):
    """psi_fn of the true room: feats = [(face, c1, c2, W, a), ...] as in fem3d_bump.py (world coordinates)"""
    def psi(P, fid, theta):
        out = torch.zeros(len(P), dtype=RD, device=P.device)
        for f, c1, c2, W, a in feats:
            i, j = [q for q in range(3) if q != int(f)//2]; out = out + torch.where(fid == int(f), bump_profile(torch.sqrt((P[:, i] - c1)**2 + (P[:, j] - c2)**2 + 1e-30), W, a), torch.zeros_like(out))
        return out
    return psi


def edge_distance(P, fid, theta):
    """in-plane distance of the face points to the nearest edge of their face"""
    lo, hi = theta[:3], theta[3:]; d = torch.minimum(P - lo, hi - P); ax = torch.div(fid, 2, rounding_mode="floor")
    d = d.masked_fill(torch.nn.functional.one_hot(ax, 3).bool(), float("inf")); return d.min(1).values


def gate(d, r_in=0.10, r0=0.30):
    t = ((d - r_in)/(r0 - r_in)).clamp(0, 1); return t*t*t*(t*(6*t - 15) + 10)                              # smootherstep


def surface_points(theta, spacing, psi_fn, gate_r=None, create_graph=True):
    """-> collocation points on the deformed walls (N, 3), unit outward normals (N, 3), face index (N,), heights psi (N,), base points P"""
    P, n, fid = E.face_points(theta, spacing)
    if psi_fn is None: return P, n, fid, torch.zeros(len(P), dtype=RD, device=P.device), P
    outer = torch.is_grad_enabled()
    with torch.enable_grad():                                   # the normal needs grad psi even when the caller runs under no_grad
        if not P.requires_grad: P = P.detach().clone().requires_grad_(True)
        psi = psi_fn(P, fid, theta)
        if gate_r is not None: psi = psi*gate(edge_distance(P, fid, theta), *gate_r)
        g, = torch.autograd.grad(psi.sum(), P, create_graph=create_graph and outer)
    if not outer: P, psi, g = P.detach(), psi.detach(), g.detach()
    gt = g - (g*n).sum(-1, keepdim=True)*n; nn = n + gt
    return P - psi[:, None]*n, nn/torch.linalg.norm(nn, dim=1, keepdim=True), fid, psi, P


SRC_FOLLOW = False       # True: the equivalent sources move outward with a dent (see blocks); set by the callers (--src_follow 1)


def blocks(theta, betas, k, mics, src, sp_s, sp_c, delta, psi_fn=None, gate_r=None, create_graph=True):
    """A_obs (M, N_s + 1), A_bc (N_c, N_s + 1), unscaled; last column = the real source.  -> A_obs, A_bc, (Z, collocation points, psi)
    The equivalent sources lie on the box inflated by delta.  With SRC_FOLLOW, a source behind a dent (psi < 0 at its foot point on the wall)
    is moved outward by -psi, so that it stays delta behind the wall; otherwise a dent deeper than delta would contain sources."""
    Z, nz, fz = E.face_points(theta, sp_s, offset=delta)
    if SRC_FOLLOW and psi_fn is not None:
        foot = Z - delta*nz; pz = psi_fn(foot, fz, theta)
        if gate_r is not None: pz = pz*gate(edge_distance(foot, fz, theta), *gate_r)
        Z = Z + torch.relu(-pz)[:, None]*nz
    col, n, fid, psi, _ = surface_points(theta, sp_c, psi_fn, gate_r, create_graph); bt = torch.complex(betas[fid, 0], betas[fid, 1])
    return torch.cat([E.G(mics, Z, k), E.G(mics, src, k)], 1), torch.cat([E.bc_rows(col, n, Z, k, bt), E.bc_rows(col, n, src, k, bt)], 1), (Z, col, psi)


def bvp_field(theta, betas, k, pts, src, geo, psi_fn=None, gate_r=None, reg=1e-8):
    """forward problem: equivalent sources from the boundary condition alone, unit source -> total field at pts, (Z, q, relative BC residual)"""
    A_obs, A_bc, (Z, col, psi) = blocks(theta, betas, k, pts, src, *geo, psi_fn=psi_fn, gate_r=gate_r, create_graph=False); A_obs, A_bc = A_obs.detach(), A_bc.detach()
    Nc = A_bc.shape[0]; s = 1.0/(abs(k)*math.sqrt(Nc)); q = E.solve_reg(s*A_bc[:, :-1], -s*A_bc[:, -1], reg)
    return A_obs[:, :-1] @ q + A_obs[:, -1], (Z, q, float(torch.linalg.norm(A_bc[:, :-1] @ q + A_bc[:, -1])/torch.linalg.norm(A_bc[:, -1])))


class ResidualMLP3:
    """psi(u) for u (N, 3) in the skeleton frame [-1, 1]^3 of the current box (3-D input version of lib/nnres.ResidualMLP):
    positional encoding with `pe` octaves (finest wavelength = side / 2^(pe-1)), tanh layers, last layer initialised to exactly zero
    (the model starts as the box), output scale s_out [m].  out: "linear" (unbounded) or "dsig" (two output units, bump channel minus
    dent channel, -a_min < psi < a_max, as 5-4 (h))."""
    def __init__(self, pe=6, width=64, depth=3, s_out=0.10, seed=0, out="linear", a_max=0.40, a_min=0.20, b0=-4.0, device="cpu"):
        g = torch.Generator().manual_seed(seed); self.pe, self.s_out, self.out, self.a_max, self.a_min, self.b0 = pe, s_out, out, a_max, a_min, b0
        dims = [3 + 6*pe] + [width]*depth + [2 if out == "dsig" else 1]; self.params = []
        for i in range(len(dims) - 1):
            W = torch.randn(dims[i + 1], dims[i], generator=g, dtype=RD)/math.sqrt(dims[i]); b = torch.zeros(dims[i + 1], dtype=RD)
            if i == len(dims) - 2: W.zero_()
            self.params += [W.to(device).requires_grad_(True), b.to(device).requires_grad_(True)]
        self.freqs = (2.0**torch.arange(pe, dtype=RD, device=device))*math.pi
    def n_params(self): return sum(p.numel() for p in self.params)
    def __call__(self, u):
        h = u if self.pe == 0 else torch.cat([u, torch.sin(u[..., None]*self.freqs).flatten(-2), torch.cos(u[..., None]*self.freqs).flatten(-2)], -1); L = len(self.params)//2
        for i in range(L):
            h = h @ self.params[2*i].T + self.params[2*i + 1]
            if i < L - 1: h = torch.tanh(h)
        h = self.s_out*h
        if self.out == "dsig": return self.a_max*torch.sigmoid(4.0*h[..., 0]/self.a_max + self.b0) - self.a_min*torch.sigmoid(4.0*h[..., 1]/self.a_min + self.b0)
        return h.squeeze(-1)
    def psi_fn(self):
        """psi_fn(P, fid, theta) for surface_points: input = position on the box surface in the frame of the current box"""
        return lambda P, fid, theta: self(2.0*(P - theta[:3])/(theta[3:] - theta[:3]) - 1.0)


def warm_step_lambda(warmup, step_size, gamma):
    """lr multiplier: linear warm-up over `warmup` iterations x StepLR(step_size, gamma)  (= lib/nnres.warm_step_lambda)"""
    return lambda it: min(1.0, (it + 1)/max(1, warmup))*gamma**(it//max(1, step_size))


class StepCap:
    """trust region in function space: after an optimiser step, shrink the parameter step so that max |delta psi| on the reference points
    stays below `cap` [m]  (= lib/nnres.StepCap; fn() returns psi on the reference points)"""
    def __init__(self, net, cap): self.net, self.cap, self.n_capped, self.n = net, cap, 0, 0
    def before(self, fn):
        with torch.no_grad(): self.fn = fn; self.psi0 = fn(); self.p0 = [p.detach().clone() for p in self.net.params]
    def after(self):
        with torch.no_grad():
            d = float((self.fn() - self.psi0).abs().max()); self.n += 1
            if math.isfinite(d) and d <= self.cap: return d, False
            for _ in range(2):
                a = 0.0 if not math.isfinite(d) else self.cap/d
                for p, q in zip(self.net.params, self.p0): p.copy_(q + a*(p - q))
                d = float((self.fn() - self.psi0).abs().max())
                if d <= 1.2*self.cap: break
            self.n_capped += 1; return d, True


W_CAND = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def fit_loo(A_obs, A_bc, y, k, F, reg=1e-10, weights=W_CAND):
    """estimation mode with the boundary-condition weight chosen by leave-one-microphone-out (as 10_3d_tolerance / 11_3d_lroom)
    -> field at the output points (F = field columns there), chosen weight"""
    M, (Nc, N) = A_obs.shape[0], A_bc.shape; s_bc = 1.0/(abs(k)*math.sqrt(Nc)); dev = A_obs.device
    R = torch.linalg.qr(torch.cat([s_bc*A_bc, math.sqrt(reg)*torch.eye(N, dtype=CD, device=dev)], 0), mode="r").R
    X = torch.linalg.solve_triangular(R.mH, A_obs.mH, upper=False); S = (X.mH @ X)/M; b = y/math.sqrt(M); I = torch.eye(M, dtype=CD, device=dev); best = (float("inf"), None, None)
    for w in weights:
        Ainv = torch.linalg.inv(S + w*w*I); a = Ainv @ b; loo = float((a.abs()/torch.real(torch.diagonal(Ainv))).pow(2).mean())
        if loo < best[0]: best = (loo, w, a)
    c = torch.linalg.solve_triangular(R, (X @ best[2])[:, None], upper=True)[:, 0]/math.sqrt(M); return F @ c, best[1]

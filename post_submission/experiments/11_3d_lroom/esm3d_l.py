# 3-D equivalent source method for the L-shaped room (L prism), in torch.  Extends 09_3d_shoebox/esm3d.py (Green function, boundary
# rows, marginal likelihood and solvers are imported from there); only the geometry is new.
#   model   : theta = (x0, y0, x1, y1, cx, cy, z0, z1); the room is [x0, x1] x [y0, y1] x [z0, z1] minus the notch x > cx, y > cy.
#             (cx, cy) is the re-entrant (270 degree) edge, parallel to z.
#   faces   : 0 x = x0 | 1 y = y0 | 2 x = x1 (y < cy) | 3 y = cy (x > cx) | 4 x = cx (y > cy) | 5 y = y1 (x < cx) | 6 floor | 7 ceiling
#   sources : on the faces of the L prism inflated by delta (every wall pushed outward: the two notch walls move INTO the notch)
#   edge    : optional extra source lines parallel to the re-entrant edge, inside the notch on its bisector, at distances
#             delta sqrt(2) ratio^j (j = 1..n) from the edge, with matching extra collocation points on the two notch walls
#             (fundamental solutions clustered toward the singular edge, as in the "lightning" solvers for corner singularities)
#   wedge   : optional singular functions of the re-entrant edge (3-D version of lib/corner_basis.py):
#                 J_nu(k_m r) cos(nu psi) {cos, sin}(kappa_m z),  nu = 2n/3,  kappa_m = m pi / L_z,  k_m = sqrt(k^2 - kappa_m^2)
#             (r, psi) = polar coordinates around the edge, psi = 0 on wall 4 and 3 pi / 2 on wall 3.  Each one satisfies the Helmholtz
#             equation exactly and the rigid condition on the two notch walls; nu = 2/3 carries the r^(2/3) edge singularity that
#             equivalent sources outside the room cannot represent.
import math, cmath
import numpy as np
import torch
from scipy.special import jv, jvp
import esm3d as E
RD, CD = E.RD, E.CD
NOMINAL = torch.tensor([0.0, 0.0, 4.0, 6.0, 2.0, 3.0, 0.0, 3.0], dtype=RD)          # fixes the NUMBER of sample points
OUT = torch.tensor([-1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0], dtype=RD)           # direction of each parameter when its wall moves outward
BETA_L = [0.01 + 0.0j, 0.03 + 0.03j, 0.10 + 0.05j, 0.02 + 0.01j, 0.05 + 0.0j, 0.015 + 0.02j, 0.04 + 0.02j, 0.02 + 0.0j]
SRC_L = (1.3, 2.1, 1.2); NF = 8


def patches(th):
    """rectangular patches: (face, axis, coordinate on that axis, (lo, hi) of the first other axis, (lo, hi) of the second, normal sign)"""
    x0, y0, x1, y1, cx, cy, z0, z1 = th
    return [(0, 0, x0, (y0, y1), (z0, z1), -1), (1, 1, y0, (x0, x1), (z0, z1), -1), (2, 0, x1, (y0, cy), (z0, z1), +1), (3, 1, cy, (cx, x1), (z0, z1), +1),
            (4, 0, cx, (cy, y1), (z0, z1), +1), (5, 1, y1, (x0, cx), (z0, z1), +1),
            (6, 2, z0, (x0, x1), (y0, cy), -1), (6, 2, z0, (x0, cx), (cy, y1), -1), (7, 2, z1, (x0, x1), (y0, cy), +1), (7, 2, z1, (x0, cx), (cy, y1), +1)]


def _grid(lo, hi, n, dev): return lo + (hi - lo)*(torch.arange(n, dtype=RD, device=dev) + 0.5)/n


def face_points(th, spacing, offset=0.0):
    """cell-centre points on the faces of the L prism pushed outward by `offset` -> points (N, 3), outward normals (N, 3), face index (N,)"""
    dev = th.device; out = OUT.to(dev); P, Nn, F = [], [], []
    for (fid, ax, val, ra, rb, sg), (_, _, _, na_, nb_, _) in zip(patches(th + offset*out), patches(NOMINAL + offset*OUT)):
        a, b = [i for i in range(3) if i != ax]; na, nb = max(2, math.ceil(float(na_[1] - na_[0])/spacing)), max(2, math.ceil(float(nb_[1] - nb_[0])/spacing))
        A, B = torch.meshgrid(_grid(ra[0], ra[1], na, dev), _grid(rb[0], rb[1], nb, dev), indexing="ij"); m = A.numel()
        cols = [None]*3; cols[a] = A.reshape(-1); cols[b] = B.reshape(-1); cols[ax] = val.expand(m); n = torch.zeros(3, dtype=RD, device=dev); n[ax] = float(sg)
        P.append(torch.stack(cols, 1)); Nn.append(n.expand(m, 3)); F.append(torch.full((m,), fid, device=dev))
    return torch.cat(P), torch.cat(Nn), torch.cat(F)


def edge_points(th, delta, n_lines, ratio, sp_min=0.0):
    """extra sources clustered toward the re-entrant edge and extra collocation points on the two notch walls.
    sources j = 1..n: line at (cx + d_j, cy + d_j), d_j = delta ratio^j, points along z with spacing max(d_j sqrt(2), sp_min);
    collocation: on wall 3 (y = cy) at x = cx + d_j and on wall 4 (x = cx) at y = cy + d_j, same z points shifted by half a cell"""
    dev = th.device; x0, y0, x1, y1, cx, cy, z0, z1 = th; Lz = float(NOMINAL[7] - NOMINAL[6]); Z, C, Nn, F = [], [], [], []
    n3 = torch.tensor([0.0, 1.0, 0.0], dtype=RD, device=dev); n4 = torch.tensor([1.0, 0.0, 0.0], dtype=RD, device=dev)
    for j in range(1, n_lines + 1):
        d = delta*ratio**j; nz = max(2, math.ceil(Lz/max(d*math.sqrt(2), sp_min))); zs = _grid(z0 - d, z1 + d, nz, dev); zc = _grid(z0, z1, nz + 1, dev); m = len(zc)
        Z.append(torch.stack([(cx + d).expand(nz), (cy + d).expand(nz), zs], 1))
        C += [torch.stack([(cx + d).expand(m), cy.expand(m), zc], 1), torch.stack([cx.expand(m), (cy + d).expand(m), zc], 1)]; Nn += [n3.expand(m, 3), n4.expand(m, 3)]
        F += [torch.full((m,), 3, device=dev), torch.full((m,), 4, device=dev)]
    return torch.cat(Z), torch.cat(C), torch.cat(Nn), torch.cat(F)


class _Jv(torch.autograd.Function):
    """Bessel J of real order and complex argument (scipy, on the CPU); holomorphic in z: grad_z = grad_out * conj(J')"""
    @staticmethod
    def forward(ctx, nu, z):
        zn = z.detach().cpu().numpy(); J = torch.as_tensor(jv(nu, zn), device=z.device); ctx.save_for_backward(torch.as_tensor(jvp(nu, zn), device=z.device)); return J
    @staticmethod
    def backward(ctx, g): Jp, = ctx.saved_tensors; return None, g*Jp.conj()


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nu, z):
        zn = z.detach().cpu().numpy(); Jp = torch.as_tensor(jvp(nu, zn), device=z.device); ctx.save_for_backward(torch.as_tensor(jvp(nu, zn, 2), device=z.device)); return Jp
    @staticmethod
    def backward(ctx, g): Jpp, = ctx.saved_tensors; return None, g*Jpp.conj()


def wedge_modes(k, n_nu, kz_fac, r_ref=5.0):
    """list of (nu, kappa_m, k_m, scale): nu = 2n/3 for n = 1..n_nu (multiples of 3 skipped: regular), kappa_m = m pi / L_z up to kz_fac Re k"""
    Lz = float(NOMINAL[7] - NOMINAL[6]); out = []
    for n in [n for n in range(1, 3*n_nu) if n % 3][:n_nu]:
        nu = 2.0*n/3.0
        for m in range(0, int(math.floor(kz_fac*k.real*Lz/math.pi)) + 1):
            kap = m*math.pi/Lz; km = cmath.sqrt(k*k - kap*kap); out.append((nu, kap, km, 1.0/max(1.0, abs(jv(nu, km*r_ref)))))
    return out


def wedge_cols(x, n, th, k, beta, modes):
    """field (N, W) and boundary operator (d/dn - i k beta) (N, W) of the edge functions at points x (normals n; n = None -> field only)"""
    dx, dy, z = x[:, 0] - th[4], x[:, 1] - th[5], x[:, 2]; r = torch.sqrt((dx*dx + dy*dy).clamp_min(1e-30))
    psi = torch.remainder(torch.atan2(dy, dx) - math.pi/4, 2*math.pi) - math.pi/4        # 0 on wall 4 (+y), 3 pi / 2 on wall 3 (+x); wrap inside the notch
    Fd, Bc = [], []
    if n is not None: er_n = (dx*n[:, 0] + dy*n[:, 1])/r; eps_n = (-dy*n[:, 0] + dx*n[:, 1])/r; nz = n[:, 2]
    for nu, kap, km, sc in modes:
        w = (km*r).to(CD) if torch.is_complex(torch.as_tensor(km)) else (km*r.to(CD)); J = _Jv.apply(nu, w); cs, sn = torch.cos(nu*psi), torch.sin(nu*psi)
        zf = [(torch.ones_like(z), torch.zeros_like(z))] if kap == 0 else [(torch.cos(kap*z), -kap*torch.sin(kap*z)), (torch.sin(kap*z), kap*torch.cos(kap*z))]
        if n is not None: Jp = km*_Jvp.apply(nu, w)
        for Zf, dZ in zf:
            f = sc*J*cs*Zf; Fd.append(f)
            if n is not None: Bc.append(sc*((Jp*cs*er_n - nu*J*sn/r*eps_n)*Zf + J*cs*dZ*nz) - 1j*k*beta*f)
    return torch.stack(Fd, 1), (torch.stack(Bc, 1) if n is not None else None)


def geometry(th, sp_s, sp_c, delta, edge=None):
    Z, _, _ = face_points(th, sp_s, offset=delta); col, n, fid = face_points(th, sp_c)
    if edge:
        Ze, Ce, Ne, Fe = edge_points(th, delta, *edge); Z = torch.cat([Z, Ze]); col = torch.cat([col, Ce]); n = torch.cat([n, Ne]); fid = torch.cat([fid, Fe])
    return Z, col, n, fid


def field_cols(pts, th, k, Z, src, modes=None):
    """columns of the field at pts: equivalent sources, edge functions, the real source (last)"""
    cols = [E.G(pts, Z, k)]
    if modes: cols.append(wedge_cols(pts, None, th, k, None, modes)[0])
    return torch.cat(cols + [E.G(pts, src, k)], 1)


def blocks(th, betas, k, mics, src, sp_s, sp_c, delta, edge=None, wedge=None):
    """A_obs (M, N + W + 1), A_bc (N_c, N + W + 1), unscaled; last column = the real source.  betas (8, 2) real.
    edge = (n_lines, ratio[, sp_min]) clustered sources; wedge = (n_nu, kz_fac) singular edge functions.  -> A_obs, A_bc, (Z, modes)"""
    Z, col, n, fid = geometry(th, sp_s, sp_c, delta, edge); bt = torch.complex(betas[fid, 0], betas[fid, 1]); modes = wedge_modes(k, *wedge) if wedge else None
    bc = [E.bc_rows(col, n, Z, k, bt)]
    if modes: bc.append(wedge_cols(col, n, th, k, bt, modes)[1])
    return field_cols(mics, th, k, Z, src, modes), torch.cat(bc + [E.bc_rows(col, n, src, k, bt)], 1), (Z, modes)


def bvp_field(th, betas, k, pts, src, geo, reg=1e-8, edge=None, wedge=None):
    """forward problem: coefficients from the boundary condition alone, unit source -> total field at pts, (Z, q, relative BC residual)"""
    A_obs, A_bc, (Z, modes) = blocks(th, betas, k, pts, src, *geo, edge=edge, wedge=wedge); Nc = A_bc.shape[0]; s = 1.0/(abs(k)*math.sqrt(Nc))
    q = E.solve_reg(s*A_bc[:, :-1], -s*A_bc[:, -1], reg); res = float(torch.linalg.norm(A_bc[:, :-1] @ q + A_bc[:, -1])/torch.linalg.norm(A_bc[:, -1]))
    return A_obs[:, :-1] @ q + A_obs[:, -1], (Z, q, res)


def fit_field(th, betas, k, mics, y, pts, src, geo, w_bc=1.0, reg=1e-8, edge=None, wedge=None):
    """estimation mode: coefficients (incl. source strength) from [observation rows; BC rows] -> total field at pts"""
    A_obs, A_bc, (Z, modes) = blocks(th, betas, k, mics, src, *geo, edge=edge, wedge=wedge); M, Nc = len(mics), A_bc.shape[0]; s_obs, s_bc = 1/math.sqrt(M), w_bc/(abs(k)*math.sqrt(Nc))
    c = E.solve_reg(torch.cat([s_obs*A_obs, s_bc*A_bc], 0), torch.cat([s_obs*y, torch.zeros(Nc, dtype=CD, device=y.device)]), reg)
    return field_cols(pts, th, k, Z, src, modes) @ c


def inside(p, th, m=0.0):
    x0, y0, x1, y1, cx, cy, z0, z1 = [float(v) for v in th]
    return (p[:, 0] > x0 + m) & (p[:, 0] < x1 - m) & (p[:, 1] > y0 + m) & (p[:, 1] < y1 - m) & (p[:, 2] > z0 + m) & (p[:, 2] < z1 - m) & ~((p[:, 0] > cx - m) & (p[:, 1] > cy - m))


W_CAND = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def fit_loo(A_obs, A_bc, y, k, F, reg=1e-10, weights=W_CAND):
    """estimation mode with the boundary-condition weight chosen by leave-one-microphone-out (same dual form as
    10_3d_tolerance/run_tolerance_3d.py: one QR of the boundary block, then M x M solves).  F = field columns at the output points.
    -> field at the output points, chosen weight"""
    M, (Nc, N) = A_obs.shape[0], A_bc.shape; s_bc = 1.0/(abs(k)*math.sqrt(Nc)); dev = A_obs.device
    R = torch.linalg.qr(torch.cat([s_bc*A_bc, math.sqrt(reg)*torch.eye(N, dtype=CD, device=dev)], 0), mode="r").R
    X = torch.linalg.solve_triangular(R.mH, A_obs.mH, upper=False); S = (X.mH @ X)/M; b = y/math.sqrt(M); I = torch.eye(M, dtype=CD, device=dev); best = (float("inf"), None, None)
    for w in weights:
        Ainv = torch.linalg.inv(S + w*w*I); a = Ainv @ b; loo = float((a.abs()/torch.real(torch.diagonal(Ainv))).pow(2).mean())
        if loo < best[0]: best = (loo, w, a)
    c = torch.linalg.solve_triangular(R, (X @ best[2])[:, None], upper=True)[:, 0]/math.sqrt(M); return F @ c, best[1]

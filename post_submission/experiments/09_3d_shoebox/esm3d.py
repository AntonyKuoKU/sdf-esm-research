# 3-D equivalent source method for a shoebox room with Robin walls, in torch (complex128, CPU or CUDA).  Shared by the scripts of this
# folder.  3-D analogue of the 2-D pieces in lib/: sampling (geometry_sdf_proj / tsampler) -> face_points, blocks_t -> blocks,
# likelihood_torch.nll_low_parts_t -> nll_low_parts, the [obs; BC] least squares of tol_model -> fit_field.
#   model   : box theta = (x0, y0, z0, x1, y1, z1), one complex admittance per face (order x0, x1, y0, y1, z0, z1)
#   BC      : dp/dn - i k beta p = 0 on the walls (n outward), time convention exp(-i w t), G = exp(i k r) / (4 pi r)
#   unknowns: strengths of N_s equivalent sources on the box inflated by delta  (+ the strength of the real source, last column)
# Self-contained (torch + stdlib) so that it runs on the lab GPU server without the rest of the repository.
import math
import torch
RD, CD = torch.float64, torch.complex128; C0 = 343.0
NOMINAL_F = [0.0, 0.0, 0.0, 5.0, 4.0, 3.0]; NOMINAL = torch.tensor(NOMINAL_F, dtype=RD)       # fixes the NUMBER of sample points per face
BETA_SET = [0.01 + 0.0j, 0.03 + 0.03j, 0.10 + 0.05j, 0.02 + 0.01j, 0.05 + 0.0j, 0.015 + 0.02j]   # = lib/rooms_real.BETA_SET (2-D uses the first four)
SRC = (1.1, 1.4, 1.2)

def wavenumber(f): return 2*math.pi*f/C0*(1 + 0.01j)                    # same 1 % loss as the 2-D experiments

def face_points(theta, spacing, offset=0.0, stagger=0.0):
    """cell-centre points on the six faces of the box pushed outward by `offset`.  The counts come from the NOMINAL size and `spacing`,
    the positions follow theta (differentiable).  -> points (N,3), outward normals (N,3), face index (N,)"""
    dev = theta.device; lo, hi = theta[:3] - offset, theta[3:] + offset; nom = [NOMINAL_F[3 + i] - NOMINAL_F[i] + 2*offset for i in range(3)]; P, Nn, F = [], [], []
    for ax in range(3):
        a, b = [i for i in range(3) if i != ax]
        na, nb = max(2, math.ceil(nom[a]/spacing)), max(2, math.ceil(nom[b]/spacing))
        ua = (torch.arange(na, dtype=RD, device=dev) + 0.5 + stagger)/na; ub = (torch.arange(nb, dtype=RD, device=dev) + 0.5 + stagger)/nb
        if stagger: ua, ub = ua[:-1], ub[:-1]
        A, B = torch.meshgrid(lo[a] + (hi[a] - lo[a])*ua, lo[b] + (hi[b] - lo[b])*ub, indexing="ij"); m = A.numel()
        for side, val in ((0, lo[ax]), (1, hi[ax])):
            cols = [None]*3; cols[a] = A.reshape(-1); cols[b] = B.reshape(-1); cols[ax] = val.expand(m); X = torch.stack(cols, 1)
            n = torch.zeros(3, dtype=RD, device=dev); n[ax] = -1.0 if side == 0 else 1.0
            P.append(X); Nn.append(n.expand(m, 3)); F.append(torch.full((m,), 2*ax + side, device=dev))
    return torch.cat(P), torch.cat(Nn), torch.cat(F)

def G(x, z, k):
    r = torch.cdist(x, z); return torch.exp(1j*k*r)/(4*math.pi*r)

def bc_rows(x, n, z, k, beta):
    """(d/dn_x - i k beta) G(x, z), (Nx, Nz); memory-lean: (x - z).n = x.n - n z^T (no (Nx, Nz, 3) array)"""
    r = torch.cdist(x, z); g = torch.exp(1j*k*r)/(4*math.pi*r); dn = ((x*n).sum(-1)[:, None] - n @ z.T)/r
    return ((1j*k - 1/r)*dn - 1j*k*beta[:, None])*g

def blocks(theta, betas, k, mics, src, sp_s, sp_c, delta, stagger=0.0):
    """A_obs (M, N_s + 1), A_bc (N_c, N_s + 1), unscaled; last column = the real source.  betas (6, 2) real = (Re, Im) per face."""
    Z, _, _ = face_points(theta, sp_s, offset=delta); col, n, fid = face_points(theta, sp_c, stagger=stagger); bt = torch.complex(betas[fid, 0], betas[fid, 1])
    return torch.cat([G(mics, Z, k), G(mics, src, k)], 1), torch.cat([bc_rows(col, n, Z, k, bt), bc_rows(col, n, src, k, bt)], 1), Z

def _chol(H): return torch.linalg.cholesky_ex(0.5*(H + H.mH)).L       # _ex: no host check of the error code (cholesky() synchronises on CUDA); a failure shows as non-finite values

def nll_low_parts(A_obs, A_bc, y, k0, w_bc=1.0, lam_reg=1e-8):
    """marginal complex-Gaussian likelihood of the observations with the ESM coefficients integrated out (= lib/likelihood_torch.
    nll_low_parts_t with unknown source strength).  -> (quadratic term, log-determinant, M)"""
    M, Nc = A_obs.shape[0], A_bc.shape[0]; s_obs, s_bc = 1/math.sqrt(M), w_bc/(k0*math.sqrt(Nc)); w = (s_bc/s_obs)**2; lam = lam_reg/s_obs**2
    yn = y/torch.sqrt((y.abs()**2).mean()); I = torch.eye(A_bc.shape[1], dtype=CD, device=y.device)
    L = _chol(w*(A_bc.mH @ A_bc) + lam*I); X = torch.linalg.solve_triangular(L, A_obs.mH, upper=False)
    Lc = _chol(X.mH @ X + torch.eye(M, dtype=CD, device=y.device)); z = torch.linalg.solve_triangular(Lc, yn[:, None], upper=False)[:, 0]
    return (z.abs()**2).sum(), 2*torch.log(torch.real(torch.diagonal(Lc))).sum(), M

def nll_low(parts):
    q = sum(p[0] for p in parts); ld = sum(p[1] for p in parts); N = sum(p[2] for p in parts); return N*torch.log(q/N) + N + ld      # noise variance profiled out

def solve_reg(A, b, reg):
    """min |A c - b|^2 + reg |c|^2 by QR of the augmented matrix"""
    n = A.shape[1]; Q, R = torch.linalg.qr(torch.cat([A, math.sqrt(reg)*torch.eye(n, dtype=CD, device=A.device)], 0), mode="reduced")
    return torch.linalg.solve_triangular(R, (Q.mH @ torch.cat([b, torch.zeros(n, dtype=CD, device=A.device)]))[:, None], upper=True)[:, 0]

def bvp_field(theta, betas, k, pts, src, geo, reg=1e-8):
    """forward problem (no observations): equivalent sources from the boundary condition alone, unit source -> total field at pts"""
    A_obs, A_bc, Z = blocks(theta, betas, k, pts, src, *geo); Nc = A_bc.shape[0]; s = 1.0/(abs(k)*math.sqrt(Nc))
    q = solve_reg(s*A_bc[:, :-1], -s*A_bc[:, -1], reg); return A_obs[:, :-1] @ q + A_obs[:, -1], (Z, q)

def fit_field(theta, betas, k, mics, y, pts, src, geo, w_bc=1.0, reg=1e-8):
    """estimation mode: coefficients (incl. source strength) from [observation rows; BC rows] -> total field at pts"""
    A_obs, A_bc, Z = blocks(theta, betas, k, mics, src, *geo); M, Nc = len(mics), A_bc.shape[0]; s_obs, s_bc = 1/math.sqrt(M), w_bc/(abs(k)*math.sqrt(Nc))
    c = solve_reg(torch.cat([s_obs*A_obs, s_bc*A_bc], 0), torch.cat([s_obs*y, torch.zeros(Nc, dtype=CD, device=y.device)]), reg)
    return torch.cat([G(pts, Z, k), G(pts, src, k)], 1) @ c

def nmse_db(p, ref): return float(10*torch.log10(((p - ref).abs()**2).sum()/(ref.abs()**2).sum()))

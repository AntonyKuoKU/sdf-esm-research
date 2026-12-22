# 3-D equivalent source method for the shoebox room with ONE RIGID SPHERICAL OBJECT inside (3-D counterpart of the 2-D rooms with
# objects, lib/diffesm.rect_objs_robin_model).  Walls as in 09_3d_shoebox/esm3d.py; in addition
#   object      : obj = (cx, cy, cz, rho), boundary condition dp/dn = 0 on the sphere (n = outward normal of the air domain = toward the centre)
#   collocation : n_c points of a Fibonacci lattice on the sphere
#   sources     : n_s points of a Fibonacci lattice on the concentric sphere of radius (1 - frac) rho INSIDE the object (2-D rule of
#                 lib/autodelta.py: offset = a quarter of the inner radius)
#   the numbers n_s, n_c are fixed from the nominal radius; the positions follow obj (differentiable)
#   rows of the boundary block are weighted by sqrt(area per point / mean area), so that the sum over the rows is a quadrature of the
#   boundary-condition residual over walls + object although the object is sampled much more densely than the walls
import math
import torch
import sys as _sys; from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent, _Path(__file__).resolve().parent.parent/"09_3d_shoebox"):
    if (_p/"esm3d.py").exists(): _sys.path.insert(0, str(_p)); break
import esm3d as E
RD, CD = E.RD, E.CD; W_CAND = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def sphere_dirs(n, device=None):
    """n nearly uniform unit vectors (Fibonacci lattice)"""
    i = torch.arange(n, dtype=RD, device=device) + 0.5; z = 1 - 2*i/n; phi = math.pi*(1 + 5**0.5)*i; r = torch.sqrt(1 - z*z)
    return torch.stack([r*torch.cos(phi), r*torch.sin(phi), z], 1)
def obj_counts(R_nom, sp_s, sp_c, frac=0.25):
    """numbers of sources / collocation points on the object from the nominal radius and the spacings [m]"""
    return max(12, math.ceil(4*math.pi*((1 - frac)*R_nom)**2/sp_s**2)), max(24, math.ceil(4*math.pi*R_nom**2/sp_c**2)), frac
def obj_points(obj, n_s, n_c, frac):
    """-> sources (n_s, 3) inside the object, collocation points (n_c, 3) on its surface, normals (pointing into the object)"""
    dev = obj.device; us, uc = sphere_dirs(n_s, dev), sphere_dirs(n_c, dev); return obj[:3] + (1 - frac)*obj[3]*us, obj[:3] + obj[3]*uc, -uc
def face_areas(theta, fid):
    """area per collocation point of the wall points (constant per face)"""
    d = theta[3:] - theta[:3]; A = torch.stack([d[1]*d[2], d[1]*d[2], d[0]*d[2], d[0]*d[2], d[0]*d[1], d[0]*d[1]]); cnt = torch.zeros(6, dtype=RD, device=fid.device).index_add_(0, fid, torch.ones(len(fid), dtype=RD, device=fid.device)); return (A/cnt)[fid]

def blocks(theta, betas, obj, k, mics, src, sp_s, sp_c, delta, og=None):
    """A_obs (M, N_s + 1), A_bc (N_c, N_s + 1) (rows area-weighted), sources Z; last column = the real source.  obj None / og None = no object."""
    Z, _, _ = E.face_points(theta, sp_s, offset=delta); col, n, fid = E.face_points(theta, sp_c); bt = torch.complex(betas[fid, 0], betas[fid, 1]); a = face_areas(theta, fid)
    if obj is not None and og is not None:
        Zo, co, no = obj_points(obj, *og); Z = torch.cat([Z, Zo]); col = torch.cat([col, co]); n = torch.cat([n, no]); bt = torch.cat([bt, torch.zeros(len(co), dtype=CD, device=bt.device)])
        a = torch.cat([a, (4*math.pi*obj[3]**2/len(co)).expand(len(co))])
    w = torch.sqrt(a/a.mean()).to(CD)[:, None]                                        # differentiable: the areas follow the parameters
    return torch.cat([E.G(mics, Z, k), E.G(mics, src, k)], 1), w*torch.cat([E.bc_rows(col, n, Z, k, bt), E.bc_rows(col, n, src, k, bt)], 1), Z

def bvp_field(theta, betas, obj, k, pts, src, geo, og=None, reg=1e-8):
    """forward problem: equivalent sources from the boundary condition alone, unit source -> total field at pts, (Z, q, relative BC residual)"""
    A_obs, A_bc, Z = blocks(theta, betas, obj, k, pts, src, *geo, og=og); Nc = A_bc.shape[0]; s = 1.0/(abs(k)*math.sqrt(Nc))
    q = E.solve_reg(s*A_bc[:, :-1], -s*A_bc[:, -1], reg); r = float(torch.linalg.norm(A_bc[:, :-1] @ q + A_bc[:, -1])/torch.linalg.norm(A_bc[:, -1])); return A_obs[:, :-1] @ q + A_obs[:, -1], (Z, q, r)

def fit_loo(A_obs, A_bc, y, k, F, reg=1e-10, weights=W_CAND):
    """estimation mode with the boundary-condition weight chosen by leave-one-microphone-out (as 12_3d_bump/esm3d_res.fit_loo)
    -> field at the output points (F = field columns there), chosen weight"""
    M, (Nc, N) = A_obs.shape[0], A_bc.shape; s_bc = 1.0/(abs(k)*math.sqrt(Nc)); dev = A_obs.device
    R = torch.linalg.qr(torch.cat([s_bc*A_bc, math.sqrt(reg)*torch.eye(N, dtype=CD, device=dev)], 0), mode="r").R
    X = torch.linalg.solve_triangular(R.mH, A_obs.mH, upper=False); S = (X.mH @ X)/M; b = y/math.sqrt(M); I = torch.eye(M, dtype=CD, device=dev); best = (float("inf"), None, None)
    for w in weights:
        Ainv = torch.linalg.inv(S + w*w*I); a = Ainv @ b; loo = float((a.abs()/torch.real(torch.diagonal(Ainv))).pow(2).mean())
        if loo < best[0]: best = (loo, w, a)
    c = torch.linalg.solve_triangular(R, (X @ best[2])[:, None], upper=True)[:, 0]/math.sqrt(M); return F @ c, best[1]

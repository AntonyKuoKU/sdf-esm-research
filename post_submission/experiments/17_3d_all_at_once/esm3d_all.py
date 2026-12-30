# 3-D equivalent source method for the shoebox whose walls carry a RESIDUAL (12_3d_bump/esm3d_res.py) and that contains ONE RIGID
# SPHERICAL OBJECT (15_3d_object/esm3d_obj.py) - the model of the all-at-once identification (run_ident_all3d.py).
#   walls   : collocation points on the deformed walls (face - psi n), sources on the box inflated by delta (optionally following a dent)
#   object  : collocation points on the sphere, sources on a concentric sphere inside it, boundary condition dp/dn = 0
#   rows of the boundary block are weighted by sqrt(area per point / mean area) as in esm3d_obj.py (the object is sampled more densely
#   than the walls); the area per wall point is that of the flat face
# Imports the pieces of 09 / 12 / 15; on the GPU server the three files lie next to this one.
import math
import torch
import sys as _sys; from pathlib import Path as _Path
_H = _Path(__file__).resolve().parent
for _n, _d in (("esm3d.py", "09_3d_shoebox"), ("esm3d_res.py", "12_3d_bump"), ("esm3d_obj.py", "15_3d_object")):
    if not (_H/_n).exists(): _sys.path.insert(0, str(_H.parent/_d))
_sys.path.insert(0, str(_H))
import esm3d as E, esm3d_res as ER, esm3d_obj as EO
RD, CD = E.RD, E.CD; fit_loo = EO.fit_loo


def blocks(theta, betas, obj, k, mics, src, sp_s, sp_c, delta, psi_fn=None, gate_r=None, og=None, create_graph=True):
    """A_obs (M, N_s + 1), A_bc (N_c, N_s + 1) (rows area-weighted); last column = the real source.  -> A_obs, A_bc, (Z, collocation points, psi)
    psi_fn None = flat walls; obj None or og None = no object."""
    Z, nz, fz = E.face_points(theta, sp_s, offset=delta)
    if ER.SRC_FOLLOW and psi_fn is not None:
        foot = Z - delta*nz; pz = psi_fn(foot, fz, theta)
        if gate_r is not None: pz = pz*ER.gate(ER.edge_distance(foot, fz, theta), *gate_r)
        Z = Z + torch.relu(-pz)[:, None]*nz
    col, n, fid, psi, _ = ER.surface_points(theta, sp_c, psi_fn, gate_r, create_graph); bt = torch.complex(betas[fid, 0], betas[fid, 1]); a = EO.face_areas(theta, fid)
    if obj is not None and og is not None:
        Zo, co, no = EO.obj_points(obj, *og); Z = torch.cat([Z, Zo]); col = torch.cat([col, co]); n = torch.cat([n, no]); bt = torch.cat([bt, torch.zeros(len(co), dtype=CD, device=bt.device)])
        a = torch.cat([a, (4*math.pi*obj[3]**2/len(co)).expand(len(co))])
    w = torch.sqrt(a/a.mean()).to(CD)[:, None]
    return torch.cat([E.G(mics, Z, k), E.G(mics, src, k)], 1), w*torch.cat([E.bc_rows(col, n, Z, k, bt), E.bc_rows(col, n, src, k, bt)], 1), (Z, col, psi)


def bvp_field(theta, betas, obj, k, pts, src, geo, psi_fn=None, gate_r=None, og=None, reg=1e-8):
    """forward problem: equivalent sources from the boundary condition alone, unit source -> total field at pts, (Z, q, relative BC residual)"""
    A_obs, A_bc, (Z, col, psi) = blocks(theta, betas, obj, k, pts, src, *geo, psi_fn=psi_fn, gate_r=gate_r, og=og, create_graph=False); A_obs, A_bc = A_obs.detach(), A_bc.detach()
    Nc = A_bc.shape[0]; s = 1.0/(abs(k)*math.sqrt(Nc)); q = E.solve_reg(s*A_bc[:, :-1], -s*A_bc[:, -1], reg)
    return A_obs[:, :-1] @ q + A_obs[:, -1], (Z, q, float(torch.linalg.norm(A_bc[:, :-1] @ q + A_bc[:, -1])/torch.linalg.norm(A_bc[:, -1])))

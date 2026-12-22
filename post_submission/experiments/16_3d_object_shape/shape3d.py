# Rigid object of 16_3d_object_shape: a rounded box rotated about the vertical axis (numpy and torch versions of its signed distance,
# the radial distance rho(u) from its centre, volume).  Shape string "cx:cy:cz:a:b:c:r:deg" = centre, full side lengths a x b x c, edge
# radius r, rotation about z [deg].  The rounded box is star-shaped with respect to its centre, so a radial model c + rho(u) u can represent it.
import math
import numpy as np, torch

def parse(spec):
    v = [float(x) for x in spec.split(":")]; return dict(c=np.array(v[:3]), size=np.array(v[3:6]), r=v[6], deg=v[7])
def name(spec):
    s = parse(spec); c, z = s["c"], s["size"]; return f"rb{c[0]:g}-{c[1]:g}-{c[2]:g}_{z[0]:g}x{z[1]:g}x{z[2]:g}r{s['r']:g}z{s['deg']:g}"
def volume(spec):
    s = parse(spec); a, b, c = s["size"] - 2*s["r"]; r = s["r"]; return a*b*c + 2*r*(a*b + b*c + a*c) + math.pi*r*r*(a + b + c) + 4/3*math.pi*r**3

def sdf_np(x, spec):
    """signed distance (negative inside the object) for points x (N, 3)"""
    s = parse(spec); t = math.radians(s["deg"]); R = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    q = (np.asarray(x) - s["c"]) @ R; d = np.abs(q) - (s["size"]/2 - s["r"])
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0) - s["r"]

_ROT = {}
def _rot(deg, dtype, device):
    key = (deg, dtype, str(device))
    if key not in _ROT:
        t = math.radians(deg); _ROT[key] = torch.tensor([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]], dtype=dtype, device=device)
    return _ROT[key]

def sdf_t(x, c, half, r, deg):
    """torch version, differentiable in x, the centre c (3,) and the half side lengths half (3,); edge radius r and rotation deg fixed"""
    q = (x - c) @ _rot(deg, x.dtype, x.device); d = q.abs() - (half - r); out = torch.sqrt((torch.clamp(d, min=0)**2).sum(-1) + 1e-18)
    return out + torch.clamp(d.max(-1).values, max=0) - r

def rho_t(u, c, half, r, deg, rmax=2.0, iters=60):
    """radial distance from c to the surface along the unit vectors u (N, 3): bisection without gradient, then one Newton step with
    gradient (implicit function theorem: d rho = -d sdf / (grad sdf . u)), so rho is differentiable in c, half and u"""
    with torch.no_grad():
        lo = torch.zeros(len(u), dtype=u.dtype, device=u.device); hi = torch.full_like(lo, rmax)
        for _ in range(iters):
            mid = 0.5*(lo + hi); inside = sdf_t(c + mid[:, None]*u, c, half, r, deg) < 0; lo = torch.where(inside, mid, lo); hi = torch.where(inside, hi, mid)
        r0 = 0.5*(lo + hi)
    p = c + r0[:, None]*u
    with torch.enable_grad():
        pp = p if p.requires_grad else p.detach().requires_grad_(True); f = sdf_t(pp, c, half, r, deg)
        g, = torch.autograd.grad(f.sum(), pp, create_graph=torch.is_grad_enabled() or True)
    return r0 - f/((g*u).sum(-1))

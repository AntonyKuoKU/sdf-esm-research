# Torch mirror of corner_basis.CornerBasis: the wedge (corner-adapted) basis columns J_nu(k r) cos(nu phi) evaluated at
# DIFFERENTIABLE points (the collocation points of the analytic sampler, lib/tsampler.py).  The corner position, wall angle
# and interior angle are constants (detected from the SDF in numpy); only the dependence on the evaluation points is
# differentiated.  This is exact for the residual weights of the hybrid SDF (the corner gate keeps the corners fixed)
# and is used by likelihood_torch.value_and_grad(sampling="torch") when phi.wedges is on (chapter 6 C2, 12/14).
# Bessel functions of fractional order with complex argument: custom autograd Functions on scipy.special.jv / jvp with
# the same conjugate convention as likelihood_torch._H01 (grad_z = grad_w * conj(f'(z))).
import numpy as np, torch
from scipy.special import jv, jvp
CD = torch.complex128


class _Jv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nu, z):
        zn = z.detach().numpy(); nun = nu.detach().numpy(); J = torch.as_tensor(jv(nun, zn)); Jp = torch.as_tensor(jvp(nun, zn))
        ctx.save_for_backward(Jp); return J
    @staticmethod
    def backward(ctx, g):
        Jp, = ctx.saved_tensors; return None, g*Jp.conj()


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nu, z):
        zn = z.detach().numpy(); nun = nu.detach().numpy(); Jp = torch.as_tensor(jvp(nun, zn)); Jpp = torch.as_tensor(jvp(nun, zn, 2))
        ctx.save_for_backward(Jpp); return Jp
    @staticmethod
    def backward(ctx, g):
        Jpp, = ctx.saved_tensors; return None, g*Jpp.conj()


class CornerBasisT:
    def __init__(self, cb):
        """cb: corner_basis.CornerBasis (numpy)"""
        self.c = torch.as_tensor(np.asarray(cb.c, float)); self.phi0 = float(cb.phi0); self.alpha = float(cb.alpha)
        self.k = complex(cb.k); self.nu = torch.as_tensor(np.asarray(cb.nu, float))
    def _polar(self, r):
        d = r - self.c; rad = torch.sqrt((d**2).sum(-1).clamp_min(1e-30))
        gap = (2*np.pi - self.alpha)/2
        phi = torch.remainder(torch.atan2(d[:, 1], d[:, 0]) - self.phi0 + gap, 2*np.pi) - gap
        return d, rad, phi
    def _kr_nu(self, rad):
        kr = (self.k*rad[:, None].to(CD)).expand(len(rad), len(self.nu)); nu = self.nu[None, :].expand_as(kr); return kr, nu
    def field(self, r):                       # (N, n_max) complex
        _, rad, phi = self._polar(r); kr, nu = self._kr_nu(rad)
        return _Jv.apply(nu, kr)*torch.cos(nu*phi[:, None]).to(CD)
    def grad(self, r):                        # (N, n_max, 2) complex
        d, rad, phi = self._polar(r); kr, nu = self._kr_nu(rad); ph = phi[:, None]
        dr = self.k*_Jvp.apply(nu, kr)*torch.cos(nu*ph).to(CD)
        dphi_over_r = -(nu*torch.sin(nu*ph)/rad[:, None]).to(CD)*_Jv.apply(nu, kr)
        er = d/rad[:, None]; ephi = torch.stack([-er[:, 1], er[:, 0]], 1)
        return dr[..., None]*er[:, None, :].to(CD) + dphi_over_r[..., None]*ephi[:, None, :].to(CD)


class MultiBasisT:
    def __init__(self, parts): self.parts = list(parts)
    def field(self, r): return torch.cat([p.field(r) for p in self.parts], 1)
    def grad(self, r): return torch.cat([p.grad(r) for p in self.parts], 1)


def to_torch(extra):
    """corner_basis.MultiBasis / CornerBasis (numpy) -> torch version with the same corners"""
    if extra is None: return None
    parts = extra.parts if hasattr(extra, "parts") else [extra]
    return MultiBasisT([CornerBasisT(p) for p in parts])

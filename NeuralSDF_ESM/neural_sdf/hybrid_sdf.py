# =============================================================================
# Hybrid parameterisation:  phi(x) = phi_CSG(x) + w(x) * dphi_psi(x)
#   phi_CSG : analytic skeleton with sharp corners (torch, differentiable)
#   dphi    : residual MLP (SDFNet) in normalised coordinates
#   w       : C2 gate that vanishes within r0 of every skeleton corner (keeps corners exact)
# Only psi is trained. Plugs into NeuralSDF(net=HybridSDF, center, scale) unchanged.
# =============================================================================
import math
import numpy as np
import torch, torch.nn as nn
from neural_sdf import SDFNet


def smootherstep(t):
    t = torch.clamp(t, 0.0, 1.0)
    return t*t*t*(t*(6.0*t - 15.0) + 10.0)


class HybridSDF(nn.Module):
    def __init__(self, csg_torch, corners, center, scale, r0=0.15, width=128, depth=4, gate=True, pe=0):
        super().__init__()
        self.csg, self.gate_on, self.r0 = csg_torch, gate, r0
        self.register_buffer("corners", torch.as_tensor(np.asarray(corners, float), dtype=torch.float32))
        self.register_buffer("center", torch.as_tensor(np.asarray(center, float), dtype=torch.float32))
        self.scale = float(scale)
        self.net = SDFNet(width, depth, pe=pe)
        with torch.no_grad():                               # residual starts at ~0
            last = self.net.layers[-1]; last.weight.mul_(1e-3); last.bias.zero_()

    def gate(self, x_m):
        if not self.gate_on:
            return torch.ones(x_m.shape[:-1], dtype=x_m.dtype)
        d = torch.cdist(x_m, self.corners.to(x_m.dtype)).min(dim=-1).values
        return smootherstep(d / self.r0)

    def residual(self, x_norm):
        x_m = x_norm*self.scale + self.center.to(x_norm.dtype)
        return self.gate(x_m) * self.net(x_norm)

    def forward(self, x_norm):
        x_m = x_norm*self.scale + self.center.to(x_norm.dtype)
        return self.csg(x_m)/self.scale + self.gate(x_m)*self.net(x_norm)

# Finite-difference check of the adjoint gradient in diffesm.py
#   (a) disc pillar room, theta = (cx, cy, r)          (no wedge columns)
#   (b) hybrid skeleton + neural residual on the L-room + bump (wedge columns present), a few random weights
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, time, numpy as np, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT/"lib")); 
import matplotlib; matplotlib.use("Agg")
from diffesm import TorchPhi, forward_backward, disc_room_phi
from objroom import ObjectRoom, Observations, make_cfgs
from fem_cache import get_fem, get_fem_room
torch.set_default_dtype(torch.float64)

# ---------- (a) disc pillar
TRUE = np.array([2.6, 3.8, 0.4]); room = ObjectRoom(); cfgs = make_cfgs([1000.0], M=10); fems = [get_fem("pillar", c.k) for c in cfgs]
obs = Observations(room, TRUE, fems, cfgs, 10, 0)
theta = torch.tensor([2.65, 3.77, 0.42], requires_grad=True)
phi = TorchPhi(disc_room_phi(theta), [theta], room.bbox)
t0 = time.time(); J, Js, grads, geoms = forward_backward(phi, cfgs, obs.mics, obs.p_obs); dt = time.time() - t0
print(f"(a) disc: J = {J:.6e} ({10*np.log10(J):.2f} dB), adjoint grad = {grads[0].numpy()}, {dt:.2f}s")
for i, eps in ((0, 1e-5), (1, 1e-5), (2, 1e-5)):
    fd = []
    for sgn in (+1, -1):
        th = theta.detach().clone(); th[i] += sgn*eps
        ph = TorchPhi(disc_room_phi(th), [th], room.bbox); Jp, *_ = forward_backward(ph, cfgs, obs.mics, obs.p_obs, want_grad=False); fd.append(Jp)
    fdg = (fd[0] - fd[1])/(2*eps)
    print(f"     param {i}: adjoint {grads[0][i].item():+.5e}   FD {fdg:+.5e}   ratio {grads[0][i].item()/fdg:.4f}")

# ---------- (b) hybrid net on the bump room
from rooms_hybrid import make_lroom_bump
from hybrid_sdf import HybridSDF
R = make_lroom_bump(); bbox = R["bbox"]; lo = np.array(bbox[:2]) - 0.5; hi = np.array(bbox[2:]) + 0.5; center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
net = HybridSDF(R["csg_torch"](), R["csg_corners"], center, scale, r0=0.15, width=128, gate=True, pe=5)
net.load_state_dict(torch.load(ROOT/"experiments"/"01_neural_sdf_forward"/"3_bump_sweep"/"net_lroom_bump_x2.8_a0.1_W0.4_hybrid-band_pe5.pt")); net.double()
ctr = torch.as_tensor(center); phi_fn = lambda x: net((x - ctr)/scale)*scale
params = [p for p in net.net.parameters()]
phi = TorchPhi(phi_fn, params, bbox)
cfgs = make_cfgs([700.0], M=10); fems = [get_fem_room(R["name"], R, c.k) for c in cfgs]
class TR:
    bbox, src = R["bbox"], R["src"]
    def sdf(self, p): return R["sdf"]()
obs = Observations(TR(), None, fems, cfgs, 10, 0)
t0 = time.time(); J, Js, grads, geoms = forward_backward(phi, cfgs, obs.mics, obs.p_obs); dt = time.time() - t0
print(f"(b) hybrid: J = {J:.6e} ({10*np.log10(J):.2f} dB), wedge columns = {geoms[0]['extra'] is not None}, {dt:.2f}s")
rng = np.random.default_rng(1); flat_idx = [(pi, tuple(rng.integers(0, s) for s in p.shape)) for pi, p in enumerate(params) if p.dim() >= 1 for _ in range(1)][:5]
for pi, idx in flat_idx:
    eps = 1e-5; fd = []
    for sgn in (+1, -1):
        with torch.no_grad(): params[pi][idx] += sgn*eps
        Jp, *_ = forward_backward(phi, cfgs, obs.mics, obs.p_obs, want_grad=False); fd.append(Jp)
        with torch.no_grad(): params[pi][idx] -= sgn*eps
    fdg = (fd[0] - fd[1])/(2*eps); ag = grads[pi][idx].item()
    print(f"     layer {pi} idx {idx}: adjoint {ag:+.5e}   FD {fdg:+.5e}   ratio {ag/fdg if fdg != 0 else float('nan'):.4f}")

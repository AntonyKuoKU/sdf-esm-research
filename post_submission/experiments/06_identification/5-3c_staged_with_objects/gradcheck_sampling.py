# Gradient check for the identification with objects (5-3 (c)): adjoint vs finite differences of J at a FAR start
# (walls +-5..8 cm, objects 12-18 cm off), realistic rectangle with objects, 500 Hz, M = 10.
#   argv: freqs(comma)  start|near  [freeze] [zsmooth] [sfd]
#   freeze  = freeze the level-set point counts (TorchPhi.frozen)          -> J continuous apart from the charge-layer corner flips
#   zsmooth = charge layer without corner split, no wedge bases, 45 deg corner threshold -> J smooth in all parameters
#   sfd     = forward_backward(sampling_grad="fd"): exact gradient of the resampled J (FD of the sampling map x adjoint dJ/dP)
# Findings (2026-11-26): default (straight-through projection) wall gradients disagree with FD even in sign at the far start;
# with freeze+zsmooth J is smooth but the straight-through gradient still omits the tangential sliding of the resampled points
# (theta0 adjoint +0.148 vs FD -0.051); with sfd every parameter matches to 1.000.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, numpy as np, torch
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, forward_backward, rect_objs_robin_model
from fem_cache import get_fem_room
from scene import scene_cfgs
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET
torch.set_default_dtype(torch.float64)
T = make_rect(objs=True); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); D_TRUE = np.array(T["objs"][0][1], float); R_TRUE = np.array(T["objs"][1][1], float)
FREQS = [float(x) for x in sys.argv[1].split(",")]; M = 10
cfgs = [dataclasses.replace(scene_cfgs([f], M=M, src=T["src"])[0], snr_db=30.0, known_strength=False) for f in FREQS]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]
rng = np.random.default_rng(0 + M)
mics = geo_t.sample_interior(M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
p_obs = []
for cfg, fem in zip(cfgs, fems):
    p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-30/20)
    p_obs.append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)))
mode = sys.argv[2] if len(sys.argv) > 2 else "start"; FROZEN = {} if (len(sys.argv) > 3 and sys.argv[3] == "freeze") else None; ZSPLIT = "zsmooth" not in sys.argv
if mode == "start":
    th0 = TH_TRUE + np.array([-0.046, -0.079, -0.046, 0.074]); d0 = D_TRUE + np.array([0.12, 0.13, -0.05]); rb0 = R_TRUE + np.array([-0.15, 0.11, -0.05, 0.05])
else:  # near truth
    th0 = TH_TRUE + np.array([0.01, -0.01, 0.01, 0.01]); d0 = D_TRUE + np.array([0.02, 0.01, -0.01]); rb0 = R_TRUE + np.array([-0.02, 0.01, 0.0, 0.01])
b0 = np.tile([0.03, 0.0], (4, 1))
def make(th, be, dn, rn):
    theta = torch.tensor(th, requires_grad=True); betas = torch.tensor(be, requires_grad=True); disc = torch.tensor(dn, requires_grad=True); rbox = torch.tensor(rn, requires_grad=True)
    phi_fn, beta_fn, params = rect_objs_robin_model(theta, betas, disc, rbox); ph = TorchPhi(phi_fn, params, T["bbox"]); ph.frozen = FROZEN; ph.z_split = ZSPLIT; return ph, beta_fn, params
phi, beta_fn, params = make(th0, b0, d0, rb0)
SG = "fd" if "sfd" in sys.argv else None
if SG: phi.geom_params = [0, 2, 3]
J, Js, grads, _ = forward_backward(phi, cfgs, mics, p_obs, beta_fn=beta_fn, sampling_grad=SG)
print(f"freqs {FREQS} mode {mode}: J {10*np.log10(J):.2f} dB; grads theta {grads[0].numpy()}  disc {grads[2].numpy()}  rbox {grads[3].numpy()}  betas {grads[1].numpy().ravel()}")
def Jat(th, be, dn, rn):
    ph, bf, _ = make(th, be, dn, rn); return forward_backward(ph, cfgs, mics, p_obs, want_grad=False, beta_fn=bf)[0]
for name, arr, gi, i in (("theta0", th0, 0, 0), ("theta2", th0, 0, 2), ("disc_cx", d0, 2, 0), ("disc_r", d0, 2, 2), ("rbox_cx", rb0, 3, 0), ("rbox_hw", rb0, 3, 2), ("beta0re", b0, 1, (0, 0))):
    for eps in (1e-5, 1e-3, 1e-2):
        fd = []
        for sgn in (+1, -1):
            a = [th0.copy(), b0.copy(), d0.copy(), rb0.copy()]; a[gi][i] += sgn*eps; fd.append(Jat(*a))
        fdg = (fd[0] - fd[1])/(2*eps); ag = grads[gi][i].item()
        print(f"  {name:8s} eps {eps:.0e}: adjoint {ag:+.4e}  FD {fdg:+.4e}  ratio {ag/fdg if fdg else float('nan'):+.3f}")
# descent test along -grad (Adam-like sign step of size h on each group)
for h in (1e-3, 3e-3, 1e-2):
    a = [th0 - h*np.sign(grads[0].numpy()), b0 - h*np.sign(grads[1].numpy()), d0 - h*np.sign(grads[2].numpy()), rb0 - h*np.sign(grads[3].numpy())]
    print(f"  sign-step h {h:.0e}: J {10*np.log10(Jat(*a)):.2f} dB (was {10*np.log10(J):.2f})")
    a = [th0 - h*np.sign(grads[0].numpy()), b0, d0, rb0]; print(f"     walls only: {10*np.log10(Jat(*a)):.2f}", end="")
    a = [th0, b0, d0 - h*np.sign(grads[2].numpy()), rb0 - h*np.sign(grads[3].numpy())]; print(f"  objs only: {10*np.log10(Jat(*a)):.2f}", end="")
    a = [th0, b0 - h*np.sign(grads[1].numpy()), d0, rb0]; print(f"  beta only: {10*np.log10(Jat(*a)):.2f}")

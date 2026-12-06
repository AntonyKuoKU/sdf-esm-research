# Finite-difference check of the adjoint gradient WITH Robin walls: truth = realistic rectangle without objects
# (wobble +-1 cm, per-wall beta), model = clean rectangle (x0,y0,x1,y1) + 4 complex admittances.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, time, dataclasses, numpy as np, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
from diffesm import TorchPhi, forward_backward, rect_robin_model
from fem_cache import get_fem_room
from scene import scene_cfgs
from rooms_real import make_rect, BETA_SET
from geometry_sdf_proj import SDFGeometryProj
import method_b_esm as b
torch.set_default_dtype(torch.float64)
T = make_rect(objs=False); f = float(sys.argv[1]) if len(sys.argv) > 1 else 500.0
cfg = dataclasses.replace(scene_cfgs([f], M=10, src=T["src"])[0], snr_db=30.0, known_strength=False)
fem = get_fem_room(T["name"], T, cfg.k); geo_t = SDFGeometryProj(T["sdf"](), T["bbox"]); src = np.array([T["src"]])
rng = np.random.default_rng(0); mics = geo_t.sample_interior(10, rng, margin=cfg.mic_margin, avoid=src[0], avoid_r=cfg.mic_margin)
p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(10) + 1j*rng.standard_normal(10))
def run(theta_np, betas_np, want_grad=True):
    theta = torch.tensor(theta_np, requires_grad=want_grad); betas = torch.tensor(betas_np, requires_grad=want_grad)
    phi_fn, beta_fn, params = rect_robin_model(theta, betas); phi = TorchPhi(phi_fn, params, T["bbox"])
    return forward_backward(phi, [cfg], mics, [p_obs], want_grad=want_grad, beta_fn=beta_fn)
B_true = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
for lab, th, be in (("true dims, true beta", [0, 0, 5, 4], B_true), ("true dims, rigid", [0, 0, 5, 4], np.zeros((4, 2))), ("+3 cm, true beta", [-0.03, 0.03, 5.03, 3.97], B_true)):
    J, *_ = run(np.array(th, float), be, want_grad=False); print(f"J {lab:22s}: {10*np.log10(J):7.2f} dB", flush=True)
th0 = np.array([0.02, -0.01, 5.03, 3.98]); be0 = B_true*0.7 + 0.01
t0 = time.time(); J, Js, grads, geoms = run(th0, be0); print(f"\nJ at perturbed start {10*np.log10(J):.2f} dB, Nc {len(geoms[0]['col'])}, adjoint {time.time()-t0:.1f}s", flush=True)
print("theta grads", grads[0].numpy()); print("beta grads\n", grads[1].numpy())
for i in range(4):
    fd = []
    for sg in (+1, -1):
        th = th0.copy(); th[i] += sg*1e-5; fd.append(run(th, be0, want_grad=False)[0])
    fdg = (fd[0] - fd[1])/2e-5; print(f"theta[{i}]: adjoint {grads[0][i].item():+.4e}  FD {fdg:+.4e}  ratio {grads[0][i].item()/fdg:.4f}", flush=True)
for (i, j) in ((0, 0), (1, 1), (2, 0), (3, 1)):
    fd = []
    for sg in (+1, -1):
        be = be0.copy(); be[i, j] += sg*1e-5; fd.append(run(th0, be, want_grad=False)[0])
    fdg = (fd[0] - fd[1])/2e-5; print(f"beta[{i},{j}]: adjoint {grads[1][i, j].item():+.4e}  FD {fdg:+.4e}  ratio {grads[1][i, j].item()/fdg:.4f}", flush=True)
print("GRADCHECK DONE")

# ---- part 2: FD with the SAMPLING HELD FIXED (what the straight-through adjoint differentiates)
from diffesm import assemble, solve
def J_fixed(theta_np, betas_np, base):
    theta = torch.tensor(theta_np); betas = torch.tensor(betas_np); phi_fn, beta_fn, _ = rect_robin_model(theta, betas); phi = TorchPhi(phi_fn, [theta, betas], T["bbox"])
    g = dict(base); lam = cfg.wavelength
    def proj(P, level):
        y = phi.sdf(P); gr = phi.grad(P); return P - ((y - level)/np.sum(gr*gr, 1))[:, None]*gr, gr/np.linalg.norm(gr, axis=1, keepdims=True)
    g["Z"], _ = proj(base["Z"], cfg.delta_frac*lam); g["col"], g["n"] = proj(base["col"], 0.0)
    bt = beta_fn(g["col"]).numpy(); A, bb, s_obs, s_bc = assemble(cfg, mics, p_obs, g, beta_col=bt); c, r, J = solve(A, bb, cfg.lam_reg)
    return J/(float(np.sum(np.abs(p_obs)**2))*s_obs**2)
base = geoms[0]; print("\nfixed-sampling FD:")
for i in range(4):
    fd = []
    for sg in (+1, -1):
        th = th0.copy(); th[i] += sg*1e-5; fd.append(J_fixed(th, be0, base))
    fdg = (fd[0] - fd[1])/2e-5; print(f"theta[{i}]: adjoint {grads[0][i].item():+.4e}  FD(fixed) {fdg:+.4e}  ratio {grads[0][i].item()/fdg:.4f}", flush=True)
# ---- part 3: how rough is the fully resampled objective?  scan x1 over +-5 cm
print("\nscan of J (dB) vs x1 offset, full resampling | fixed sampling from the start geometry:")
for d in np.arange(-0.05, 0.0501, 0.01):
    th = np.array([0, 0, 5 + d, 4], float); Jr = run(th, B_true, want_grad=False)[0]; Jf = J_fixed(th, B_true, base)
    print(f"  dx1 {100*d:+5.1f} cm: resampled {10*np.log10(Jr):7.2f}   fixed {10*np.log10(Jf):7.2f}", flush=True)

# X2: neural residual psi learned from MICROPHONE observations (no geometry data) on the known L-room skeleton.
#   truth : L-room + bump (a 10 cm, W 40 cm) FEM, 500/700/1000 Hz, M = 10, SNR 30 dB (same mics/noise as E5 seeds)
#   model : phi = phi_L(x) + w(x) dphi_psi(x)   (HybridSDF: gate r0, residual MLP with positional encoding)
#   loss  : J_acoustic (envelope objective, adjoint gradient via diffesm) + lam_eik * Eikonal + lam_res * |dphi|
#   schedule (hopping for gradient descent): 500 Hz -> 500+700 -> 500+700+1000
# Run from NeuralSDF_ESM:  python experiments/03_neural_residual/X2_learn_residual/run_x2_neural.py --seed 0
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse
from pathlib import Path
import numpy as np, torch, dataclasses
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT/"lib")); 
import matplotlib; matplotlib.use("Agg")
torch.set_default_dtype(torch.float64)
from diffesm import TorchPhi, forward_backward, completion_nmse, lroom_sdf_t
from objroom import Observations, make_cfgs
from rooms_hybrid import make_lroom_bump, lroom_bump_outline, PolygonSDF, bump_profile
from hybrid_sdf import HybridSDF
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--M", type=int, default=10); ap.add_argument("--a", type=float, default=0.10)
ap.add_argument("--width", type=int, default=64); ap.add_argument("--pe", type=int, default=4); ap.add_argument("--r0", type=float, default=0.15)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--steps", type=int, nargs=3, default=[150, 150, 200])
ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--eval_every", type=int, default=0); ap.add_argument("--es_div", type=float, default=4); ap.add_argument("--col_div", type=float, default=5); ap.add_argument("--lam_eik", type=float, default=0.1); ap.add_argument("--lam_res", type=float, default=0.01); ap.add_argument("--tag", default="")
args = ap.parse_args()

TRUE = np.array([2.8, args.a, 0.40]); RT = make_lroom_bump(x0=2.8, a=args.a, W=0.40); bbox = RT["bbox"]
class BumpRoom:                                   # identical to run_e5 -> identical microphones / noise for a given seed
    bbox, src = RT["bbox"], RT["src"]
    def sdf(self, p): return PolygonSDF(lroom_bump_outline(x0=p[0], a=p[1], W=p[2]))
FREQS = [500.0, 700.0, 1000.0]; cfgs = [dataclasses.replace(c, es_spacing_frac=1/args.es_div, col_spacing_frac=1/args.col_div) for c in make_cfgs(FREQS, M=args.M)]; fems = [get_fem_room(RT["name"], RT, c.k) for c in cfgs]
obs = Observations(BumpRoom(), TRUE, fems, cfgs, args.M, args.seed, snr_db=args.snr); sdf_true = RT["sdf"]()

# model
lo = np.array(bbox[:2]) - 0.5; hi = np.array(bbox[2:]) + 0.5; center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
csg = lambda p: lroom_sdf_t(p, torch.tensor(4.0), torch.tensor(6.0), torch.tensor(2.0), torch.tensor(3.0))
net = HybridSDF(csg, RT["csg_corners"], center, scale, r0=args.r0, width=args.width, gate=True, pe=args.pe).double()
ctr = torch.as_tensor(center); phi_fn = lambda x: net((x - ctr)/scale)*scale
params = list(net.net.parameters()); phi = TorchPhi(phi_fn, params, bbox)
opt = torch.optim.Adam(params, lr=args.lr)

def reg_losses():
    """Eikonal in a band around the skeleton walls + L1 prior on the residual (torch, differentiable)"""
    rng = np.random.default_rng(); X = lo + rng.random((2048, 2))*(hi - lo)
    Xt = torch.as_tensor(X).requires_grad_(True); y = phi_fn(Xt); g, = torch.autograd.grad(y, Xt, torch.ones_like(y), create_graph=True)
    band = (y.abs() < 0.3).detach()
    l_eik = ((torch.linalg.norm(g, dim=1) - 1.0)**2)[band].mean() if band.any() else torch.zeros(())
    l_res = net.residual((Xt - ctr)/scale).abs().mean()*scale
    return l_eik, l_res

def profile_error():
    """bottom-wall profile from the learned phi (projection of (x, 0) onto phi = 0) vs the true bump, mm"""
    xs = np.linspace(1.6, 4.0, 241); P = np.stack([xs, np.zeros_like(xs)], 1)
    g = SDFGeometryProj(phi.sdf, bbox, grad_fn=phi.grad); Pp, _ = g.project(P, 0.0)
    d = (Pp[:, 1] - bump_profile((xs - TRUE[0])/TRUE[2], TRUE[1]))*1e3
    return float(np.sqrt(np.mean(d**2))), float(np.abs(d).max()), Pp

def evaluate(tag):
    geoms = [phi.geometry(c) for c in cfgs]
    J, Js, _, _ = forward_backward(phi, cfgs, obs.mics, obs.p_obs, geoms=geoms, want_grad=False)
    comp = completion_nmse(phi, cfgs, obs.mics, obs.p_obs, obs.pin, obs.p_gt, obs.mask, geoms=geoms)
    zero = 1e3*float(np.sqrt(np.mean(sdf_true(geoms[2]["col"])**2)))
    prms, pmax, _ = profile_error()
    r = dict(tag=tag, J_dB=[10*np.log10(j) for j in Js], completion=comp, completion_mean_dB=float(np.mean(comp)), zero_rms_mm=zero, profile_rms_mm=prms, profile_max_mm=pmax,
             n_wedge=0 if geoms[2]["extra"] is None else geoms[2]["extra"].field(obs.mics[:1]).shape[1])
    print(f"  [{tag}] J {np.round(r['J_dB'],1)} dB  completion {comp[0]:.1f}/{comp[1]:.1f}/{comp[2]:.1f} (mean {r['completion_mean_dB']:.1f})  wall rms {zero:.2f} mm  profile rms/max {prms:.1f}/{pmax:.1f} mm  wedge {r['n_wedge']}", flush=True)
    return r

upper = completion_nmse(TorchPhi(lambda x: torch.as_tensor(sdf_true(x.detach().numpy())), [], bbox), cfgs, obs.mics, obs.p_obs, obs.pin, obs.p_gt, obs.mask) if False else None
hist = []; log = dict(args=vars(args), seed=args.seed, evals=[], hist=hist)
print(f"[X2 seed {args.seed}] M={args.M}, width {args.width}, pe {args.pe}, r0 {args.r0}, lr {args.lr}, steps {args.steps}", flush=True)
log["evals"].append(evaluate("init"))
phases = [[0], [0, 1], [0, 1, 2]]; step = 0; t0 = time.time()
for ph, nsteps in zip(phases, args.steps):
    for it in range(nsteps):
        step += 1
        J, Js, grads, _ = forward_backward(phi, [cfgs[i] for i in ph], obs.mics, [obs.p_obs[i] for i in ph])
        for p, g in zip(params, grads):
            p.grad = None if g is None else g.clone()
        l_eik, l_res = reg_losses(); (args.lam_eik*l_eik + args.lam_res*l_res).backward()
        opt.step()
        hist.append(dict(step=step, J=J, J_dB=10*np.log10(J/len(ph)), eik=float(l_eik), res=float(l_res)))
        if args.eval_every and step % args.eval_every == 0:
            log["evals"].append(dict(evaluate(f"step {step}"), step=step))
        if step % 25 == 0 or it == nsteps - 1:
            print(f"  step {step:4d} (freqs {[int(FREQS[i]) for i in ph]}): J {10*np.log10(J/len(ph)):6.1f} dB  eik {float(l_eik):.3e}  res {float(l_res)*1e3:.1f} mm  [{time.time()-t0:.0f}s]", flush=True)
    log["evals"].append(dict(evaluate(f"after phase {len(ph)}f"), step=step))
    (HERE/f"x2_seed{args.seed}{args.tag}.json").write_text(json.dumps(log, indent=1) + "\n")
prms, pmax, Pp = profile_error(); log["profile_xy"] = Pp.tolist()
torch.save(net.state_dict(), HERE/f"x2_net_seed{args.seed}{args.tag}.pt")
(HERE/f"x2_seed{args.seed}{args.tag}.json").write_text(json.dumps(log, indent=1) + "\n")
print("ALL DONE")

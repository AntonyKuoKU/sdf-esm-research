# X3: joint estimation of the room skeleton theta = (Lx, Ly, cx, cy) and the neural residual psi.
#   truth : plain L-room 4x6 with cut 2x3 (so the true residual is 0); FEM 500/700/1000 Hz; M mics, SNR 30 dB
#   init  : theta scaled by (1 + err) (10 % wrong dimensions, as in the gallery (d) failure case), psi = 0
#   model : phi = phi_L(x; theta) + w(x; corners(theta)) * dphi_psi(x)     (gate follows theta)
#   phases: (0) coarse 1-D line searches on each theta component at the lowest frequency (global init)
#           (1) theta only, Adam, hopping 500 -> 700 -> 1000 ;  (2) theta + psi jointly at all frequencies
# Run from NeuralSDF_ESM:  python experiments/03_neural_residual/X3_joint_theta_psi/run_x3_joint.py --err 0.10 --seed 0
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT/"lib")); 
import matplotlib; matplotlib.use("Agg")
torch.set_default_dtype(torch.float64)
from diffesm import TorchPhi, forward_backward, completion_nmse, lroom_sdf_t
from objroom import Observations, make_cfgs
from neural_sdf import SDFNet
from hybrid_sdf import smootherstep
from geometry_sdf import sdf_lroom
from fem_cache import get_fem

ap = argparse.ArgumentParser()
ap.add_argument("--err", type=float, default=0.10); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--width", type=int, default=64); ap.add_argument("--pe", type=int, default=4); ap.add_argument("--r0", type=float, default=0.15)
ap.add_argument("--lr_theta", type=float, default=5e-3); ap.add_argument("--lr_psi", type=float, default=1e-3)
ap.add_argument("--steps1", type=int, nargs=3, default=[80, 80, 80]); ap.add_argument("--steps2", type=int, default=150)
ap.add_argument("--lam_eik", type=float, default=0.1); ap.add_argument("--lam_res", type=float, default=0.03); ap.add_argument("--lam_rep", type=float, default=0.1); ap.add_argument("--no_psi", action="store_true"); ap.add_argument("--tag", default=""); ap.add_argument("--init", default="none", choices=["none", "linesearch", "grid4"]); ap.add_argument("--freqs", type=float, nargs="+", default=[100., 150., 200., 300., 500., 700., 1000.]); ap.add_argument("--steps_each", type=int, default=60); ap.add_argument("--ladder_from", type=int, default=0); ap.add_argument("--psi_from_joint", action="store_true", help="residual switched off until the joint phase")
args = ap.parse_args()

THETA_TRUE = np.array([4.0, 6.0, 2.0, 3.0]); bbox_true = (0, 0, 4.0, 6.0)
class TrueRoom:
    bbox, src = bbox_true, (1.3, 2.1)
    def sdf(self, p): return sdf_lroom(*THETA_TRUE)
FREQS = args.freqs; cfgs = make_cfgs(FREQS, M=args.M); fems = [get_fem("lroom", c.k) for c in cfgs]; TOP = list(range(len(FREQS)))[-3:]; LOW = list(range(len(FREQS)))[:3]
obs = Observations(TrueRoom(), None, fems, cfgs, args.M, args.seed, snr_db=args.snr); sdf_true = sdf_lroom(*THETA_TRUE)

# ---- model: theta (metres, trainable) + gated residual net whose gate follows the skeleton corners
theta = torch.tensor(THETA_TRUE*(1 + args.err), requires_grad=True)
bbox_model = (0, 0, 4.0*(1 + abs(args.err)) + 0.2, 6.0*(1 + abs(args.err)) + 0.2)
lo = np.array(bbox_model[:2]) - 0.5; hi = np.array(bbox_model[2:]) + 0.5; center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2); ctr = torch.as_tensor(center)
net = SDFNet(args.width, 4, pe=args.pe).double()
with torch.no_grad(): net.layers[-1].weight.zero_(); net.layers[-1].bias.zero_()     # residual exactly 0 at start
def corners(th):
    Lx, Ly, cx, cy = th; z = torch.zeros((), dtype=th.dtype)
    return torch.stack([torch.stack([z, z]), torch.stack([Lx, z]), torch.stack([Lx, cy]), torch.stack([cx, cy]), torch.stack([cx, Ly]), torch.stack([z, Ly])])
PSI_ON = [not args.psi_from_joint]
def phi_fn(x):
    base = lroom_sdf_t(x, *theta)
    if args.no_psi or not PSI_ON[0]: return base
    d = torch.cdist(x, corners(theta)).min(dim=-1).values
    return base + smootherstep(d/args.r0)*net((x - ctr)/scale)*scale
params_psi = list(net.parameters()); phi = TorchPhi(phi_fn, [theta] + params_psi, bbox_model)

def reg_losses():
    rng = np.random.default_rng(); X = lo + rng.random((2048, 2))*(hi - lo); Xt = torch.as_tensor(X).requires_grad_(True)
    y = phi_fn(Xt); g, = torch.autograd.grad(y, Xt, torch.ones_like(y), create_graph=True); band = (y.abs() < 0.3).detach()
    l_eik = ((torch.linalg.norm(g, dim=1) - 1.0)**2)[band].mean() if band.any() else torch.zeros(())
    l_res = (net((Xt - ctr)/scale)*scale).abs().mean() if not args.no_psi else torch.zeros(())
    l_rep = torch.exp(-100.0*(y/scale).abs())[~band].mean() if (~band).any() else torch.zeros(())   # no zero set away from the walls
    return l_eik, l_res + (args.lam_rep/max(args.lam_res, 1e-9))*l_rep

def evaluate(tag):
    geoms = [phi.geometry(c) for c in cfgs]
    J, Js, _, _ = forward_backward(phi, cfgs, obs.mics, obs.p_obs, geoms=geoms, want_grad=False)
    comp = completion_nmse(phi, [cfgs[i] for i in TOP], obs.mics, [obs.p_obs[i] for i in TOP], obs.pin, [obs.p_gt[i] for i in TOP], obs.mask, geoms=[geoms[i] for i in TOP])
    zero = 1e3*float(np.sqrt(np.mean(sdf_true(geoms[-1]["col"])**2)))
    th = theta.detach().numpy(); r = dict(tag=tag, theta=th.tolist(), theta_err_mm=(1e3*(th - THETA_TRUE)).tolist(), J_dB=[10*np.log10(j) for j in Js], completion=comp, completion_mean_dB=float(np.mean(comp)), zero_rms_mm=zero)
    print(f"  [{tag}] theta {np.round(th,3).tolist()} (err mm {np.round(1e3*(th-THETA_TRUE),0).tolist()})  J {np.round(r['J_dB'],1)}  completion mean {r['completion_mean_dB']:.1f}  wall rms {zero:.1f} mm", flush=True)
    return r

log = dict(args=vars(args), evals=[], hist=[]); print(f"[X3 seed {args.seed}] err {args.err}, M {args.M}, psi {'off' if args.no_psi else 'on'}", flush=True)
log["evals"].append(evaluate("init"))
# ---- phase 0: coordinate-wise line searches at the lowest frequency (2 sweeps)
def J_at(th_np, idx):
    with torch.no_grad(): theta.copy_(torch.as_tensor(th_np))
    J, *_ = forward_backward(phi, [cfgs[i] for i in idx], obs.mics, [obs.p_obs[i] for i in idx], want_grad=False); return J
t0 = time.time()
if args.init == "none":
    pass
elif args.init == "linesearch":
    for sweep in range(2):
        for i in range(4):
            th = theta.detach().numpy().copy(); best = (np.inf, th[i])
            span = THETA_TRUE[i]*abs(args.err)*1.5
            for v in np.linspace(th[i] - span, th[i] + span, 13):
                t2 = th.copy(); t2[i] = v
                if not (t2[2] < t2[0] - 0.5 and t2[3] < t2[1] - 0.5 and t2[2] > 1.0 and t2[3] > 1.0): continue
                J = J_at(t2, [0]); best = min(best, (J, v))
            th[i] = best[1]; J_at(th, [0])
        print(f"  line-search sweep {sweep}: theta {np.round(theta.detach().numpy(),3).tolist()} [{time.time()-t0:.0f}s]", flush=True)
else:                                   # 4-D grid of scale factors around the rough dimensions, lowest frequency; top-3 -> hop (500/700/1000, theta only) -> select by 3f J
    th0 = theta.detach().numpy().copy(); facs = np.array([0.84, 0.88, 0.92, 0.96, 1.0, 1.04]); cand = []
    for f0 in facs:
        for f1 in facs:
            for f2 in facs:
                for f3 in facs:
                    t2 = th0*np.array([f0, f1, f2, f3])
                    if not (t2[2] < t2[0] - 0.5 and t2[3] < t2[1] - 0.5): continue
                    cand.append((J_at(t2, [0]), t2))
    cand.sort(key=lambda t: t[0]); print(f"  grid4: {len(cand)} points in {time.time()-t0:.0f}s; best@500Hz {np.round(cand[0][1],3).tolist()} J {10*np.log10(cand[0][0]):.1f} dB; true J {10*np.log10(J_at(THETA_TRUE,[0])):.1f} dB", flush=True)
    # re-rank the top-30 (500 Hz) by the 3-frequency objective: ghosts of the lambda/2 comb do not survive this
    rer = sorted([(J_at(tg, LOW), tg) for _, tg in cand[:30]], key=lambda t: t[0])
    print(f"  re-ranked by the 3 lowest freqs: best {np.round(rer[0][1],3).tolist()} J {10*np.log10(rer[0][0]/3):.1f} dB (true {10*np.log10(J_at(THETA_TRUE,LOW)/3):.1f} dB) [{time.time()-t0:.0f}s]", flush=True)
    finals = []
    for Jg, tg in rer[:3]:
        with torch.no_grad(): theta.copy_(torch.as_tensor(tg))
        opt0 = torch.optim.Adam([theta], lr=args.lr_theta)
        for ph in [[i] for i in LOW]:
            for it in range(40):
                J, Js, grads, _ = forward_backward(phi, [cfgs[i] for i in ph], obs.mics, [obs.p_obs[i] for i in ph]); theta.grad = grads[0]; opt0.step()
        Jf = J_at(theta.detach().numpy().copy(), LOW); finals.append((Jf, theta.detach().numpy().copy()))
        print(f"    candidate {np.round(tg,3).tolist()} -> {np.round(finals[-1][1],3).tolist()}  J3f {10*np.log10(Jf/3):.1f} dB [{time.time()-t0:.0f}s]", flush=True)
    finals.sort(key=lambda t: t[0])
    with torch.no_grad(): theta.copy_(torch.as_tensor(finals[0][1]))
if args.init != "none": log["evals"].append(evaluate("after global init"))
# ---- phase 1: theta only, hopping
opt_t = torch.optim.Adam([theta], lr=args.lr_theta); step = 0
for ph, n in zip([[i] for i in range(args.ladder_from, len(FREQS))], [args.steps_each]*len(FREQS)):
    for it in range(n):
        step += 1; J, Js, grads, _ = forward_backward(phi, [cfgs[i] for i in ph], obs.mics, [obs.p_obs[i] for i in ph])
        theta.grad = grads[0]; opt_t.step(); log["hist"].append(dict(step=step, J_dB=10*np.log10(J/len(ph)), theta=theta.detach().numpy().tolist()))
        if step % 30 == 0: print(f"  step {step:4d} theta-only {[int(FREQS[i]) for i in ph]}: J {10*np.log10(J/len(ph)):6.1f} dB  theta {np.round(theta.detach().numpy(),3).tolist()} [{time.time()-t0:.0f}s]", flush=True)
log["evals"].append(evaluate("after theta-only"))
(HERE/f"x3_err{args.err}_seed{args.seed}{args.tag}.json").write_text(json.dumps(log, indent=1) + "\n")
# ---- phase 2: joint
if not args.no_psi:
    PSI_ON[0] = True
    opt = torch.optim.Adam([{"params": [theta], "lr": args.lr_theta*0.3}, {"params": params_psi, "lr": args.lr_psi}])
    for it in range(args.steps2):
        step += 1; J, Js, grads, _ = forward_backward(phi, [cfgs[i] for i in TOP], obs.mics, [obs.p_obs[i] for i in TOP])
        for p, g in zip([theta] + params_psi, grads): p.grad = None if g is None else g.clone()
        l_eik, l_res = reg_losses(); (args.lam_eik*l_eik + args.lam_res*l_res).backward(); opt.step()
        log["hist"].append(dict(step=step, J_dB=10*np.log10(J/3), theta=theta.detach().numpy().tolist(), res_mm=float(l_res)*1e3))
        if step % 25 == 0: print(f"  step {step:4d} joint: J {10*np.log10(J/3):6.1f} dB  theta {np.round(theta.detach().numpy(),3).tolist()}  res {float(l_res)*1e3:.1f} mm [{time.time()-t0:.0f}s]", flush=True)
    log["evals"].append(evaluate("after joint"))
(HERE/f"x3_err{args.err}_seed{args.seed}{args.tag}.json").write_text(json.dumps(log, indent=1) + "\n"); print("ALL DONE")

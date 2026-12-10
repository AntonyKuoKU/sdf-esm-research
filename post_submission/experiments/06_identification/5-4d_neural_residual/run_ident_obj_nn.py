# 5-4 (d): the NEURAL version of 5-4 (b) - identify an object of UNKNOWN SHAPE together with the walls and the admittances.
#   phi = max(phi_rect(theta), -phi_obj),  phi_obj(p) = |p - c| - r0 + g(|p - c|/r0) psi(u; w),  u = (p - c)/r0  (object frame)
#   psi = ResidualMLP (lib/nnres.py, 2-D positional encoding, tanh, zero-initialised last layer): a general 2-D neural residual on the
#   disc skeleton (not restricted to star-shaped radial profiles); g = smootherstep radial gate vanishing near the centre.
#   Truth, objective, sampler, staging, evaluation as 5-4 (b) (run_ident_obj.py); --model disc / rbox references unchanged.
# Truth: realroom/rooms_obj.make_rect_obj = realistic rectangle (+-1 cm wobble, per-wall beta) + one rigid filleted box
# (0.70 x 0.50 m) that the model is not told about.  Objective: low-f marginal likelihood, analytic sampler, autodelta,
# frequency staging (walls+beta+disc first, Fourier residual added at the lowest band, then higher bands; case (a) protocol).
# --model disc : K = 0 (the cost of a round object);  --model rbox : parametric filleted box (cx, cy, hw, hh) = "shape told".
# Run: python experiments/06_identification/5-4d_neural_residual/run_ident_obj_nn.py --pe 4 --tag _nn_pe4
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, box_sdf_t, rbox_sdf_t
import likelihood_torch as lt
from fem_cache import get_fem_room
from scene import scene_cfgs, obj_sdf
from evalgeo import Context
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET, _wobbled_polygon, _make
from rooms_obj import make_rect_obj, radial_profile
from tol_model import Model
from nnres import ResidualMLP, smootherstep, StepCap, warm_step_lambda
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--kind", default="box", choices=["box", "ell"])
ap.add_argument("--pe", type=int, default=4, help="positional-encoding octaves in the object frame u = (p - c)/r0 (finest wavelength = 2 r0 / 2^(pe-1))")
ap.add_argument("--width", type=int, default=64); ap.add_argument("--depth", type=int, default=3); ap.add_argument("--s_out", type=float, default=0.10, help="output scale of the residual (m)")
ap.add_argument("--g_in", type=float, default=0.3, help="radial gate: residual exactly 0 for |p - c| < g_in r0, full from g_out r0"); ap.add_argument("--g_out", type=float, default=0.6)
ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stages", default="100,200;100,200;300;500;700,1000"); ap.add_argument("--iters_per", type=int, default=100)
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_obj", type=float, default=0.01); ap.add_argument("--lr_w", type=float, default=0.02)
ap.add_argument("--prior_w", type=float, default=0.10, help="pointwise Gaussian prior std of psi on the skeleton circle (m); 0 = none"); ap.add_argument("--n_prior", type=int, default=36)
ap.add_argument("--w_from_stage", type=int, default=1, help="first stage in which the residual is optimised (walls + beta + disc only before)")
ap.add_argument("--prior_on", default="boundary", choices=["skeleton", "boundary"], help="where the pointwise prior on psi is evaluated: the fixed skeleton circle r = r0 (12/10 runs) or the CURRENT object boundary (= prior on the radial displacement, the analogue of the Fourier-coefficient prior of 5-4 (b))")
ap.add_argument("--psi_cap", type=float, default=0.005, help="trust region: max |delta psi| per optimiser step around the object (m); 0 = off")
ap.add_argument("--warmup", type=int, default=10, help="linear lr warm-up iterations at the start of every stage (Adam is re-created per stage)")
ap.add_argument("--model", default="res", choices=["res", "disc", "rbox"]); ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--obj_err", type=float, default=0.20)
ap.add_argument("--r_start", type=float, default=0.30); ap.add_argument("--gradcheck", type=int, default=0, help="1: FD check of the gradient at the start (200 Hz) and exit"); ap.add_argument("--gc_h", type=float, default=1e-4); ap.add_argument("--gc_pert", type=float, default=0.02)
ap.add_argument("--tag", default="")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"ident_obj{args.tag}.json"
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]
EVAL = [100.0, 200.0, 300.0, 500.0, 700.0, 1000.0]
FREQS = sorted({f for s in STAGES for f in s} | set(EVAL)); fidx = {f: i for i, f in enumerate(FREQS)}
T = make_rect_obj(args.kind, seed=args.seed); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]]); O_TRUE = np.array(T["obj_true"], float)
OBJ_SDF_TRUE = obj_sdf("rbox", list(O_TRUE))
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in FREQS]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ev = [fidx[f] for f in EVAL]; ctxs = [Context(sdf_t, geo_t, cfgs[i], fems[i]) for i in ev]
log(f"truth {T['name']} ({args.kind} {O_TRUE.tolist()}), model {args.model}, stages {STAGES}, M {args.M}, FEM ready")

# ---------------------------------------------------------------- data
rng = np.random.default_rng(1000*args.seed + args.M)
mics = geo_t.sample_interior(args.M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
p_obs = [None]*len(FREQS)
for f in EVAL + [f for f in FREQS if f not in EVAL]:
    i = fidx[f]; cfg, fem = cfgs[i], fems[i]
    p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-args.snr/20)
    p_obs[i] = p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M))
th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 4)*rng.uniform(0.5, 1.0, 4); b0 = np.tile([0.03, 0.0], (4, 1))
a1 = rng.uniform(0, 2*np.pi); r1 = rng.uniform(0.8, 1.0)*args.obj_err; c0 = O_TRUE[:2] + r1*np.array([np.cos(a1), np.sin(a1)])

# ---------------------------------------------------------------- model
theta = torch.tensor(th0); betas = torch.tensor(b0)
if args.model == "rbox": obj = torch.tensor(np.r_[c0, 0.30, 0.30])                 # cx, cy, hw, hh
else: obj = torch.tensor(np.r_[c0, args.r_start])                                   # cx, cy, r0
net = ResidualMLP(pe=args.pe, width=args.width, depth=args.depth, s_out=args.s_out, seed=args.seed) if args.model == "res" else None
K = net.n_params() if net is not None else 0
ALPHA_P = torch.linspace(0, 2*np.pi, args.n_prior + 1)[:-1]
_ad = torch.linspace(0, 2*np.pi, 4*args.n_prior + 1)[:-1]       # step-cap reference: net inputs on 3 rings (r/r0 = 0.8, 1, 1.2) around the object
U_CAP = torch.cat([rr*torch.stack([torch.cos(_ad), torch.sin(_ad)], 1) for rr in (0.8, 1.0, 1.2)], 0)
def psi(p):
    d = p - obj[:2]; r = torch.sqrt((d**2).sum(-1) + 1e-14); u = d/obj[2]
    g = smootherstep((r/obj[2] - args.g_in)/(args.g_out - args.g_in)); return g*net(u)
def phi_obj(p):
    d = p - obj[:2]; r = torch.sqrt((d**2).sum(-1) + 1e-14)
    if args.model == "rbox": return rbox_sdf_t(p, obj[0], obj[1], obj[2], obj[3])
    if args.model == "disc": return r - obj[2]
    return r - obj[2] + psi(p)
def phi_fn(p): return torch.maximum(box_sdf_t(p, theta[0], theta[1], theta[2], theta[3]), -phi_obj(p))
def skel_pts():
    with torch.no_grad(): return obj[:2] + obj[2]*torch.stack([torch.cos(ALPHA_P), torch.sin(ALPHA_P)], 1)
def prior_points():
    if args.prior_on == "skeleton": return skel_pts()
    _, inner = obj_loops()
    if not inner: return skel_pts()
    Z = np.concatenate([np.asarray(L) for L in inner], 0); return torch.tensor(Z[::max(1, len(Z)//args.n_prior)])
def prior_value_and_grad():
    for p in net.params: p.grad = None
    C = prior_points().detach()                      # (no torch.no_grad here: phi.grad inside oriented_loops needs autograd)
    v = (args.n_prior/len(C))*(psi(C)**2).sum()/(2*args.prior_w**2); v.backward()
    return float(v.detach()), [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for p in net.params]
def w_absmax_cm():
    if net is None: return 0.0
    with torch.no_grad(): return float(100*psi(skel_pts()).abs().max())
def wall_dist(col):
    x0, y0, x1, y1 = theta.detach().numpy(); return np.stack([np.abs(col[:, 1] - y0), np.abs(col[:, 0] - x1), np.abs(col[:, 1] - y1), np.abs(col[:, 0] - x0)], 1)
def obj_sdf_np(pts):
    with torch.no_grad(): return phi_obj(torch.as_tensor(np.atleast_2d(pts))).numpy()
def beta_fn(col_np):
    col = np.atleast_2d(col_np); dw = wall_dist(col); wid = torch.as_tensor(np.argmin(dw, axis=1))
    on_obj = torch.as_tensor(np.abs(obj_sdf_np(col)) < dw.min(1)); bt = torch.complex(betas[wid, 0], betas[wid, 1]); return torch.where(on_obj, torch.zeros_like(bt), bt)
params = [theta, betas, obj] + (net.params if net is not None else []); NP = len(params) - 3
phi = TorchPhi(phi_fn, params, T["bbox"]); phi.wedges = False; phi.z_split = False; phi.corner_min_turn = 45.0; phi.autodelta = True
log(f"model {args.model}: object params {obj.numel()} + neural residual {K} weights (pe {args.pe} -> finest wavelength {2*args.r_start/2**(args.pe-1):.3f} m at r0 {args.r_start}, width {args.width}, depth {args.depth}, s_out {args.s_out}, radial gate {args.g_in}-{args.g_out} r0); "
    f"start walls {np.round(1e3*(th0 - TH_TRUE), 0)} mm, centre {1e3*r1:.0f} mm off, prior std {args.prior_w} m on {args.n_prior} circle points")

# ---------------------------------------------------------------- evaluation helpers
ALPHA = np.linspace(-np.pi, np.pi, 360, endpoint=False); RHO_TRUE = radial_profile(OBJ_SDF_TRUE, O_TRUE[:2], ALPHA)
def obj_loops():
    geo = SDFGeometryProj(phi.sdf, T["bbox"], grad_fn=phi.grad, corner_min_turn_deg=45.0); loops = geo.oriented_loops(0.0)
    loops = sorted(loops, key=len); return loops[-1], loops[:-1]
def shape_metrics():
    """radial profile around the TRUE centre (ray casting on the model object SDF), area, centroid"""
    rho_e = radial_profile(obj_sdf_np, O_TRUE[:2], ALPHA); ok = np.isfinite(rho_e); e = rho_e - RHO_TRUE
    area_t = 0.5*np.mean(RHO_TRUE**2)*2*np.pi; area_e = 0.5*np.nanmean(rho_e**2)*2*np.pi if ok.any() else float("nan")
    return dict(radial_rms_mm=float(1e3*np.sqrt(np.mean(e[ok]**2))) if ok.any() else float("nan"), radial_max_mm=float(1e3*np.max(np.abs(e[ok]))) if ok.any() else float("nan"),
                radial_cover=float(ok.mean()), area_err_pct=float(100*(area_e - area_t)/area_t), centre_err_mm=float(1e3*np.linalg.norm(obj.detach().numpy()[:2] - O_TRUE[:2])),
                rho_est=rho_e.tolist(), obj=obj.detach().numpy().tolist(), psi_absmax_cm=w_absmax_cm())
def summ(th, be):
    return dict(wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(),
                beta_err=np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])).tolist())
def est_room():
    beta_w = np.array([complex(*bb) for bb in betas.detach().numpy()])
    def beta_imp(pts):
        pts = np.atleast_2d(pts); dw = wall_dist(pts); out = beta_w[np.argmin(dw, 1)].copy(); out[np.abs(obj_sdf_np(pts)) < dw.min(1)] = 0.0; return out
    return dict(name="est_obj", label="推定", bbox=T["bbox"], sdf=lambda: phi.sdf, beta_imp=beta_imp, true_corners=[], src=T["src"])
def recon_nmse(R, ctx, p_o):
    m = Model(R, ctx.cfg, ctx.pin); x, _ = m.solve_loo(mics, p_o); return float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask]))

# ---------------------------------------------------------------- optional FD gradient check (h = 1e-4) at 200 Hz
if args.gradcheck:
    c_s = [cfgs[fidx[200.0]]]; p_s = [p_obs[fidx[200.0]]]; phi.frozen = {}
    if net is not None:
        with torch.no_grad(): net.params[-2].normal_(0, args.gc_pert, generator=torch.Generator().manual_seed(7))
    log(f"gradcheck: max|psi| on the skeleton circle {w_absmax_cm():.1f} cm")
    J0, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling="torch"); h = args.gc_h
    checks = [(0, 0, "theta x0"), (0, 3, "theta y1"), (2, 0, "obj cx"), (2, 1, "obj cy"), (2, 2, "obj r0/hw")] + ([(3, 0, "W0[0,0]"), (4, 3, "b0[3]"), (len(params) - 2, 0, "Wlast[0]"), (len(params) - 2, 7, "Wlast[7]"), (len(params) - 1, 0, "blast")] if K > 0 else [])
    for pi, j, name in checks:
        p = params[pi]; vals = []
        for sgn in (+1, -1):
            with torch.no_grad(): p.view(-1)[j] += sgn*h
            vals.append(lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling="torch")[0])
            with torch.no_grad(): p.view(-1)[j] -= sgn*h
        fd = (vals[0] - vals[1])/(2*h); ag = float(grads[pi].view(-1)[j]); log(f"gradcheck {name:10s} autograd {ag:+.6e} FD {fd:+.6e} ratio {ag/fd if fd != 0 else float('nan'):.4f}")
    log("GRADCHECK DONE"); sys.exit(0)

# ---------------------------------------------------------------- staged optimisation
hist, stage_out = [], []; t0 = time.time(); used = []
for s, band in enumerate(STAGES):
    used = sorted(set(used) | set(band)); sel = [fidx[f] for f in used]; c_s = [cfgs[i] for i in sel]; p_s = [p_obs[i] for i in sel]
    phi.frozen = {}; opt_w = K > 0 and s >= args.w_from_stage
    groups = [dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b), dict(params=[obj], lr=args.lr_obj)] + ([dict(params=net.params, lr=args.lr_w)] if opt_w else [])
    opt = torch.optim.Adam(groups); sched = torch.optim.lr_scheduler.LambdaLR(opt, warm_step_lambda(args.warmup, args.iters_per//3, 0.3))
    cap = StepCap(net, args.psi_cap) if (opt_w and args.psi_cap > 0) else None
    for it in range(args.iters_per):
        try: J, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling="torch")
        except Exception as e: log(f"stage {s} it {it} FAILED ({e!r})"); break
        if not np.isfinite(float(J)): log(f"stage {s} it {it} FAILED (non-finite objective)"); break
        if args.prior_w > 0 and opt_w:
            pv, pg = prior_value_and_grad(); J += pv
            for i in range(NP): grads[3 + i] = grads[3 + i] + pg[i]
        for i, (p, g) in enumerate(zip(params, grads)): p.grad = g if (i < 3 or opt_w) else None
        if cap is not None: cap.before(U_CAP)
        opt.step(); sched.step()
        if cap is not None: cap.after()
        with torch.no_grad():
            betas[:, 0].clamp_(min=0.0); obj[2:].clamp_(min=0.08)
        th = theta.detach().numpy(); on = obj.detach().numpy()
        hist.append(dict(stage=s, it=it, J=float(J), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), centre_err_mm=float(1e3*np.linalg.norm(on[:2] - O_TRUE[:2])), obj=on.tolist(), w_absmax_cm=w_absmax_cm()))
        if it % 20 == 0 or it == args.iters_per - 1:
            log(f"stage {s} {used} it {it:3d} obj {J:10.2f} | walls err mm {np.round(1e3*(th - TH_TRUE), 1)} | centre {hist[-1]['centre_err_mm']:4.0f} mm size {np.round(on[2:], 3)} | beta "
                + " ".join(f"{bb[0]:.3f}{bb[1]:+.3f}j" for bb in betas.detach().numpy()) + f" | max|w| {hist[-1]['w_absmax_cm']:.1f} cm ({time.time()-t0:.0f}s)")
    th = theta.detach().numpy(); be = betas.detach().numpy(); sm = shape_metrics(); _, inner = obj_loops()
    stage_out.append(dict(stage=s, freqs=used, obj_fun=hist[-1]["J"], residual_on=opt_w, **summ(th, be), **sm, loops=[np.asarray(L).tolist() for L in inner], n_capped=(cap.n_capped if cap else 0)))
    log(f"stage {s} END: wall rms {stage_out[-1]['wall_rms_mm']:.1f} mm, |beta err| {np.round(stage_out[-1]['beta_err'], 3)}, centre {sm['centre_err_mm']:.0f} mm, "
        f"radial rms {sm['radial_rms_mm']:.1f} / max {sm['radial_max_mm']:.1f} mm (cover {sm['radial_cover']:.2f}), area {sm['area_err_pct']:+.1f} %" + (f", step cap hit {cap.n_capped}/{cap.n}" if cap else ""))

# ---------------------------------------------------------------- closed loop: reconstruction at unobserved points
th = theta.detach().numpy(); be = betas.detach().numpy(); sm = shape_metrics(); outer, inner = obj_loops()
R_est = est_room(); R_true = T; R_noobj = make_rect(seed=args.seed, objs=False)      # same wobble + beta, object removed
R_start = _make("start", "", *_wobbled_polygon([[th0[0], th0[1]], [th0[2], th0[1]], [th0[2], th0[3]], [th0[0], th0[3]]], np.random.default_rng(0), 0.0), [complex(*bb) for bb in b0],
                [["disc", [float(c0[0]), float(c0[1]), args.r_start]]], tuple(src[0]), "", "")
rec = {name: [recon_nmse(R, ctx, p_obs[i]) for ctx, i in zip(ctxs, ev)] for name, R in (("est", R_est), ("start", R_start), ("noobj", R_noobj), ("true", R_true))}
run = dict(args=vars(args), K=K, nn=(dict(pe=args.pe, width=args.width, depth=args.depth, s_out=args.s_out, n_params=K) if net is not None else None), net_params=([p.detach().numpy().tolist() for p in net.params] if net is not None else None), seed=args.seed, theta0=th0.tolist(), theta=th.tolist(), beta_true=B_TRUE.tolist(), obj_true=O_TRUE.tolist(), obj0=np.r_[c0, args.r_start].tolist(),
           **summ(th, be), **sm, stages=stage_out, hist=hist, recon_dB=rec, eval_freqs=EVAL, mics=mics.tolist(), alpha=ALPHA.tolist(), rho_true=RHO_TRUE.tolist(),
           outline_est=np.asarray(outer).tolist(), obj_loops_est=[np.asarray(L).tolist() for L in inner], t_s=time.time() - t0)
JF.write_text(json.dumps(run, indent=1) + "\n")
log(f"DONE: wall err mm {np.round(run['wall_err_mm'], 1)} (start {np.round(1e3*(th0 - TH_TRUE), 0)}), |beta err| {np.round(run['beta_err'], 3)}, centre {sm['centre_err_mm']:.0f} mm, radial rms {sm['radial_rms_mm']:.1f} mm; "
    f"recon dB per f: est {np.round(rec['est'], 1)} noobj {np.round(rec['noobj'], 1)} start {np.round(rec['start'], 1)} true {np.round(rec['true'], 1)}")
log("IDENT OBJ NN DONE")

# 5-4 case (a): identify a WALL BUMP of unknown shape with the residual SDF  phi = phi_rect(theta) + g(x) psi(x; w),
#   psi = sum_k w_k exp(-|x - c_k|^2 / 2 sigma^2)  (Gaussian centres along all four walls, moving with theta),
#   g   = smootherstep(dist to skeleton corners / r0)  (corner gate, 12/02 rule),
# together with the four walls theta and the per-wall complex admittances beta, from M mics (SNR 30 dB) with the low-f
# marginal likelihood (lib/likelihood.py) + coarse-to-fine frequency staging, gradients from the analytic sampler
# (likelihood_torch.value_and_grad(sampling="torch")), per-loop autodelta discretisation.
# Truth: realroom/rooms_bump.make_rect_bump(a) = realistic rectangle (+-1 cm wobble, per-wall beta) + bump a on the bottom wall.
# --model rect : same run with the residual frozen at zero (the cost of ignoring the bump).
# Run: python experiments/06_identification/5-4a_wall_bump/run_ident_bump.py --a 0.10 --tag _a10
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, box_sdf_t
import likelihood_torch as lt
from fem_cache import get_fem_room
from scene import scene_cfgs
from evalgeo import Context
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET, _wobbled_polygon, _make
from rooms_bump import make_rect_bump, bump_true, RECT
from tol_model import Model
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--a", type=float, default=0.10); ap.add_argument("--W", type=float, default=0.5); ap.add_argument("--x0", type=float, default=2.6)
ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stages", default="100,200;300,500;700,1000"); ap.add_argument("--iters_per", type=int, default=100)
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_w", type=float, default=0.003)
ap.add_argument("--spacing", type=float, default=0.15, help="Gaussian centre spacing along the walls (m)"); ap.add_argument("--sig", type=float, default=0.15)
ap.add_argument("--r0", type=float, default=0.30, help="corner gate radius"); ap.add_argument("--prior_w", type=float, default=0.10, help="Gaussian prior std of w (m); 0 = none")
ap.add_argument("--w_from_stage", type=int, default=1, help="first stage in which the residual is optimised (walls + beta only before)")
ap.add_argument("--init", default="start", choices=["start", "oracle"], help="oracle: start at the true walls/beta and the least-squares projection of the true bump onto the basis (diagnostic: is the truth a minimum?)\n");
ap.add_argument("--model", default="res", choices=["res", "rect"]); ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--tag", default="")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"ident_bump{args.tag}.json"
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]
EVAL = [100.0, 200.0, 300.0, 500.0, 700.0, 1000.0]
FREQS = sorted({f for s in STAGES for f in s} | set(EVAL)); fidx = {f: i for i, f in enumerate(FREQS)}
T = make_rect_bump(args.a, args.W, args.x0, seed=args.seed); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in FREQS]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ev = [fidx[f] for f in EVAL]; ctxs = [Context(sdf_t, geo_t, cfgs[i], fems[i]) for i in ev]
log(f"truth {T['name']} a {args.a} W {args.W}, model {args.model}, stages {STAGES}, M {args.M}, FEM ready")

# ---------------------------------------------------------------- data
rng = np.random.default_rng(1000*args.seed + args.M)
mics = geo_t.sample_interior(args.M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
p_obs = [None]*len(FREQS)
for f in EVAL + [f for f in FREQS if f not in EVAL]:
    i = fidx[f]; cfg, fem = cfgs[i], fems[i]
    p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-args.snr/20)
    p_obs[i] = p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M))
th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 4)*rng.uniform(0.5, 1.0, 4); b0 = np.tile([0.03, 0.0], (4, 1))

# ---------------------------------------------------------------- model: rectangle skeleton + gated Gaussian residual along the walls
if args.init == "oracle": th0 = TH_TRUE.copy(); b0 = B_TRUE.copy()
theta = torch.tensor(th0); betas = torch.tensor(b0)
nb = int(round((5.0 - 2*args.r0)/args.spacing)) + 1; nr = int(round((4.0 - 2*args.r0)/args.spacing)) + 1
TB = torch.linspace(0, 1, nb); TR = torch.linspace(0, 1, nr); K = 2*nb + 2*nr
w = torch.zeros(K); WALL_OF_K = np.concatenate([np.zeros(nb), np.full(nr, 1), np.full(nb, 2), np.full(nr, 3)]).astype(int)
def centres():
    x0, y0, x1, y1 = theta[0], theta[1], theta[2], theta[3]; r0 = args.r0
    xb = x0 + r0 + (x1 - x0 - 2*r0)*TB; yr = y0 + r0 + (y1 - y0 - 2*r0)*TR
    bottom = torch.stack([xb, y0.expand(nb)], 1); right = torch.stack([x1.expand(nr), yr], 1)
    top = torch.stack([xb, y1.expand(nb)], 1); left = torch.stack([x0.expand(nr), yr], 1)
    return torch.cat([bottom, right, top, left], 0)
def gate(p):   # explicit distances, not torch.cdist: its backward is NaN at distance 0 (snapped corner vertex at an exact corner)
    cn = torch.stack([torch.stack([theta[i], theta[j]]) for i, j in ((0, 1), (2, 1), (2, 3), (0, 3))])
    d = torch.sqrt(((p[:, None, :] - cn[None])**2).sum(-1) + 1e-14).min(dim=-1).values/args.r0; t = torch.clamp(d, 0.0, 1.0); return t*t*t*(t*(6.0*t - 15.0) + 10.0)
def psi(p): return torch.exp(-((p[:, None, :] - centres()[None])**2).sum(-1)/(2*args.sig**2)) @ w
def phi_fn(p):
    room = box_sdf_t(p, theta[0], theta[1], theta[2], theta[3])
    return room if args.model == "rect" else room + gate(p)*psi(p)
def beta_fn(col_np):
    x0, y0, x1, y1 = theta.detach().numpy(); col = np.atleast_2d(col_np)
    d = np.stack([np.abs(col[:, 1] - y0), np.abs(col[:, 0] - x1), np.abs(col[:, 1] - y1), np.abs(col[:, 0] - x0)], 1)
    wid = torch.as_tensor(np.argmin(d, axis=1)); return torch.complex(betas[wid, 0], betas[wid, 1])
if args.init == "oracle" and args.model == "res":
    with torch.no_grad():
        C = centres()[:nb].numpy(); Gm = np.exp(-((C[:, None, 0] - C[None, :, 0])**2)/(2*args.sig**2)); d = bump_true(C[:, 0], args.a, args.W, args.x0)
        w[:nb] = torch.as_tensor(np.linalg.lstsq(Gm, d, rcond=None)[0])
    log(f"oracle init: max|w| {100*float(w.abs().max()):.1f} cm, basis fit of the bump at the centres rms {1e3*np.sqrt(np.mean((Gm @ w[:nb].numpy() - d)**2)):.2f} mm")
phi = TorchPhi(phi_fn, [theta, betas, w], T["bbox"]); phi.wedges = False; phi.z_split = False; phi.corner_min_turn = 45.0; phi.autodelta = True
log(f"residual: {K} coefficients ({nb} per long wall, {nr} per short wall), spacing {args.spacing} m, sigma {args.sig} m, gate r0 {args.r0} m, prior std {args.prior_w} m")

# ---------------------------------------------------------------- evaluation helpers
def est_outline():
    geo = SDFGeometryProj(phi.sdf, T["bbox"], grad_fn=phi.grad, corner_min_turn_deg=45.0); loops = geo.oriented_loops(0.0)
    return max(loops, key=len)
def est_room(outline):
    x0, y0, x1, y1 = theta.detach().numpy(); o = np.asarray(outline)
    d = np.stack([np.abs(o[:, 1] - y0), np.abs(o[:, 0] - x1), np.abs(o[:, 1] - y1), np.abs(o[:, 0] - x0)], 1); wid = np.argmin(d, axis=1)
    return _make("est_bump", "推定", o, wid, [complex(*bb) for bb in betas.detach().numpy()], [], tuple(src[0]), "", "")
def recon_nmse(R, ctx, p_o):
    m = Model(R, ctx.cfg, ctx.pin); x, _ = m.solve_loo(mics, p_o); return float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask]))
XS = np.arange(0.4, 4.6001, 0.01); BUMP = np.abs(XS - args.x0) <= args.W + 0.15
TRUE_BOTTOM = T["outline"][T["bottom_mask"]]; Y_TRUE = np.interp(XS, TRUE_BOTTOM[:, 0], TRUE_BOTTOM[:, 1])
def profile_metrics(outline):
    o = np.asarray(outline); sel = o[:, 1] < 1.0; ob = o[sel]; order = np.argsort(ob[:, 0]); ob = ob[order]
    y_est = np.interp(XS, ob[:, 0], ob[:, 1]); base = np.median(y_est[~BUMP]); e = y_est - Y_TRUE
    return dict(profile_rms_mm=float(1e3*np.sqrt(np.mean(e**2))), bump_rms_mm=float(1e3*np.sqrt(np.mean(e[BUMP]**2))), flat_rms_mm=float(1e3*np.sqrt(np.mean(e[~BUMP]**2))),
                height_est_cm=float(100*(y_est[BUMP].max() - base)), height_true_cm=float(100*args.a), y_est=y_est.tolist())
def summ(th, be):
    return dict(wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(),
                beta_err=np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])).tolist())

# ---------------------------------------------------------------- staged optimisation
hist, stage_out = [], []; t0 = time.time(); used = []
for s, band in enumerate(STAGES):
    used = sorted(set(used) | set(band)); sel = [fidx[f] for f in used]; c_s = [cfgs[i] for i in sel]; p_s = [p_obs[i] for i in sel]
    phi.frozen = {}; opt_w = args.model == "res" and s >= args.w_from_stage
    groups = [dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b)] + ([dict(params=[w], lr=args.lr_w)] if opt_w else [])
    opt = torch.optim.Adam(groups); sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.iters_per//3), gamma=0.3)
    for it in range(args.iters_per):
        try: J, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling="torch")
        except Exception as e: log(f"stage {s} it {it} FAILED ({e!r})"); break
        if args.prior_w > 0 and opt_w:
            J += float((w.detach()**2).sum()/(2*args.prior_w**2)); grads[2] = grads[2] + w.detach()/args.prior_w**2
        for p, g in zip([theta, betas, w], grads): p.grad = g if (p is not w or opt_w) else None
        opt.step(); sched.step()
        with torch.no_grad(): betas[:, 0].clamp_(min=0.0)
        th = theta.detach().numpy(); hist.append(dict(stage=s, it=it, J=float(J), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), w_absmax_cm=float(100*w.detach().abs().max())))
        if it % 20 == 0 or it == args.iters_per - 1:
            log(f"stage {s} {used} it {it:3d} obj {J:10.2f} | walls err mm {np.round(1e3*(th - TH_TRUE), 1)} | beta " + " ".join(f"{bb[0]:.3f}{bb[1]:+.3f}j" for bb in betas.detach().numpy())
                + f" | max|w| {100*float(w.detach().abs().max()):.1f} cm ({time.time()-t0:.0f}s)")
    th = theta.detach().numpy(); be = betas.detach().numpy(); outline = est_outline(); pm = profile_metrics(outline)
    stage_out.append(dict(stage=s, freqs=used, obj=hist[-1]["J"], residual_on=opt_w, **summ(th, be), **pm, w=w.detach().numpy().tolist()))
    log(f"stage {s} END: wall rms {stage_out[-1]['wall_rms_mm']:.1f} mm, |beta err| {np.round(stage_out[-1]['beta_err'], 3)}, bump height est {pm['height_est_cm']:.1f} / true {pm['height_true_cm']:.1f} cm, "
        f"profile rms bump {pm['bump_rms_mm']:.1f} / flat {pm['flat_rms_mm']:.1f} mm")

# ---------------------------------------------------------------- closed loop: reconstruction at unobserved points
th = theta.detach().numpy(); be = betas.detach().numpy(); outline = est_outline()
R_est = est_room(outline); R_true = T; R_nobump = make_rect(seed=args.seed, objs=False)      # same wobble + beta, bump removed
R_start = _make("start", "", *_wobbled_polygon([[th0[0], th0[1]], [th0[2], th0[1]], [th0[2], th0[3]], [th0[0], th0[3]]], np.random.default_rng(0), 0.0), [complex(*bb) for bb in b0], [], tuple(src[0]), "", "")
rec = {name: [recon_nmse(R, ctx, p_obs[i]) for ctx, i in zip(ctxs, ev)] for name, R in (("est", R_est), ("start", R_start), ("nobump", R_nobump), ("true", R_true))}
run = dict(args=vars(args), K=K, seed=args.seed, theta0=th0.tolist(), theta=th.tolist(), beta_true=B_TRUE.tolist(), **summ(th, be), stages=stage_out, hist=hist,
           recon_dB=rec, eval_freqs=EVAL, mics=mics.tolist(), xs=XS.tolist(), y_true=Y_TRUE.tolist(), outline_est=np.asarray(outline).tolist(), t_s=time.time() - t0)
JF.write_text(json.dumps(run, indent=1) + "\n")
log(f"DONE: wall err mm {np.round(run['wall_err_mm'], 1)} (start {np.round(1e3*(th0 - TH_TRUE), 0)}), |beta err| {np.round(run['beta_err'], 3)}; "
    f"recon dB per f: est {np.round(rec['est'], 1)} nobump {np.round(rec['nobump'], 1)} start {np.round(rec['start'], 1)} true {np.round(rec['true'], 1)}")
log("IDENT BUMP DONE")

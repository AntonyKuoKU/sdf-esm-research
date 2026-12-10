# 5-4 (d): the NEURAL version of 5-4 (a) - identify a wall bump of unknown shape with  phi = phi_rect(theta) + g(x) psi(u(x; theta); w),
#   psi = ResidualMLP (lib/nnres.py): tanh MLP with positional encoding on the coordinates u in [-1,1]^2 of the CURRENT rectangle
#         (the residual moves with the walls), last layer initialised to zero, output scale s_out;  g = corner gate (12/02 rule).
#   Same truth, objective, sampler, staging and evaluation as 5-4 (a) (run_ident_bump.py); only the residual representation differs.
#   --pe sets the finest wavelength of the encoding = (room side)/2^(pe-1): the neural analogue of the Gaussian spacing.
# together with the four walls theta and the per-wall complex admittances beta, from M mics (SNR 30 dB) with the low-f
# marginal likelihood (lib/likelihood.py) + coarse-to-fine frequency staging, gradients from the analytic sampler
# (likelihood_torch.value_and_grad(sampling="torch")), per-loop autodelta discretisation.
# Truth: realroom/rooms_bump.make_rect_bump(a) = realistic rectangle (+-1 cm wobble, per-wall beta) + bump a on the bottom wall.
# --model rect : same run with the residual frozen at zero (the cost of ignoring the bump).
# Run: python experiments/06_identification/5-4d_neural_residual/run_ident_bump_nn.py --a 0.10 --tag _nn_a10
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
from nnres import StepCap, warm_step_lambda, ResidualMLP, corner_gate
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--a", type=float, default=0.10); ap.add_argument("--W", type=float, default=0.5); ap.add_argument("--x0", type=float, default=2.6)
ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stages", default="100,200;300,500;700,1000"); ap.add_argument("--iters_per", type=int, default=100)
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_w", type=float, default=0.02)
ap.add_argument("--pe", type=int, default=6, help="positional-encoding octaves (finest wavelength = side/2^(pe-1): 6 -> 0.16 m on the 5 m wall)")
ap.add_argument("--width", type=int, default=64); ap.add_argument("--depth", type=int, default=3); ap.add_argument("--s_out", type=float, default=0.10, help="output scale of the residual (m)")
ap.add_argument("--spacing", type=float, default=0.15, help="spacing of the skeleton points on which the output prior is evaluated (m)")
ap.add_argument("--frame", default="room", choices=["room", "world"], help="room: residual coordinates follow the current rectangle (moves with theta); world: fixed frame of the true rectangle (diagnostic)")
ap.add_argument("--gradcheck", type=int, default=0, help="1: FD check of the gradient at 200 Hz and exit"); ap.add_argument("--gc_h", type=float, default=1e-4); ap.add_argument("--gc_j", type=int, default=2, help="theta component for gradcheck 3"); ap.add_argument("--gc_pert", type=float, default=0.02, help="std of the last-layer weights in the check (0 = residual exactly zero)")
ap.add_argument("--r0", type=float, default=0.30, help="corner gate radius"); ap.add_argument("--r_in", type=float, default=0.10, help="dead zone of the gate: residual exactly 0 within r_in of the corners (keeps the corner snap exact)"); ap.add_argument("--prior_w", type=float, default=0.10, help="pointwise Gaussian prior std of psi at the skeleton points (m); 0 = none")
ap.add_argument("--w_from_stage", type=int, default=1, help="first stage in which the residual is optimised (walls + beta only before)")
ap.add_argument("--prior_on", default="boundary", choices=["skeleton", "boundary"], help="where the pointwise prior on psi is evaluated: fixed skeleton points (12/10 runs: forces phi = 0 on the skeleton line under a bump -> sealed cavity / detached bump at a = 30 cm) or the current zero level set (= prior on the normal displacement, the analogue of the Gaussian-coefficient prior of 5-4 (a))")
ap.add_argument("--psi_cap", type=float, default=0.005, help="trust region: max |delta psi| per optimiser step on the skeleton (m); 0 = off")
ap.add_argument("--warmup", type=int, default=10, help="linear lr warm-up iterations at the start of every stage (Adam is re-created per stage)")
ap.add_argument("--model", default="res", choices=["res", "rect"]); ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--tag", default="")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"ident_bump{args.tag}.json"; args.init = "start"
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

# ---------------------------------------------------------------- model: rectangle skeleton + gated NEURAL residual in the room frame
theta = torch.tensor(th0); betas = torch.tensor(b0)
net = ResidualMLP(pe=args.pe, width=args.width, depth=args.depth, s_out=args.s_out, seed=args.seed); K = net.n_params()
nb = int(round((5.0 - 2*args.r0)/args.spacing)) + 1; nr = int(round((4.0 - 2*args.r0)/args.spacing)) + 1
TB = torch.linspace(0, 1, nb); TR = torch.linspace(0, 1, nr)
TBd = torch.linspace(0, 1, 4*nb); TRd = torch.linspace(0, 1, 4*nr)      # 4x denser skeleton samples for the step cap
def frame(p):   # metres -> [-1, 1]^2 of the current rectangle (or of the true one, --frame world)
    if args.frame == "world": return (p - torch.tensor([2.5, 2.0]))/torch.tensor([2.5, 2.0])
    c = torch.stack([(theta[0] + theta[2])/2, (theta[1] + theta[3])/2]); h = torch.stack([(theta[2] - theta[0])/2, (theta[3] - theta[1])/2])
    return (p - c)/h
def corners(): return torch.stack([torch.stack([theta[i], theta[j]]) for i, j in ((0, 1), (2, 1), (2, 3), (0, 3))])
def centres(dense=False):  # skeleton points for the output prior (where the Gaussian centres of 5-4 (a) were), moving with theta
    x0, y0, x1, y1 = theta[0], theta[1], theta[2], theta[3]; r0 = args.r0
    tb, tr = (TBd, TRd) if dense else (TB, TR); mb, mr = len(tb), len(tr)
    xb = x0 + r0 + (x1 - x0 - 2*r0)*tb; yr = y0 + r0 + (y1 - y0 - 2*r0)*tr
    bottom = torch.stack([xb, y0.expand(mb)], 1); right = torch.stack([x1.expand(mr), yr], 1)
    top = torch.stack([xb, y1.expand(mb)], 1); left = torch.stack([x0.expand(mr), yr], 1)
    return torch.cat([bottom, right, top, left], 0)
def gate(p): return corner_gate(p, corners(), args.r0, args.r_in)
def psi(p): return net(frame(p))
def phi_fn(p):
    room = box_sdf_t(p, theta[0], theta[1], theta[2], theta[3])
    return room if args.model == "rect" else room + gate(p)*psi(p)
def prior_points():
    """skeleton: the 108 fixed wall points; boundary: the CURRENT zero level set (all loops, ~108 points), where psi = -phi_skel = normal displacement"""
    if args.prior_on == "skeleton": return centres()
    geo = SDFGeometryProj(phi.sdf, T["bbox"], grad_fn=phi.grad, corner_min_turn_deg=45.0); Z = np.concatenate([np.asarray(L) for L in geo.oriented_loops(0.0)], 0)
    return torch.tensor(Z[::max(1, len(Z)//108)])
def prior_value_and_grad():
    """pointwise prior (108/N) sum_j psi(z_j)^2 / (2 prior_w^2) on the prior points; returns (value, grads like net.params)"""
    for p in net.params: p.grad = None
    C = prior_points().detach()                      # (no torch.no_grad here: phi.grad inside oriented_loops needs autograd)
    v = (108.0/len(C))*net.prior(frame(C).detach(), args.prior_w); v.backward()
    return float(v.detach()), [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for p in net.params]
def w_absmax_cm():
    with torch.no_grad(): return float(100*psi(centres()).abs().max())
def beta_fn(col_np):
    x0, y0, x1, y1 = theta.detach().numpy(); col = np.atleast_2d(col_np)
    d = np.stack([np.abs(col[:, 1] - y0), np.abs(col[:, 0] - x1), np.abs(col[:, 1] - y1), np.abs(col[:, 0] - x0)], 1)
    wid = torch.as_tensor(np.argmin(d, axis=1)); return torch.complex(betas[wid, 0], betas[wid, 1])
params = [theta, betas] + net.params; NP = len(net.params)
phi = TorchPhi(phi_fn, params, T["bbox"]); phi.wedges = False; phi.z_split = False; phi.corner_min_turn = 45.0; phi.autodelta = True
log(f"neural residual: {K} weights (pe {args.pe} octaves -> finest wavelength {5.0/2**(args.pe-1):.3f} m on the long wall, width {args.width}, depth {args.depth}, s_out {args.s_out} m), "
    f"gate r0 {args.r0} m (dead zone {args.r_in} m), output prior std {args.prior_w} m on {2*nb + 2*nr} skeleton points")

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

# ---------------------------------------------------------------- optional FD gradient check (h = 1e-4) at 200 Hz, network perturbed off zero
if args.gradcheck:
    c_s = [cfgs[fidx[200.0]]]; p_s = [p_obs[fidx[200.0]]]; phi.frozen = {}
    with torch.no_grad(): net.params[-2].normal_(0, args.gc_pert, generator=torch.Generator().manual_seed(7))   # last-layer weights off zero (0.02 -> psi ~ 1 cm; else the hidden-layer gradients vanish identically) (else the hidden-layer gradients vanish identically)
    log(f"gradcheck: max|psi| on the skeleton {w_absmax_cm():.1f} cm")
    J0, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling="torch"); h = args.gc_h
    if args.gradcheck == 3:   # displacement field of the collocation points for theta[2] + h: torch map (autograd) vs numpy re-extraction
        cfg = c_s[0]; phi.frozen = {}; g = phi.geometry_t(cfg); j = args.gc_j
        with torch.no_grad(): theta[j] += h
        g1 = phi.geometry(cfg)
        with torch.no_grad(): theta[j] -= h
        for key in ("Zt", "colt", "nt"):
            Pt = g[key]; P0 = Pt.detach().numpy(); N = len(P0); P1 = g1[key[:-1]]
            if len(P1) != N: log(f"gradcheck 3 {key}: point count changed {N} -> {len(P1)}"); continue
            D = np.zeros((N, 2))
            for i in range(N):
                for d in range(2):
                    e = torch.zeros_like(Pt); e[i, d] = 1.0
                    gr, = torch.autograd.grad(Pt, theta, grad_outputs=e, retain_graph=True); D[i, d] = float(gr[j])
            Dn = (P1 - P0)/h; dif = np.linalg.norm(D - Dn, axis=1)
            log(f"gradcheck 3 {key} theta[{j}]: {N} pts, max |torch - numpy| {dif.max():.4f}, mean {dif.mean():.4f}; worst at {P0[np.argmax(dif)].round(3)} torch {D[np.argmax(dif)].round(3)} numpy {Dn[np.argmax(dif)].round(3)}")
        colt = g["colt"]; col0 = g["col"]; Nc = len(col0); col1 = g1["col"]
        if len(col1) != Nc: log("GRADCHECK DONE"); sys.exit(0)
        Dn = (col1 - col0)/h; nrm = g["n"]; tng = np.stack([-nrm[:, 1], nrm[:, 0]], 1)
        dn_t = (D*nrm).sum(1); dn_n = (Dn*nrm).sum(1); dt_t = (D*tng).sum(1); dt_n = (Dn*tng).sum(1)
        wid = np.argmin(np.stack([np.abs(col0[:, 1] - th0[1]), np.abs(col0[:, 0] - th0[2]), np.abs(col0[:, 1] - th0[3]), np.abs(col0[:, 0] - th0[0])], 1), 1)
        for wname, wi in (("bottom", 0), ("right", 1), ("top", 2), ("left", 3)):
            m = wid == wi
            log(f"gradcheck 3 wall {wname:6s} ({m.sum():3d} pts): normal  torch {dn_t[m].mean():+.4f} numpy {dn_n[m].mean():+.4f} | tangential |torch| max {np.abs(dt_t[m]).max():.4f} |numpy| max {np.abs(dt_n[m]).max():.4f} | max|torch-numpy| {np.abs(D[m] - Dn[m]).max():.4f}")
        worst = np.argsort(np.linalg.norm(D - Dn, axis=1))[-8:]
        for i in worst: log(f"   worst pt {col0[i].round(3)} wall {wid[i]} torch {D[i].round(4)} numpy {Dn[i].round(4)}")
        log("GRADCHECK DONE"); sys.exit(0)
    if args.gradcheck == 2:   # three-way: torch sampling map vs finite differences of the SAMPLES (frozen counts, theta only) vs FD of J
        phi.geom_params = [0]; J0f, gf = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling="fd", fd_h=h); phi.geom_params = None
        for j in range(4): log(f"gradcheck theta[{j}]: torch {float(grads[0][j]):+.6e}  fd-samples {float(gf[0][j]):+.6e}  ratio {float(grads[0][j])/float(gf[0][j]):.4f}")
    checks = [(0, 0, "theta x0"), (0, 3, "theta y1"), (1, 0, "beta0 re"), (2, 0, "W0[0,0]"), (2, 5, "W0[0,5]"), (3, 3, "b0[3]"), (len(params) - 2, 0, "Wlast[0]"), (len(params) - 2, 7, "Wlast[7]"), (len(params) - 1, 0, "blast")]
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
    phi.frozen = {}; opt_w = args.model == "res" and s >= args.w_from_stage
    groups = [dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b)] + ([dict(params=net.params, lr=args.lr_w)] if opt_w else [])
    opt = torch.optim.Adam(groups); sched = torch.optim.lr_scheduler.LambdaLR(opt, warm_step_lambda(args.warmup, args.iters_per//3, 0.3))
    cap = StepCap(net, args.psi_cap) if (opt_w and args.psi_cap > 0) else None
    for it in range(args.iters_per):
        try: J, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling="torch")
        except Exception as e: log(f"stage {s} it {it} FAILED ({e!r})"); break
        if not np.isfinite(float(J)): log(f"stage {s} it {it} FAILED (non-finite objective)"); break
        if args.prior_w > 0 and opt_w:
            pv, pg = prior_value_and_grad(); J += pv
            for i in range(NP): grads[2 + i] = grads[2 + i] + pg[i]
        for i, (p, g) in enumerate(zip(params, grads)): p.grad = g if (i < 2 or opt_w) else None
        if cap is not None:
            with torch.no_grad(): cap.before(frame(centres(dense=True)))
        opt.step(); sched.step()
        if cap is not None: cap.after()
        with torch.no_grad(): betas[:, 0].clamp_(min=0.0)
        th = theta.detach().numpy(); hist.append(dict(stage=s, it=it, J=float(J), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), w_absmax_cm=w_absmax_cm()))
        if it % 20 == 0 or it == args.iters_per - 1:
            log(f"stage {s} {used} it {it:3d} obj {J:10.2f} | walls err mm {np.round(1e3*(th - TH_TRUE), 1)} | beta " + " ".join(f"{bb[0]:.3f}{bb[1]:+.3f}j" for bb in betas.detach().numpy())
                + f" | max|psi| {hist[-1]['w_absmax_cm']:.1f} cm ({time.time()-t0:.0f}s)")
    th = theta.detach().numpy(); be = betas.detach().numpy(); outline = est_outline(); pm = profile_metrics(outline)
    stage_out.append(dict(stage=s, freqs=used, obj=hist[-1]["J"], residual_on=opt_w, **summ(th, be), **pm, psi_absmax_cm=w_absmax_cm(), n_capped=(cap.n_capped if cap else 0)))
    log(f"stage {s} END: wall rms {stage_out[-1]['wall_rms_mm']:.1f} mm, |beta err| {np.round(stage_out[-1]['beta_err'], 3)}, bump height est {pm['height_est_cm']:.1f} / true {pm['height_true_cm']:.1f} cm, "
        f"profile rms bump {pm['bump_rms_mm']:.1f} / flat {pm['flat_rms_mm']:.1f} mm" + (f", step cap hit {cap.n_capped}/{cap.n}" if cap else ""))

# ---------------------------------------------------------------- closed loop: reconstruction at unobserved points
th = theta.detach().numpy(); be = betas.detach().numpy(); outline = est_outline()
R_est = est_room(outline); R_true = T; R_nobump = make_rect(seed=args.seed, objs=False)      # same wobble + beta, bump removed
R_start = _make("start", "", *_wobbled_polygon([[th0[0], th0[1]], [th0[2], th0[1]], [th0[2], th0[3]], [th0[0], th0[3]]], np.random.default_rng(0), 0.0), [complex(*bb) for bb in b0], [], tuple(src[0]), "", "")
rec = {name: [recon_nmse(R, ctx, p_obs[i]) for ctx, i in zip(ctxs, ev)] for name, R in (("est", R_est), ("start", R_start), ("nobump", R_nobump), ("true", R_true))}
run = dict(args=vars(args), K=K, nn=dict(pe=args.pe, width=args.width, depth=args.depth, s_out=args.s_out, n_params=K, finest_wavelength_m=5.0/2**(args.pe - 1)), net_params=[p.detach().numpy().tolist() for p in net.params], seed=args.seed, theta0=th0.tolist(), theta=th.tolist(), beta_true=B_TRUE.tolist(), **summ(th, be), stages=stage_out, hist=hist,
           recon_dB=rec, eval_freqs=EVAL, mics=mics.tolist(), xs=XS.tolist(), y_true=Y_TRUE.tolist(), outline_est=np.asarray(outline).tolist(), t_s=time.time() - t0)
JF.write_text(json.dumps(run, indent=1) + "\n")
log(f"DONE: wall err mm {np.round(run['wall_err_mm'], 1)} (start {np.round(1e3*(th0 - TH_TRUE), 0)}), |beta err| {np.round(run['beta_err'], 3)}; "
    f"recon dB per f: est {np.round(rec['est'], 1)} nobump {np.round(rec['nobump'], 1)} start {np.round(rec['start'], 1)} true {np.round(rec['true'], 1)}")
log("IDENT BUMP NN DONE")

# 5-4 (e): DENTS and features on SEVERAL walls, same neural residual model as 5-4 (d) (run_ident_bump_nn.py), which only had one
# inward bump on the bottom wall.  Truth: lib/rooms_feat.make_rect_feat(feats) = realistic rectangle (+-1 cm wobble, per-wall beta)
# with smooth features (wall, s0, W, a); a > 0 = bump into the room, a < 0 = dent out of the room.
# Model, objective, sampler, staging, trust region and prior are unchanged:  phi = phi_rect(theta) + g(x) psi(u(x; theta); w),
# the residual acts on the full length of all four walls; nothing about the features (existence, wall, position, sign) is told.
# Metrics: inward-displacement profile of every wall relative to the nominal wall line, estimated vs true (rms on features / flat
# parts / whole outline, signed peak per feature), closed loop at unobserved points.
# Run: python experiments/06_identification/5-4e_dent_multiwall/run_ident_feat_nn.py --feats "0:2.6:0.5:-0.10" --tag _dent10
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
from rooms_feat import make_rect_feat, parse_feats, wall_frame
from tol_model import Model
from nnres import StepCap, warm_step_lambda, ResidualMLP, corner_gate
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--feats", default="0:2.6:0.5:-0.10", help="wall:s0:W:a;...  wall 0 bottom / 1 right / 2 top / 3 left, s0 along the wall from its first vertex (CCW), a > 0 bump into the room, a < 0 dent")
ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stages", default="100,200;100,200;300;500;700,1000"); ap.add_argument("--iters_per", type=int, default=100)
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
ap.add_argument("--out", default="linear", choices=["linear", "tanh", "sigmoid", "sigmoid2", "dsig"], help="output map of the residual (lib/nnres.ResidualMLP): linear = unbounded (5-4 (d)), tanh = bounded |psi| < a_max, sigmoid = one-sided 0 < psi < a_max, sigmoid2 / dsig = two-sided -a_min < psi < a_max (one shifted sigmoid / bump channel minus dent channel, 5-4 (h))")
ap.add_argument("--a_min", type=float, default=0.20, help="lower bound (dent depth) of the residual for --out sigmoid2 / dsig (m)")
ap.add_argument("--marg", type=float, default=0.4, help="wall profiles are evaluated on s in [marg, L - marg] (0.4 = clear of the corner gate; 0.05 for features near a corner, 5-4 (g))")
ap.add_argument("--a_max", type=float, default=0.40, help="bound of the residual for --out tanh / sigmoid (m)"); ap.add_argument("--b0", type=float, default=-4.0, help="sigmoid offset: psi = a_max sigmoid(b0) at initialisation")
ap.add_argument("--outdir", default="", help="directory for the result JSON (default: this folder)")
ap.add_argument("--model", default="res", choices=["res", "rect"]); ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--tag", default="")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = (Path(args.outdir).resolve() if args.outdir else HERE)/f"ident_feat{args.tag}.json"; FEATS = parse_feats(args.feats); args.init = "start"
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]
EVAL = [100.0, 200.0, 300.0, 500.0, 700.0, 1000.0]
FREQS = sorted({f for s in STAGES for f in s} | set(EVAL)); fidx = {f: i for i, f in enumerate(FREQS)}
T = make_rect_feat(FEATS, seed=args.seed); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in FREQS]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ev = [fidx[f] for f in EVAL]; ctxs = [Context(sdf_t, geo_t, cfgs[i], fems[i]) for i in ev]
log(f"truth {T['name']} feats {FEATS}, model {args.model}, stages {STAGES}, M {args.M}, FEM ready")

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
net = ResidualMLP(pe=args.pe, width=args.width, depth=args.depth, s_out=args.s_out, seed=args.seed, out=args.out, a_max=args.a_max, b0=args.b0, a_min=args.a_min); K = net.n_params()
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
    return _make("est_feat", "推定", o, wid, [complex(*bb) for bb in betas.detach().numpy()], [], tuple(src[0]), "", "")
def recon_nmse(R, ctx, p_o):
    m = Model(R, ctx.cfg, ctx.pin); x, _ = m.solve_loo(mics, p_o); return float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask]))
MARG = args.marg
def wall_profiles(outline, wid=None):
    """inward displacement d(s) of every wall relative to the NOMINAL wall line (true rectangle 5 x 4), on s in [MARG, L - MARG] step 1 cm.
    wid: exact wall ids of the outline points (truth); None -> nearest nominal wall (estimate)."""
    o = np.asarray(outline); F = [wall_frame(w) for w in range(4)]; S, D = [], []
    dist = np.stack([np.abs((o - a0) @ nin) for a0, e, nin, L in F], 1); near = np.argmin(dist, 1) if wid is None else np.asarray(wid)
    for w, (a0, e, nin, L) in enumerate(F):
        s = (o - a0) @ e; m = (near == w) & (s > MARG - 0.05) & (s < L - MARG + 0.05); order = np.argsort(s[m])
        grid = np.arange(MARG, L - MARG + 1e-9, 0.01); S.append(grid); D.append(np.interp(grid, s[m][order], ((o[m] - a0) @ nin)[order]))
    return S, D
S_GRID, D_TRUE = wall_profiles(T["outline"], T["wall_id"])
FMASK = [np.zeros(len(s), bool) for s in S_GRID]
for w, s0, W, a in FEATS: FMASK[w] |= np.abs(S_GRID[w] - s0) <= W + 0.15
def profile_metrics(outline, full=False):
    S, D = wall_profiles(outline); E = [d - dt for d, dt in zip(D, D_TRUE)]; feats = []
    for w, s0, W, a in FEATS:
        m = np.abs(S[w] - s0) <= W + 0.15; base = np.median(D[w][~FMASK[w]]); rel = D[w][m] - base
        feats.append(dict(wall=w, s0=s0, W=W, a_true_cm=100*a, peak_est_cm=float(100*(rel.max() if a > 0 else rel.min())), rms_mm=float(1e3*np.sqrt(np.mean(E[w][m]**2)))))
    flat = np.concatenate([e[~m] for e, m in zip(E, FMASK)]); allv = np.concatenate(E)
    out = dict(outline_rms_mm=float(1e3*np.sqrt(np.mean(allv**2))), flat_rms_mm=float(1e3*np.sqrt(np.mean(flat**2))), feats=feats,
               wall_profile_rms_mm=[float(1e3*np.sqrt(np.mean(e**2))) for e in E])
    if full: out["profiles"] = dict(s=[s.tolist() for s in S], d_est=[d.tolist() for d in D], d_true=[d.tolist() for d in D_TRUE])
    return out
def fstr(pm): return "; ".join(f"wall {f['wall']} peak {f['peak_est_cm']:+.1f} / {f['a_true_cm']:+.0f} cm rms {f['rms_mm']:.1f} mm" for f in pm["feats"])
def summ(th, be):
    return dict(wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(),
                beta_err=np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])).tolist())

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
    log(f"stage {s} END: wall rms {stage_out[-1]['wall_rms_mm']:.1f} mm, |beta err| {np.round(stage_out[-1]['beta_err'], 3)}, {fstr(pm)}, "
        f"outline rms {pm['outline_rms_mm']:.1f} / flat {pm['flat_rms_mm']:.1f} mm" + (f", step cap hit {cap.n_capped}/{cap.n}" if cap else ""))

# ---------------------------------------------------------------- closed loop: reconstruction at unobserved points
th = theta.detach().numpy(); be = betas.detach().numpy(); outline = est_outline()
R_est = est_room(outline); R_true = T; R_nobump = make_rect(seed=args.seed, objs=False)      # same wobble + beta, features removed
pm_final = profile_metrics(outline, full=True)
R_start = _make("start", "", *_wobbled_polygon([[th0[0], th0[1]], [th0[2], th0[1]], [th0[2], th0[3]], [th0[0], th0[3]]], np.random.default_rng(0), 0.0), [complex(*bb) for bb in b0], [], tuple(src[0]), "", "")
rec = {name: [recon_nmse(R, ctx, p_obs[i]) for ctx, i in zip(ctxs, ev)] for name, R in (("est", R_est), ("start", R_start), ("nobump", R_nobump), ("true", R_true))}
run = dict(args=vars(args), K=K, nn=dict(pe=args.pe, width=args.width, depth=args.depth, s_out=args.s_out, n_params=K, finest_wavelength_m=5.0/2**(args.pe - 1)), net_params=[p.detach().numpy().tolist() for p in net.params], seed=args.seed, theta0=th0.tolist(), theta=th.tolist(), beta_true=B_TRUE.tolist(), **summ(th, be), stages=stage_out, hist=hist,
           recon_dB=rec, eval_freqs=EVAL, mics=mics.tolist(), feats=[list(f) for f in FEATS], final=pm_final, outline_true=np.asarray(T["outline"])[::2].tolist(), outline_est=np.asarray(outline).tolist(), t_s=time.time() - t0)
JF.write_text(json.dumps(run, indent=1) + "\n")
log(f"DONE: wall err mm {np.round(run['wall_err_mm'], 1)} (start {np.round(1e3*(th0 - TH_TRUE), 0)}), |beta err| {np.round(run['beta_err'], 3)}; "
    f"recon dB per f: est {np.round(rec['est'], 1)} nobump {np.round(rec['nobump'], 1)} start {np.round(rec['start'], 1)} true {np.round(rec['true'], 1)}")
log(f"final: {fstr(pm_final)}, outline rms {pm_final['outline_rms_mm']:.1f} mm, flat {pm_final['flat_rms_mm']:.1f} mm"); log("IDENT FEAT NN DONE")

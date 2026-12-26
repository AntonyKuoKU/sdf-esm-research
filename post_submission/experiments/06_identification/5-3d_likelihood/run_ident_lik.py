# 5-3 (d): coarse-to-fine frequency staging of the wall + per-wall beta identification with the LIKELIHOOD objectives of
# lib/likelihood.py instead of the fit-type least squares of run_ident_staged.py.  Same truth, mics, noise and start
# (+-10 cm) as run_ident_staged.py (seed -> rng(1000*seed+M)).  Objective per stage:
#   --obj low   : marginal complex-Gaussian likelihood (ESM coefficients and source strength integrated out), profiled noise
#   --obj lowk  : same with the source strength known
#   --obj mix   : low likelihood on the bands below --split Hz, dephased band-energy likelihood (known source power) above
#   --obj high  : dephased band-energy likelihood alone (known source power); --objs 'high;low' = per-stage objectives
# Gradient: --grad torch (default): autograd of the torch likelihood (lib/likelihood_torch.py) w.r.t. samples and beta, geometry by FD of
# the samples (one geometry per parameter); --grad fd: forward differences of the objective in every parameter (13 evaluations/iteration).
# Run: python experiments/06_identification/5-3d_likelihood/run_ident_lik.py --obj low --stages "100,200;300,500;700,1000" --tag _low
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, forward_backward, rect_robin_model
from likelihood import nll_low, nll_high
import likelihood_torch as lt
from fem_cache import get_fem_room
from scene import scene_cfgs
from evalgeo import Context
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET, _wobbled_polygon, _make
from tol_model import Model
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--first_seed", type=int, default=0); ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--stages", default="100,200;300,500;700,1000"); ap.add_argument("--cumulative", type=int, default=1)
ap.add_argument("--iters_per", type=int, default=100); ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01)
ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--tag", default="")
ap.add_argument("--start_keep", type=float, default=0.0, help="> 0: clip the start walls so that every microphone and the source lie inside the start room by this margin [m] (their positions are known; needed for start errors above the microphone margin of 0.4 m)")
ap.add_argument("--lr_th0", type=float, default=0.0, help="> 0: wall step size of the FIRST stage only (a rough start needs larger steps at the lowest frequency); the later stages keep --lr_th")
ap.add_argument("--dom", type=float, default=0.0, help="> 0: the grid on which the boundary is extracted covers the START room plus this many metres on every side (no knowledge of the truth; the box handed to the geometry is 0.5 m smaller because the geometry adds a margin of 0.5 m itself); 0: the bounding box of the TRUE room plus 0.5 m (a start room with a corner outside that grid is sampled wrongly)")
ap.add_argument("--start_k", type=int, default=0, help="> 0: further start of a multi-start: the given rough shape (start 0, after clipping) with every wall shifted by start_err x U(-1, 1), clipped again; uses no knowledge of the truth (needs --start_keep)")
ap.add_argument("--fix_walls", type=int, default=0, help="1: keep the walls at the start value and identify the admittance only (an externally measured shape used as is; no geometry gradient)")
ap.add_argument("--obj", default="low", choices=["low", "lowk", "mix", "ls", "high"]); ap.add_argument("--split", type=float, default=600.0)
ap.add_argument("--objs", default="", help="';'-separated objective per stage (overrides --obj), e.g. 'high;low' = dephased band energy first, then coherent")
ap.add_argument("--fd_h", type=float, default=1e-5); ap.add_argument("--grad", default="torch", choices=["torch", "fd"], help="torch: autograd (likelihood_torch.value_and_grad, samples by FD); fd: forward differences of the objective in every parameter"); ap.add_argument("--guard", type=int, default=0, help="1: reject steps that raise the objective and halve the lr")
ap.add_argument("--w_bc", type=float, default=1.0, help="weight of the boundary-condition rows in the marginal likelihood, identification only (the reconstruction keeps its leave-one-out weight); see 09_3d_shoebox/README.md, addendum of 12/20")
ap.add_argument("--amp", type=float, default=0.01, help="wobble of the TRUE walls [m], max |displacement| (0 = straight walls); microphones, noise and start values stay those of the wobbling room")
ap.add_argument("--wseed", type=int, default=0, help="seed of the wobble of the TRUE walls (shape of the wobble; 0 = the room of all earlier runs); the microphones stay those of seed 0, +-1 cm")
ap.add_argument("--eval_margin", type=float, default=0.0, help="drop evaluation points closer than this to the true wall [m] (shape 1 has one grid point of 12470 on the wall, outside the FEM mesh)")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"ident_lik{args.tag}.json"
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]
EVAL = [100.0, 200.0, 300.0, 500.0, 700.0, 1000.0]
FREQS = sorted({f for s in STAGES for f in s} | set(EVAL)); fidx = {f: i for i, f in enumerate(FREQS)}
T = make_rect(seed=args.wseed, amp=args.amp, objs=False); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); TW = make_rect(objs=False); geo_mic = SDFGeometryProj(TW["sdf"](), TW["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in FREQS]
cfgs_id = [dataclasses.replace(c, w_bc=args.w_bc) for c in cfgs]   # identification only
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ev = [fidx[f] for f in EVAL]; ctxs = [Context(sdf_t, geo_t, cfgs[i], fems[i], eval_margin=args.eval_margin) for i in ev]
log(f"truth {T['name']}, wall wobble +-{1e3*args.amp:g} mm (shape {args.wseed}), w_bc {args.w_bc:g}, M {args.M}, obj {args.obj} / {args.objs}, stages {STAGES}, freqs {FREQS}, FEM ready")

def est_room(theta, betas):
    x0, y0, x1, y1 = theta; V = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    out, wid = _wobbled_polygon(V, np.random.default_rng(0), 0.0)
    return _make("est_rect", "推定", out, wid, [complex(*bb) for bb in betas], [], tuple(src[0]), "", "")
def recon_nmse(R, ctx, mics, p_obs):
    m = Model(R, ctx.cfg, ctx.pin); x, w = m.solve_loo(mics, p_obs); return float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask]))
def summ(th, be):
    return dict(wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(),
                beta_err=np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])).tolist())

OBJS = args.objs.split(";") if args.objs else [args.obj]*len(STAGES); assert len(OBJS) == len(STAGES)
def objective(phi, beta_fn, c_s, mics, p_s, obj=None):
    obj = obj or args.obj
    geoms = [phi.geometry(c) for c in c_s]; bcols = [beta_fn(g["col"]).detach().numpy() for g in geoms]
    if obj == "high": return nll_high(c_s, mics, p_s, geoms, bcols, variance="band", known_a=True)[0]
    if obj == "ls": return float(forward_backward(phi, c_s, mics, p_s, geoms=geoms, want_grad=False, beta_fn=beta_fn)[0])
    if obj in ("low", "lowk"): return nll_low(c_s, mics, p_s, geoms, bcols, known_source=(obj == "lowk"))[0]
    lo = [i for i, c in enumerate(c_s) if c.f < args.split]; hi = [i for i, c in enumerate(c_s) if c.f >= args.split]; v = 0.0
    if lo: v += nll_low([c_s[i] for i in lo], mics, [p_s[i] for i in lo], [geoms[i] for i in lo], [bcols[i] for i in lo])[0]
    if hi: v += nll_high([c_s[i] for i in hi], mics, [p_s[i] for i in hi], [geoms[i] for i in hi], [bcols[i] for i in hi], variance="band", known_a=True)[0]
    return v

def value_and_grad(phi, beta_fn, params, c_s, mics, p_s, obj):
    """forward differences in every parameter element (frozen sample counts keep the objective continuous)."""
    J0 = objective(phi, beta_fn, c_s, mics, p_s, obj); grads = []
    for p in params:
        g = torch.zeros_like(p)
        for flat in range(p.numel()):
            with torch.no_grad(): p.view(-1)[flat] += args.fd_h
            try: g.view(-1)[flat] = (objective(phi, beta_fn, c_s, mics, p_s, obj) - J0)/args.fd_h
            finally:
                with torch.no_grad(): p.view(-1)[flat] -= args.fd_h
        grads.append(g)
    return J0, grads

res = json.loads(JF.read_text()) if JF.exists() else dict(args=vars(args), stages=STAGES, freqs=FREQS, runs=[])
done = {r["seed"] for r in res["runs"]}
for seed in range(args.first_seed, args.seeds):
    if seed in done: continue
    rng = np.random.default_rng(1000*seed + args.M)
    mics = geo_mic.sample_interior(args.M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
    p_obs = [None]*len(FREQS)
    for f in EVAL + [f for f in FREQS if f not in EVAL]:                    # same noise draws as run_ident_staged for the union [100..1000]
        i = fidx[f]; cfg, fem = cfgs[i], fems[i]
        p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-args.snr/20)
        p_obs[i] = p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M))
    th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 4)*rng.uniform(0.5, 1.0, 4); b0 = np.tile([0.03, 0.0], (4, 1))
    if args.start_keep > 0:
        P = np.vstack([mics, src]); th0[:2] = np.minimum(th0[:2], P.min(0) - args.start_keep); th0[2:] = np.maximum(th0[2:], P.max(0) + args.start_keep)
        if args.start_k > 0:
            th0 = th0 + args.start_err*np.random.default_rng(7919*args.start_k + 1000*seed + args.M).uniform(-1, 1, 4); th0[:2] = np.minimum(th0[:2], P.min(0) - args.start_keep); th0[2:] = np.maximum(th0[2:], P.max(0) + args.start_keep)
    theta = torch.tensor(th0, requires_grad=False); betas = torch.tensor(b0, requires_grad=False)
    phi_fn, beta_fn, params = rect_robin_model(theta, betas); phi = TorchPhi(phi_fn, params, T["bbox"] if args.dom <= 0 else (th0[0] - args.dom + 0.5, th0[1] - args.dom + 0.5, th0[2] + args.dom - 0.5, th0[3] + args.dom - 0.5)); phi.z_split = False; phi.corner_min_turn = 45.0; phi.geom_params = [] if args.fix_walls else [0]
    hist = []; stage_out = []; t0 = time.time(); used = []
    for s, band in enumerate(STAGES):
        used = sorted(set(used) | set(band)) if args.cumulative else list(band)
        sel = [fidx[f] for f in used]; c_s = [cfgs_id[i] for i in sel]; p_s = [p_obs[i] for i in sel]
        phi.frozen = {}
        opt = torch.optim.Adam([dict(params=[theta], lr=0.0 if args.fix_walls else args.lr_th0 if (s == 0 and args.lr_th0 > 0) else args.lr_th), dict(params=[betas], lr=args.lr_b)])
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.iters_per//3), gamma=0.3); n_rej = 0
        for it in range(args.iters_per):
            try:
                if args.grad == "torch" and OBJS[s] != "ls":
                    J, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low" if OBJS[s] in ("low", "lowk") else OBJS[s], known_source=(OBJS[s] == "lowk"), known_a=True, variance="band", fd_h=args.fd_h, split=args.split)
                else: J, grads = value_and_grad(phi, beta_fn, params, c_s, mics, p_s, OBJS[s])
            except Exception as e: log(f"seed {seed} stage {s} it {it} FAILED ({e!r})"); break
            for p, g in zip(params, grads): p.grad = g
            saved = [p.detach().clone() for p in params]; opt.step(); sched.step()
            with torch.no_grad(): betas[:, 0].clamp_(min=0.0)
            if args.guard:
                try: Jn = objective(phi, beta_fn, c_s, mics, p_s, OBJS[s])
                except Exception: Jn = np.inf
                if not np.isfinite(Jn) or Jn > J + 1e-9:
                    with torch.no_grad():
                        for p, sv in zip(params, saved): p.copy_(sv)
                    for gr in opt.param_groups: gr["lr"] *= 0.5
                    n_rej += 1
            th = theta.detach().numpy(); hist.append(dict(stage=s, it=it, J=float(J), wall_err_mm=(1e3*(th - TH_TRUE)).tolist()))
            if it % 20 == 0 or it == args.iters_per - 1:
                log(f"seed {seed} stage {s} {used} it {it:3d} obj {J:10.2f} rej {n_rej:3d} | walls err mm {np.round(1e3*(th - TH_TRUE), 1)} | beta "
                    + " ".join(f"{bb[0]:.3f}{bb[1]:+.3f}j" for bb in betas.detach().numpy()) + f" ({time.time()-t0:.0f}s)")
        th = theta.detach().numpy(); be = betas.detach().numpy()
        stage_out.append(dict(stage=s, freqs=used, objective=OBJS[s], obj=hist[-1]["J"], n_rejected=n_rej, **summ(th, be)))
        log(f"seed {seed} stage {s} END: wall rms {stage_out[-1]['wall_rms_mm']:.1f} mm, |beta err| {np.round(stage_out[-1]['beta_err'], 3)}")
    th = theta.detach().numpy(); be = betas.detach().numpy()
    def room_or_none(th_, b_, what):   # a failed identification can put a wall next to the source: no reconstruction then (recorded as null)
        try: return est_room(th_, b_)
        except AssertionError as e: log(f"seed {seed}: no reconstruction for the {what} room ({e})"); return None
    R_est = room_or_none(th, be, "estimated"); R_tape = make_rect(amp=0.0, objs=False, betas=False); R_start = room_or_none(th0, b0, "start")
    rec = {name: ([recon_nmse(R, ctx, mics, p_obs[i]) for ctx, i in zip(ctxs, ev)] if R is not None else [None]*len(ev)) for name, R in (("est", R_est), ("start", R_start), ("tape", R_tape), ("true", T))}
    run = dict(seed=seed, theta0=th0.tolist(), theta=th.tolist(), beta_true=B_TRUE.tolist(), **summ(th, be), stages=stage_out, hist=hist, recon_dB=rec, eval_freqs=EVAL, t_s=time.time() - t0)
    res["runs"].append(run); JF.write_text(json.dumps(res, indent=1) + "\n")
    log(f"seed {seed} DONE: wall err mm {np.round(run['wall_err_mm'], 1)} (start {np.round(1e3*(th0 - TH_TRUE), 0)}), |beta err| {np.round(run['beta_err'], 3)}; "
        f"recon dB per f: est {rec['est'] if R_est is None else np.round(rec['est'], 1)} start {rec['start'] if R_start is None else np.round(rec['start'], 1)} tape {np.round(rec['tape'], 1)} true {np.round(rec['true'], 1)}")
log("IDENT LIK DONE")

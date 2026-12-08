# 5.2 robustness sweep: how far off may the EXTERNAL object information be?  Realistic rectangle (5x4, +-1 cm wobble, per-wall beta,
# the 2 rigid objects); model = rectangle (4 walls) + 4 complex beta + the 2 objects with KNOWN shape and estimated centres (12 unknowns).
# The object centres start obj_err m off (random direction, 0.8-1.0 x obj_err), the walls start_err m off (+-5..10 cm).
# Objective: low-f marginal likelihood, autodelta, analytic sampling map (no wedge: rectangle), 5-3 (a)/5-4 (c) staging
# 100-200 -> +300 -> +500 -> +700-1000.  Closed loop at the evaluation frequencies: estimate / start / flat rectangle with the true
# objects (reference) / truth.  One JSON per (obj_err, seed).
# Run: python experiments/06_identification/5-2b_robust_objs/run_ident_robust.py --obj_err 0.20 --seed 0 --tag _e20_s0
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, box_sdf_t, rbox_sdf_t
import likelihood_torch as lt
from fem_cache import get_fem_room
from scene import scene_cfgs
from evalgeo import Context
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET, _wobbled_polygon, _make
from tol_model import Model
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stages", default="100,200;300;500;700,1000"); ap.add_argument("--iters_per", type=int, default=100)
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_obj", type=float, default=0.01)
ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--obj_err", type=float, default=0.20)
ap.add_argument("--gradcheck", type=int, default=0, help="1: FD check of the gradient at the start (200 Hz) and exit"); ap.add_argument("--gc_h", type=float, default=1e-4)
ap.add_argument("--tag", default="")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"ident_robust{args.tag}.json"
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]
EVAL = [100.0, 200.0, 300.0, 500.0, 700.0, 1000.0]
FREQS = sorted({f for s in STAGES for f in s} | set(EVAL)); fidx = {f: i for i, f in enumerate(FREQS)}
T = make_rect(objs=True); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
OBJS_TRUE = T["objs"]                                    # [["disc", [3.6, 2.9, 0.30]], ["rbox", [3.3, 0.9, 0.35, 0.25]]]
NAMES_TH = ["x0 left", "y0 bottom", "x1 right", "y1 top"]
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in FREQS]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ev = [fidx[f] for f in EVAL]; ctxs = [Context(sdf_t, geo_t, cfgs[i], fems[i]) for i in ev]
log(f"truth {T['name']} objs {OBJS_TRUE}, stages {STAGES}, M {args.M}, obj_err {args.obj_err}, FEM ready")

# ---------------------------------------------------------------- data (mics / noise: rng(1000 seed + M), independent of obj_err; the object start is drawn after)
rng = np.random.default_rng(1000*args.seed + args.M)
mics = geo_t.sample_interior(args.M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
p_obs = [None]*len(FREQS)
for f in EVAL + [f for f in FREQS if f not in EVAL]:
    i = fidx[f]; cfg, fem = cfgs[i], fems[i]
    p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-args.snr/20)
    p_obs[i] = p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M))
th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 4)*rng.uniform(0.5, 1.0, 4); b0 = np.tile([0.03, 0.0], (4, 1))
def obj_extent(kind, p): return p[2] if kind == "disc" else float(np.hypot(p[2], p[3]))
c0 = []
for kind, p in OBJS_TRUE:                                 # same direction/radius draw for every obj_err (rng state identical up to here) -> the sweep moves the start along one ray
    for _ in range(100):
        a1 = rng.uniform(0, 2*np.pi); r1 = rng.uniform(0.8, 1.0)*args.obj_err; c = np.array(p[:2]) + r1*np.array([np.cos(a1), np.sin(a1)])
        inside = (c[0] - obj_extent(kind, p) > 0.15 and c[0] + obj_extent(kind, p) < 5 - 0.15 and c[1] - obj_extent(kind, p) > 0.15 and c[1] + obj_extent(kind, p) < 4 - 0.15)
        clear = all(np.linalg.norm(c - cc) > obj_extent(kind, p) + obj_extent(kk, pp) + 0.10 for cc, (kk, pp) in zip(c0, OBJS_TRUE))
        if inside and clear: break
    c0.append(c)

# ---------------------------------------------------------------- model
theta = torch.tensor(th0); betas = torch.tensor(b0); objc = torch.tensor(np.array(c0).ravel())
def obj_sdf_t(p):
    out = None
    for j, (kind, pp) in enumerate(OBJS_TRUE):
        c = objc[2*j:2*j + 2]
        if kind == "disc": d = torch.sqrt(((p - c)**2).sum(-1) + 1e-14) - pp[2]
        else: d = rbox_sdf_t(p, c[0], c[1], torch.tensor(pp[2]), torch.tensor(pp[3]))
        out = d if out is None else torch.minimum(out, d)
    return out
def phi_fn(p): return torch.maximum(box_sdf_t(p, theta[0], theta[1], theta[2], theta[3]), -obj_sdf_t(p))
def wall_dist(col, th=None):
    x0, y0, x1, y1 = theta.detach().numpy() if th is None else th; col = np.atleast_2d(col)
    return np.stack([np.abs(col[:, 1] - y0), np.abs(col[:, 0] - x1), np.abs(col[:, 1] - y1), np.abs(col[:, 0] - x0)], 1)   # CCW bottom, right, top, left (BETA_SET order)
def obj_sdf_np(pts):
    with torch.no_grad(): return obj_sdf_t(torch.as_tensor(np.atleast_2d(pts))).numpy()
def beta_fn(col_np):
    col = np.atleast_2d(col_np); dw = wall_dist(col); wid = torch.as_tensor(np.argmin(dw, axis=1))
    bt = torch.complex(betas[wid, 0], betas[wid, 1]); on_obj = torch.as_tensor(np.abs(obj_sdf_np(col)) < dw.min(1)); return torch.where(on_obj, torch.zeros_like(bt), bt)
params = [theta, betas, objc]
phi = TorchPhi(phi_fn, params, T["bbox"]); phi.wedges = False; phi.z_split = False; phi.corner_min_turn = 45.0; phi.autodelta = True; phi.geom_params = [0, 2]
SAMPLING = "torch"
obj_err0 = [float(1e3*np.linalg.norm(c - np.array(p[:2]))) for c, (k, p) in zip(c0, OBJS_TRUE)]
log(f"start walls {np.round(1e3*(th0 - TH_TRUE), 0)} mm, object centres {np.round(obj_err0, 0)} mm off")

# ---------------------------------------------------------------- evaluation helpers
def summ(th, be):
    e = th - TH_TRUE
    return dict(wall_err_mm=(1e3*e).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean(e**2))), betas=be.tolist(),
                beta_err=np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])).tolist(),
                obj_centre_err_mm=[float(1e3*np.linalg.norm(objc.detach().numpy()[2*j:2*j + 2] - np.array(p[:2]))) for j, (k, p) in enumerate(OBJS_TRUE)])
def objs_now(c=None):
    c = objc.detach().numpy() if c is None else np.asarray(c).ravel(); return [[k, [float(c[2*j]), float(c[2*j + 1])] + list(p[2:])] for j, (k, p) in enumerate(OBJS_TRUE)]
def poly_room(th, bt, objs, name):
    x0, y0, x1, y1 = th; out, wid = _wobbled_polygon([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.random.default_rng(0), 0.0)
    return _make(name, "", out, wid, bt, objs, tuple(src[0]), "", "")
def recon_nmse(R, ctx, p_o):
    m = Model(R, ctx.cfg, ctx.pin); x, _ = m.solve_loo(mics, p_o); return float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask]))

# ---------------------------------------------------------------- optional FD gradient check (h = 1e-4) at 200 Hz
if args.gradcheck:
    c_s = [cfgs[fidx[200.0]]]; p_s = [p_obs[fidx[200.0]]]; phi.frozen = {}
    J0, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling=SAMPLING); h = args.gc_h
    checks = [(0, j, NAMES_TH[j]) for j in range(4)] + [(1, 0, "beta0 re"), (1, 3, "beta1 im"), (1, 5, "beta2 im")] + [(2, 0, "disc cx"), (2, 1, "disc cy"), (2, 2, "rbox cx"), (2, 3, "rbox cy")]
    for pi, j, name in checks:
        p = params[pi]; vals = []
        for sgn in (+1, -1):
            with torch.no_grad(): p.view(-1)[j] += sgn*h
            vals.append(lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling=SAMPLING)[0])
            with torch.no_grad(): p.view(-1)[j] -= sgn*h
        fd = (vals[0] - vals[1])/(2*h); ag = float(grads[pi].view(-1)[j]); log(f"gradcheck {name:10s} autograd {ag:+.6e} FD {fd:+.6e} ratio {ag/fd if fd != 0 else float('nan'):.4f}")
    log("GRADCHECK DONE"); sys.exit(0)

# ---------------------------------------------------------------- staged optimisation
hist, stage_out = [], []; t0 = time.time(); used = []
for s, band in enumerate(STAGES):
    used = sorted(set(used) | set(band)); sel = [fidx[f] for f in used]; c_s = [cfgs[i] for i in sel]; p_s = [p_obs[i] for i in sel]
    phi.frozen = {}
    opt = torch.optim.Adam([dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b), dict(params=[objc], lr=args.lr_obj)])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.iters_per//3), gamma=0.3)
    for it in range(args.iters_per):
        try: J, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling=SAMPLING)
        except Exception as e: log(f"stage {s} it {it} FAILED ({e!r})"); break
        for p, g in zip(params, grads): p.grad = g
        opt.step(); sched.step()
        with torch.no_grad(): betas[:, 0].clamp_(min=0.0)
        th = theta.detach().numpy(); sm = summ(th, betas.detach().numpy())
        hist.append(dict(stage=s, it=it, J=float(J), wall_err_mm=sm["wall_err_mm"], obj_centre_err_mm=sm["obj_centre_err_mm"]))
        if it % 20 == 0 or it == args.iters_per - 1:
            log(f"stage {s} {used} it {it:3d} obj {J:10.2f} | walls err mm {np.round(1e3*(th - TH_TRUE), 1)} | beta "
                + " ".join(f"{bb[0]:.3f}{bb[1]:+.3f}j" for bb in betas.detach().numpy()) + f" | obj {np.round(sm['obj_centre_err_mm'], 0)} mm ({time.time()-t0:.0f}s)")
    th = theta.detach().numpy(); be = betas.detach().numpy()
    stage_out.append(dict(stage=s, freqs=used, obj_fun=hist[-1]["J"], **summ(th, be), objs=objs_now()))
    log(f"stage {s} END: wall rms {stage_out[-1]['wall_rms_mm']:.1f} mm, objects {np.round(stage_out[-1]['obj_centre_err_mm'], 0)} mm, |beta err| {np.round(stage_out[-1]['beta_err'], 3)}")

# ---------------------------------------------------------------- closed loop
th = theta.detach().numpy(); be = betas.detach().numpy()
R_est = poly_room(th, [complex(*bb) for bb in be], objs_now(), "est"); R_start = poly_room(th0, [complex(*bb) for bb in b0], objs_now(c0), "start")
R_flat = make_rect(amp=0.0, objs=True); R_true = T                      # flat rectangle + true objects + true beta: the "perfect parametric model" reference
rec = {name: [recon_nmse(R, ctx, p_obs[i]) for ctx, i in zip(ctxs, ev)] for name, R in (("est", R_est), ("start", R_start), ("flat_trueobj", R_flat), ("true", R_true))}
run = dict(args=vars(args), seed=args.seed, obj_err=args.obj_err, theta_true=TH_TRUE.tolist(), theta0=th0.tolist(), theta=th.tolist(), beta_true=B_TRUE.tolist(), objs_true=OBJS_TRUE,
           objs0=objs_now(c0), obj_start_err_mm=obj_err0, objs=objs_now(), **summ(th, be), stages=stage_out, hist=hist, recon_dB=rec, eval_freqs=EVAL, mics=mics.tolist(), t_s=time.time() - t0)
JF.write_text(json.dumps(run, indent=1) + "\n")
log(f"DONE: wall err mm {np.round(run['wall_err_mm'], 1)} (start {np.round(1e3*(th0 - TH_TRUE), 0)}), objects {np.round(run['obj_centre_err_mm'], 0)} mm (start {np.round(obj_err0, 0)}), |beta err| {np.round(run['beta_err'], 3)}; "
    f"recon dB per f: est {np.round(rec['est'], 1)} start {np.round(rec['start'], 1)} flat+true objs {np.round(rec['flat_trueobj'], 1)} true {np.round(rec['true'], 1)}")
log("IDENT ROBUST DONE")

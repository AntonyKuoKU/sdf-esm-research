# 5-4 case (c): identify an L-SHAPED room (6 wall coordinates + 6 per-wall admittances) from M microphones.
#   phi = min(box(x0, y0, x1, cy), box(x0, y0, cx, y1)),  theta = (x0, y0, x1, y1, cx, cy); (cx, cy) = the re-entrant corner.
# Truth: rooms_real.make_lroom = L 4x6 minus 2x3 (+-1 cm wobble, per-wall beta, optionally the 2 rigid objects).
# Objective: low-f marginal likelihood, autodelta, WEDGE basis at the re-entrant corner (gradient = FD of the samples, --wedges 1, default;
#   --wedges 0 = analytic sampler without wedge: the missing corner singularity biases the notch wall by ~25 mm / Im beta 0.1-0.2 at M = 10),
# frequency staging 100-200 -> +300 -> +500 -> +700-1000 (5-3 (a) protocol).  --objs 1: the two objects are in the model with
# KNOWN shape and start 20 cm off (positions estimated, 5.2 decision).  Closed loop: reconstruction at the evaluation
# frequencies with the estimated room (wedge basis at the estimated corner), the start, the bounding 4x6 rectangle and the truth.
# Run: python experiments/06_identification/5-4c_lroom/run_ident_lroom.py --M 10 --tag _M10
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
from rooms_real import make_lroom, BETA_SET, _wobbled_polygon, _make
from tol_model import Model
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--objs", type=int, default=0, help="1: truth has the two rigid objects; model gets their shapes, estimates their centres")
ap.add_argument("--stages", default="100,200;300;500;700,1000"); ap.add_argument("--iters_per", type=int, default=100)
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_obj", type=float, default=0.01)
ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--obj_err", type=float, default=0.20)
ap.add_argument("--gradcheck", type=int, default=0, help="1: FD check of the gradient at the start (200 Hz) and exit"); ap.add_argument("--gc_h", type=float, default=1e-4); ap.add_argument("--z_split", type=int, default=1, help="1: split/snap the charge layer at its corners too (the offset curve has a 90-deg kink outside the re-entrant corner; unsnapped, the analytic sampler gets d/dcy wrong by ~20 %)"); ap.add_argument("--wedges", type=int, default=1, help="1: wedge basis at the re-entrant corner in the identification model (gradient = FD of the samples incl. the wedge columns); 0: analytic sampler without wedge -> the missing corner singularity biases cy by ~25 mm and Im beta of the notch wall by 0.1-0.2 (M = 10)"); ap.add_argument("--tag", default="")
ap.add_argument("--w_bc", type=float, default=1.0, help="weight of the boundary-condition rows in the marginal likelihood, identification only (the reconstruction keeps its leave-one-out weight); see 09_3d_shoebox/README.md, addendum of 12/20")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"ident_lroom{args.tag}.json"
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]
EVAL = [100.0, 200.0, 300.0, 500.0, 700.0, 1000.0]
FREQS = sorted({f for s in STAGES for f in s} | set(EVAL)); fidx = {f: i for i, f in enumerate(FREQS)}
T = make_lroom(seed=args.seed, objs=bool(args.objs)); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 4, 6, 2, 3], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:6]])
OBJS_TRUE = T["objs"]                                    # [["disc", [cx, cy, r]], ["rbox", [cx, cy, hw, hh]]] or []
NAMES_TH = ["x0 left", "y0 bottom", "x1 right", "y1 top", "cx notch", "cy notch"]
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in FREQS]
cfgs_id = [dataclasses.replace(c, w_bc=args.w_bc) for c in cfgs]   # identification only
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ev = [fidx[f] for f in EVAL]; ctxs = [Context(sdf_t, geo_t, cfgs[i], fems[i]) for i in ev]
log(f"truth {T['name']} objs {OBJS_TRUE}, stages {STAGES}, M {args.M}, FEM ready")

# ---------------------------------------------------------------- data
rng = np.random.default_rng(1000*args.seed + args.M)
mics = geo_t.sample_interior(args.M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
p_obs = [None]*len(FREQS)
for f in EVAL + [f for f in FREQS if f not in EVAL]:
    i = fidx[f]; cfg, fem = cfgs[i], fems[i]
    p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-args.snr/20)
    p_obs[i] = p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M))
th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 6)*rng.uniform(0.5, 1.0, 6); b0 = np.tile([0.03, 0.0], (6, 1))
c0 = []
for kind, p in OBJS_TRUE:
    a1 = rng.uniform(0, 2*np.pi); r1 = rng.uniform(0.8, 1.0)*args.obj_err; c0.append(np.array(p[:2]) + r1*np.array([np.cos(a1), np.sin(a1)]))

# ---------------------------------------------------------------- model
theta = torch.tensor(th0); betas = torch.tensor(b0); objc = torch.tensor(np.array(c0).ravel() if c0 else np.zeros(0))
def room_sdf_t(p, th): return torch.minimum(box_sdf_t(p, th[0], th[1], th[2], th[5]), box_sdf_t(p, th[0], th[1], th[4], th[3]))
def obj_sdf_t(p):
    out = None
    for j, (kind, pp) in enumerate(OBJS_TRUE):
        c = objc[2*j:2*j + 2]
        if kind == "disc": d = torch.sqrt(((p - c)**2).sum(-1) + 1e-14) - pp[2]
        else: d = rbox_sdf_t(p, c[0], c[1], torch.tensor(pp[2]), torch.tensor(pp[3]))
        out = d if out is None else torch.minimum(out, d)
    return out
def phi_fn(p):
    room = room_sdf_t(p, theta)
    return room if not OBJS_TRUE else torch.maximum(room, -obj_sdf_t(p))
def verts(th):
    x0, y0, x1, y1, cx, cy = th; return np.array([[x0, y0], [x1, y0], [x1, cy], [cx, cy], [cx, y1], [x0, y1]])
def wall_dist(col, th=None):
    """distance from each point to each of the 6 wall SEGMENTS (CCW from the bottom wall; same order as make_lroom / BETA_SET)"""
    V = verts(theta.detach().numpy() if th is None else th); col = np.atleast_2d(col); D = []
    for i in range(6):
        a, bb = V[i], V[(i + 1) % 6]; e = bb - a; t = np.clip(((col - a) @ e)/(e @ e), 0, 1); D.append(np.linalg.norm(col - (a + t[:, None]*e), axis=1))
    return np.stack(D, 1)
def obj_sdf_np(pts):
    if not OBJS_TRUE: return np.full(len(np.atleast_2d(pts)), np.inf)
    with torch.no_grad(): return obj_sdf_t(torch.as_tensor(np.atleast_2d(pts))).numpy()
def beta_fn(col_np):
    col = np.atleast_2d(col_np); dw = wall_dist(col); wid = torch.as_tensor(np.argmin(dw, axis=1))
    bt = torch.complex(betas[wid, 0], betas[wid, 1])
    if not OBJS_TRUE: return bt
    on_obj = torch.as_tensor(np.abs(obj_sdf_np(col)) < dw.min(1)); return torch.where(on_obj, torch.zeros_like(bt), bt)
params = [theta, betas] + ([objc] if OBJS_TRUE else [])
phi = TorchPhi(phi_fn, params, T["bbox"]); phi.wedges = bool(args.wedges); phi.z_split = bool(args.z_split); phi.corner_min_turn = 45.0; phi.autodelta = True
SAMPLING = "fd" if args.wedges else "torch"; phi.geom_params = [0] + ([2] if OBJS_TRUE else [])      # FD of the samples only for the parameters that move the geometry
log(f"start walls {np.round(1e3*(th0 - TH_TRUE), 0)} mm" + (f", object centres {[round(1e3*float(np.linalg.norm(c - np.array(p[:2]))), 0) for c, (k, p) in zip(c0, OBJS_TRUE)]} mm off" if c0 else ""))

# ---------------------------------------------------------------- evaluation helpers
def summ(th, be):
    e = th - TH_TRUE
    return dict(wall_err_mm=(1e3*e).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean(e**2))), corner_err_mm=float(1e3*np.hypot(e[4], e[5])), betas=be.tolist(),
                beta_err=np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])).tolist(),
                obj_centre_err_mm=[float(1e3*np.linalg.norm(objc.detach().numpy()[2*j:2*j + 2] - np.array(p[:2]))) for j, (k, p) in enumerate(OBJS_TRUE)])
def loops_now():
    geo = SDFGeometryProj(phi.sdf, T["bbox"], grad_fn=phi.grad, corner_min_turn_deg=45.0); return [np.asarray(L).tolist() for L in geo.oriented_loops(0.0)]
def est_room():
    th = theta.detach().numpy(); beta_w = np.array([complex(*bb) for bb in betas.detach().numpy()])
    def beta_imp(pts):
        pts = np.atleast_2d(pts); dw = wall_dist(pts, th); out = beta_w[np.argmin(dw, 1)].copy()
        if OBJS_TRUE: out[np.abs(obj_sdf_np(pts)) < dw.min(1)] = 0.0
        return out
    return dict(name="est_lroom", label="推定", bbox=T["bbox"], sdf=lambda: phi.sdf, beta_imp=beta_imp, true_corners=[((float(th[4]), float(th[5])), 270.0)], src=T["src"])
def poly_room(th, bt, objs, name):
    """exact polygon room (no wobble) from 6 wall coordinates, per-wall beta list, objects list"""
    out, wid = _wobbled_polygon(verts(th), np.random.default_rng(0), 0.0)
    R = _make(name, "", out, wid, bt, objs, tuple(src[0]), "", ""); R["true_corners"] = [((float(th[4]), float(th[5])), 270.0)]; return R
def recon_nmse(R, ctx, p_o):
    m = Model(R, ctx.cfg, ctx.pin); x, _ = m.solve_loo(mics, p_o); return float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask]))

# ---------------------------------------------------------------- optional FD gradient check (h = 1e-4) at 200 Hz
if args.gradcheck:
    c_s = [cfgs[fidx[200.0]]]; p_s = [p_obs[fidx[200.0]]]; phi.frozen = {}
    J0, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling=SAMPLING); h = args.gc_h
    checks = [(0, j, NAMES_TH[j]) for j in range(6)] + [(1, 0, "beta0 re"), (1, 5, "beta2 re"), (1, 7, "beta3 im")] + ([(2, 0, "disc cx"), (2, 3, "rbox cy")] if OBJS_TRUE else [])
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
    used = sorted(set(used) | set(band)); sel = [fidx[f] for f in used]; c_s = [cfgs_id[i] for i in sel]; p_s = [p_obs[i] for i in sel]
    phi.frozen = {}
    groups = [dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b)] + ([dict(params=[objc], lr=args.lr_obj)] if OBJS_TRUE else [])
    opt = torch.optim.Adam(groups); sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.iters_per//3), gamma=0.3)
    for it in range(args.iters_per):
        try: J, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling=SAMPLING)
        except Exception as e: log(f"stage {s} it {it} FAILED ({e!r})"); break
        for p, g in zip(params, grads): p.grad = g
        opt.step(); sched.step()
        with torch.no_grad(): betas[:, 0].clamp_(min=0.0)
        th = theta.detach().numpy(); sm = summ(th, betas.detach().numpy())
        hist.append(dict(stage=s, it=it, J=float(J), wall_err_mm=sm["wall_err_mm"], corner_err_mm=sm["corner_err_mm"], obj_centre_err_mm=sm["obj_centre_err_mm"]))
        if it % 20 == 0 or it == args.iters_per - 1:
            log(f"stage {s} {used} it {it:3d} obj {J:10.2f} | walls err mm {np.round(1e3*(th - TH_TRUE), 1)} | beta "
                + " ".join(f"{bb[0]:.3f}{bb[1]:+.3f}j" for bb in betas.detach().numpy()) + (f" | obj {np.round(sm['obj_centre_err_mm'], 0)} mm" if OBJS_TRUE else "") + f" ({time.time()-t0:.0f}s)")
    th = theta.detach().numpy(); be = betas.detach().numpy()
    stage_out.append(dict(stage=s, freqs=used, obj_fun=hist[-1]["J"], **summ(th, be), loops=loops_now()))
    log(f"stage {s} END: wall rms {stage_out[-1]['wall_rms_mm']:.1f} mm, corner {stage_out[-1]['corner_err_mm']:.1f} mm, |beta err| {np.round(stage_out[-1]['beta_err'], 3)}")

# ---------------------------------------------------------------- closed loop: reconstruction at unobserved points
th = theta.detach().numpy(); be = betas.detach().numpy()
objs_start = [[k, [float(c[0]), float(c[1])] + list(p[2:])] for c, (k, p) in zip(c0, OBJS_TRUE)]
R_est = est_room(); R_true = T
R_start = poly_room(th0, [complex(*bb) for bb in b0], objs_start, "start")
R_rect = _make("hull", "", *_wobbled_polygon([[0, 0], [4, 0], [4, 6], [0, 6]], np.random.default_rng(0), 0.0), [complex(*bb) for bb in b0[:4]], objs_start, tuple(src[0]), "", "")   # bounding 4x6 rectangle: "told only the outer dimensions"
rec = {name: [recon_nmse(R, ctx, p_obs[i]) for ctx, i in zip(ctxs, ev)] for name, R in (("est", R_est), ("start", R_start), ("rect", R_rect), ("true", R_true))}
run = dict(args=vars(args), seed=args.seed, theta_true=TH_TRUE.tolist(), theta0=th0.tolist(), theta=th.tolist(), beta_true=B_TRUE.tolist(), objs_true=OBJS_TRUE, objs0=objs_start,
           objc=objc.detach().numpy().tolist(), **summ(th, be), stages=stage_out, hist=hist, recon_dB=rec, eval_freqs=EVAL, mics=mics.tolist(),
           outline_true=np.asarray(T["outline"]).tolist(), loops_est=loops_now(), t_s=time.time() - t0)
JF.write_text(json.dumps(run, indent=1) + "\n")
log(f"DONE: wall err mm {np.round(run['wall_err_mm'], 1)} (start {np.round(1e3*(th0 - TH_TRUE), 0)}), corner {run['corner_err_mm']:.1f} mm, |beta err| {np.round(run['beta_err'], 3)}; "
    f"recon dB per f: est {np.round(rec['est'], 1)} rect {np.round(rec['rect'], 1)} start {np.round(rec['start'], 1)} true {np.round(rec['true'], 1)}")
log("IDENT LROOM DONE")

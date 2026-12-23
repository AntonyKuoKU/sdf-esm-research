# Chapter 6, C1: CLOSED LOOP on the realistic rectangle with two objects (chapter 4 truth, lib/rooms_real.make_rect(objs=True):
# 5 x 4 m, +-1 cm wall wobble, per-wall complex beta, rigid disc r 0.30 at (3.6, 2.9) and rigid filleted box 0.35 x 0.25 at (3.3, 0.9)).
# Identification model = the FINAL model of chapter 5 (5-4 (d)): parametric skeleton + gated neural residuals
#   phi(p) = max( phi_rect(theta) + g_c(p) psi_w(frame(p)),  -phi_obj1(p),  -phi_obj2(p) ),
#   phi_objk(p) = |p - c_k| - r_k + g_r(|p - c_k|/r_k) psi_k((p - c_k)/r_k)
# psi_w: ResidualMLP pe 6 (walls, room frame, corner gate with dead zone), psi_k: ResidualMLP pe 4 (objects, 2-D, radial gate).
# The model is told: 4 walls (+-10 cm), 2 objects exist (centres 20 cm off, r0 0.30), nothing about their shapes or the wobble.
# Objective / gradient / staging exactly as 5-4 (d): low-f marginal likelihood (likelihood_torch, sampling="torch"), autodelta,
# no wedges, stages 100+200 (skeleton + beta) -> 100+200 (+ residuals) -> +300 -> +500 -> +700+1000, Adam with warm-up, StepCap,
# boundary prior.  Closed loop: reconstruction NMSE at unobserved points for 100..1500 Hz (identification uses <= 1 kHz) with the
# START geometry, the IDENTIFIED geometry after every stage, the TRUE geometry, and the true walls without objects.
# Run: python experiments/07_closed_loop/c1_rect/run_closed_loop_rect.py --M 10 --tag _M10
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
from scene import scene_cfgs, obj_sdf
from evalgeo import Context
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET, _wobbled_polygon, _make
from rooms_obj import radial_profile
from tol_model import Model
from nnres import ResidualMLP, smootherstep, corner_gate, StepCap, warm_step_lambda
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stages", default="100,200;100,200;300;500;700,1000"); ap.add_argument("--iters_per", type=int, default=100)
ap.add_argument("--eval", default="100,200,300,500,700,1000,1250,1500", help="closed-loop frequencies (FEM references cached by chapter 4)")
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_obj", type=float, default=0.01); ap.add_argument("--lr_w", type=float, default=0.02)
ap.add_argument("--pe_w", type=int, default=6, help="wall residual: PE octaves in the room frame (finest wavelength 5 m / 2^(pe-1))"); ap.add_argument("--pe_o", type=int, default=4, help="object residual: PE octaves in the object frame (finest 2 r0 / 2^(pe-1))")
ap.add_argument("--width", type=int, default=64); ap.add_argument("--depth", type=int, default=3); ap.add_argument("--s_out", type=float, default=0.10)
ap.add_argument("--r0", type=float, default=0.30, help="corner gate radius (walls)"); ap.add_argument("--r_in", type=float, default=0.10, help="corner gate dead zone")
ap.add_argument("--g_in", type=float, default=0.3); ap.add_argument("--g_out", type=float, default=0.6, help="object radial gate: 0 below g_in r0, 1 from g_out r0")
ap.add_argument("--prior_w", type=float, default=0.10, help="pointwise Gaussian prior std of every residual on the CURRENT boundary (m)"); ap.add_argument("--n_prior_w", type=int, default=108); ap.add_argument("--n_prior_o", type=int, default=36)
ap.add_argument("--psi_cap", type=float, default=0.005); ap.add_argument("--warmup", type=int, default=10); ap.add_argument("--w_from_stage", type=int, default=1)
ap.add_argument("--model", default="nn", choices=["nn", "skel"], help="nn: skeleton + neural residuals; skel: skeleton only (rect + 2 discs, residuals off) as a reference")
ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--obj_err", type=float, default=0.20); ap.add_argument("--r_start", type=float, default=0.30)
ap.add_argument("--gradcheck", type=int, default=0); ap.add_argument("--gc_h", type=float, default=1e-4); ap.add_argument("--gc_pert", type=float, default=0.02)
ap.add_argument("--out_w", default="linear", choices=["linear", "dsig"], help="output map of the WALL residual: linear = unbounded (with the corner gate, the original runs), dsig = bump channel minus dent channel, -a_min < psi < a_max (06_identification 5-4 (h); use with --r_in 0 --r0 0.02 = no corner gate)"); ap.add_argument("--a_max", type=float, default=0.40); ap.add_argument("--a_min", type=float, default=0.20)
ap.add_argument("--gc_pert_w", type=float, default=0.0, help="gradcheck perturbation of the wall net (0 = --gc_pert)")
ap.add_argument("--tag", default="")
ap.add_argument("--breakdown", default="", help="C4: path of a finished closed_loop_rect*.json; load its parameters, swap walls / beta / objects with the truth one at a time, reconstruct, write breakdown_rect{tag}.json and exit")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"closed_loop_rect{args.tag}.json"
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]
EVAL = [float(x) for x in args.eval.split(",")]
FREQS = sorted({f for s in STAGES for f in s} | set(EVAL)); fidx = {f: i for i, f in enumerate(FREQS)}
T = make_rect(seed=args.seed, objs=True); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
OBJS_TRUE = T["objs"]                                                     # [["disc", [cx, cy, r]], ["rbox", [cx, cy, hw, hh]]]
C_TRUE = [np.array(o[1][:2], float) for o in OBJS_TRUE]; SDF_OBJ_TRUE = [obj_sdf(o[0], list(o[1])) for o in OBJS_TRUE]
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in FREQS]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ev = [fidx[f] for f in EVAL]; ctxs = [Context(sdf_t, geo_t, cfgs[i], fems[i]) for i in ev]
log(f"truth {T['name']} objs {OBJS_TRUE}, model {args.model}, stages {STAGES}, eval {EVAL}, M {args.M}, FEM ready")

# ---------------------------------------------------------------- data (same recipe as 5-3 (e) / 5-4: rng(1000 seed + M))
rng = np.random.default_rng(1000*args.seed + args.M)
mics = geo_t.sample_interior(args.M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
p_obs = [None]*len(FREQS)
for f in FREQS:
    i = fidx[f]; cfg, fem = cfgs[i], fems[i]
    p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-args.snr/20)
    p_obs[i] = p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M))
th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 4)*rng.uniform(0.5, 1.0, 4); b0 = np.tile([0.03, 0.0], (4, 1))
c0 = []
for ct in C_TRUE:
    a1 = rng.uniform(0, 2*np.pi); r1 = rng.uniform(0.8, 1.0)*args.obj_err; c0.append(ct + r1*np.array([np.cos(a1), np.sin(a1)]))
o0 = [np.r_[c, args.r_start] for c in c0]

# ---------------------------------------------------------------- model
NN = args.model == "nn"
theta = torch.tensor(th0); betas = torch.tensor(b0); objs = [torch.tensor(o) for o in o0]
net_w = ResidualMLP(pe=args.pe_w, width=args.width, depth=args.depth, s_out=args.s_out, seed=args.seed, out=args.out_w, a_max=args.a_max, a_min=args.a_min) if NN else None
nets_o = [ResidualMLP(pe=args.pe_o, width=args.width, depth=args.depth, s_out=args.s_out, seed=args.seed + 10 + k) for k in range(2)] if NN else []
nets = ([net_w] if NN else []) + nets_o; K = sum(n.n_params() for n in nets)
nb = int(round((5.0 - 2*args.r0)/0.15)) + 1; nr = int(round((4.0 - 2*args.r0)/0.15)) + 1
TBd = torch.linspace(0, 1, 4*nb); TRd = torch.linspace(0, 1, 4*nr)
def frame(p):   # metres -> [-1, 1]^2 of the current rectangle
    c = torch.stack([(theta[0] + theta[2])/2, (theta[1] + theta[3])/2]); h = torch.stack([(theta[2] - theta[0])/2, (theta[3] - theta[1])/2]); return (p - c)/h
def corners(): return torch.stack([torch.stack([theta[i], theta[j]]) for i, j in ((0, 1), (2, 1), (2, 3), (0, 3))])
def wall_cap_pts():   # dense skeleton points (moving with theta) for the wall step cap
    x0, y0, x1, y1 = theta[0], theta[1], theta[2], theta[3]; r0 = args.r0
    xb = x0 + r0 + (x1 - x0 - 2*r0)*TBd; yr = y0 + r0 + (y1 - y0 - 2*r0)*TRd
    return torch.cat([torch.stack([xb, y0.expand(len(xb))], 1), torch.stack([x1.expand(len(yr)), yr], 1), torch.stack([xb, y1.expand(len(xb))], 1), torch.stack([x0.expand(len(yr)), yr], 1)], 0)
_ad = torch.linspace(0, 2*np.pi, 4*args.n_prior_o + 1)[:-1]
U_CAP = torch.cat([rr*torch.stack([torch.cos(_ad), torch.sin(_ad)], 1) for rr in (0.8, 1.0, 1.2)], 0)
def psi_w(p): return corner_gate(p, corners(), args.r0, args.r_in)*net_w(frame(p))
def psi_o(k, p):
    o = objs[k]; d = p - o[:2]; r = torch.sqrt((d**2).sum(-1) + 1e-14)
    return smootherstep((r/o[2] - args.g_in)/(args.g_out - args.g_in))*nets_o[k](d/o[2])
def phi_obj(k, p):
    o = objs[k]; d = p - o[:2]; r = torch.sqrt((d**2).sum(-1) + 1e-14)
    return r - o[2] + (psi_o(k, p) if NN else 0.0)
def phi_fn(p):
    room = box_sdf_t(p, theta[0], theta[1], theta[2], theta[3])
    if NN: room = room + psi_w(p)
    return torch.maximum(torch.maximum(room, -phi_obj(0, p)), -phi_obj(1, p))
def wall_dist(col):
    x0, y0, x1, y1 = theta.detach().numpy(); return np.stack([np.abs(col[:, 1] - y0), np.abs(col[:, 0] - x1), np.abs(col[:, 1] - y1), np.abs(col[:, 0] - x0)], 1)
def obj_sdf_np(k):
    def f(pts):
        with torch.no_grad(): return phi_obj(k, torch.as_tensor(np.atleast_2d(pts))).numpy()
    return f
def on_object(col):
    col = np.atleast_2d(col); dw = wall_dist(col).min(1); do = np.minimum(np.abs(obj_sdf_np(0)(col)), np.abs(obj_sdf_np(1)(col))); return do < dw
def beta_fn(col_np):
    col = np.atleast_2d(col_np); wid = torch.as_tensor(np.argmin(wall_dist(col), axis=1)); bt = torch.complex(betas[wid, 0], betas[wid, 1])
    return torch.where(torch.as_tensor(on_object(col)), torch.zeros_like(bt), bt)
params = [theta, betas] + objs + [p for n in nets for p in n.params]; NSK = 2 + len(objs)
slices = []; i0 = NSK
for n in nets: slices.append(slice(i0, i0 + len(n.params))); i0 += len(n.params)
phi = TorchPhi(phi_fn, params, T["bbox"]); phi.wedges = False; phi.z_split = False; phi.corner_min_turn = 45.0; phi.autodelta = True
log(f"model {args.model}: skeleton {4 + 8 + 6} params + residuals {K} weights (walls pe {args.pe_w}, objects pe {args.pe_o}, {args.width} x {args.depth}, s_out {args.s_out}); "
    f"start walls {np.round(1e3*(th0 - TH_TRUE), 0)} mm, centres {[round(1e3*float(np.linalg.norm(c - ct))) for c, ct in zip(c0, C_TRUE)]} mm off, r0 {args.r_start}")

# ---------------------------------------------------------------- loops, priors, metrics
def loops():
    """outer loop (longest) and the inner loops assigned to the nearest object centre"""
    geo = SDFGeometryProj(phi.sdf, T["bbox"], grad_fn=phi.grad, corner_min_turn_deg=45.0); L = sorted(geo.oriented_loops(0.0), key=len)
    outer, inner = L[-1], L[:-1]; by_obj = [[], []]
    for lp in inner:
        m = np.asarray(lp).mean(0); k = int(np.argmin([np.linalg.norm(m - o.detach().numpy()[:2]) for o in objs])); by_obj[k].append(lp)
    return outer, by_obj
def prior_value_and_grad(outer, by_obj):
    """pointwise prior on the CURRENT boundary: (n/N) sum psi(z)^2 / (2 prior_w^2) for the wall residual (outer loop) and each object residual (its loops)"""
    for n in nets:
        for p in n.params: p.grad = None
    Z = np.asarray(outer); Zw = torch.tensor(Z[::max(1, len(Z)//args.n_prior_w)]); v = (args.n_prior_w/len(Zw))*(psi_w(Zw)**2).sum()/(2*args.prior_w**2)
    for k in range(2):
        if by_obj[k]: Z = np.concatenate([np.asarray(L) for L in by_obj[k]], 0); Zo = torch.tensor(Z[::max(1, len(Z)//args.n_prior_o)])
        else: o = objs[k].detach(); al = torch.linspace(0, 2*np.pi, args.n_prior_o + 1)[:-1]; Zo = o[:2] + o[2]*torch.stack([torch.cos(al), torch.sin(al)], 1)
        v = v + (args.n_prior_o/len(Zo))*(psi_o(k, Zo)**2).sum()/(2*args.prior_w**2)
    v.backward()
    return float(v.detach()), [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for n in nets for p in n.params]
ALPHA = np.linspace(-np.pi, np.pi, 360, endpoint=False); RHO_TRUE = [radial_profile(s, c, ALPHA) for s, c in zip(SDF_OBJ_TRUE, C_TRUE)]
def obj_metrics(k):
    rho_e = radial_profile(obj_sdf_np(k), C_TRUE[k], ALPHA); ok = np.isfinite(rho_e) & np.isfinite(RHO_TRUE[k]); e = rho_e - RHO_TRUE[k]
    o = objs[k].detach().numpy()
    return dict(kind=OBJS_TRUE[k][0], centre_err_mm=float(1e3*np.linalg.norm(o[:2] - C_TRUE[k])), r0=float(o[2]), radial_rms_mm=float(1e3*np.sqrt(np.mean(e[ok]**2))) if ok.any() else float("nan"),
                radial_max_mm=float(1e3*np.max(np.abs(e[ok]))) if ok.any() else float("nan"), radial_cover=float(ok.mean()), rho_est=rho_e.tolist())
def wall_metrics(outer):
    """outline error of the outer loop against the true wobbled outline: distance of each estimated point to the true zero set"""
    o = np.asarray(outer); d = sdf_t(o); return dict(outline_rms_mm=float(1e3*np.sqrt(np.mean(d**2))), outline_max_mm=float(1e3*np.max(np.abs(d))))
def summ(th, be):
    return dict(wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(),
                beta_err=np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])).tolist())
def psi_absmax_cm():
    if not NN: return [0.0, 0.0, 0.0]
    with torch.no_grad():
        out = [float(100*psi_w(wall_cap_pts()).abs().max())]
        for k in range(2): o = objs[k]; out.append(float(100*psi_o(k, o[:2] + o[2]*U_CAP[len(_ad):2*len(_ad)]).abs().max()))
    return out
def est_room():
    beta_w = np.array([complex(*bb) for bb in betas.detach().numpy()]); sdf_now = phi.sdf
    def beta_imp(pts):
        pts = np.atleast_2d(pts); out = beta_w[np.argmin(wall_dist(pts), 1)].copy(); out[on_object(pts)] = 0.0; return out
    return dict(name="est_closed", label="推定", bbox=T["bbox"], sdf=lambda: sdf_now, beta_imp=beta_imp, true_corners=[], src=T["src"])
def recon_nmse(R):
    out = []
    for ctx, i in zip(ctxs, ev):
        m = Model(R, ctx.cfg, ctx.pin); x, _ = m.solve_loo(mics, p_obs[i]); out.append(float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask])))
    return out

# ---------------------------------------------------------------- C4: error breakdown of a finished run (no optimisation)
if args.breakdown:
    run = json.loads(Path(args.breakdown).read_text()); assert run["args"]["M"] == args.M and run["args"]["seed"] == args.seed, "breakdown: --M/--seed must match the json"
    with torch.no_grad():
        theta.copy_(torch.tensor(run["theta"])); betas.copy_(torch.tensor(run["betas"]))
        for o, v in zip(objs, run["objs"]): o.copy_(torch.tensor(v))
        for n, ps in zip(nets, run["net_params"]):
            for q, v in zip(n.params, ps): q.copy_(torch.tensor(v))
    sdf_est = phi.sdf; room_true = make_rect(seed=args.seed, objs=False)["sdf"](); beta_true_c = np.array([complex(*bb) for bb in B_TRUE])
    def room_est(pts):
        with torch.no_grad(): return (box_sdf_t(torch.as_tensor(np.atleast_2d(pts)), theta[0], theta[1], theta[2], theta[3]) + (psi_w(torch.as_tensor(np.atleast_2d(pts))) if NN else 0.0)).numpy()
    def objs_est(pts): return np.minimum(obj_sdf_np(0)(pts), obj_sdf_np(1)(pts))
    def objs_true(pts): return np.minimum(SDF_OBJ_TRUE[0](np.atleast_2d(pts)), SDF_OBJ_TRUE[1](np.atleast_2d(pts)))
    def make_R(walls, beta, objects):
        room = room_true if walls else room_est; ob = objs_true if objects else objs_est; bw = beta_true_c if beta else np.array([complex(*bb) for bb in betas.detach().numpy()])
        th = TH_TRUE if walls else theta.detach().numpy()
        def wd(pts): pts = np.atleast_2d(pts); return np.stack([np.abs(pts[:, 1] - th[1]), np.abs(pts[:, 0] - th[2]), np.abs(pts[:, 1] - th[3]), np.abs(pts[:, 0] - th[0])], 1)
        def sdf(pts): pts = np.atleast_2d(pts); return np.maximum(room(pts), -ob(pts))
        def beta_imp(pts):
            pts = np.atleast_2d(pts); out = bw[np.argmin(wd(pts), 1)].copy(); out[np.abs(ob(pts)) < wd(pts).min(1)] = 0.0; return out
        return dict(name="bd", label="", bbox=T["bbox"], sdf=lambda: sdf, beta_imp=beta_imp, true_corners=[], src=T["src"])
    VAR = [("est", 0, 0, 0), ("walls_true", 1, 0, 0), ("beta_true", 0, 1, 0), ("objs_true", 0, 0, 1), ("only_walls_est", 0, 1, 1), ("only_beta_est", 1, 0, 1), ("only_objs_est", 1, 1, 0), ("true", 1, 1, 1)]
    out = {}
    for name, w, bb, ob in VAR:
        out[name] = recon_nmse(make_R(w, bb, ob)); log(f"breakdown {name:15s} {np.round(out[name], 1)}")
    out["true_ref"] = recon_nmse(T); log(f"breakdown {'true (T)':15s} {np.round(out['true_ref'], 1)}  (json est {np.round(run['recon_dB']['est'], 1)}, json true {np.round(run['recon_dB']['true'], 1)})")
    (HERE/f"breakdown_rect{args.tag}.json").write_text(json.dumps(dict(M=args.M, seed=args.seed, eval_freqs=EVAL, source=str(args.breakdown), recon_dB=out, wall_rms_mm=run["wall_rms_mm"], outline_rms_mm=run["outline_rms_mm"],
                                                                      beta_err=run["beta_err"], objects=run["objects"]), indent=1) + "\n")
    log("BREAKDOWN DONE"); sys.exit(0)

# ---------------------------------------------------------------- optional FD gradient check at 200 Hz
if args.gradcheck:
    for n in nets:
        with torch.no_grad(): n.params[-2].normal_(0, args.gc_pert_w if (n is net_w and args.gc_pert_w > 0) else args.gc_pert, generator=torch.Generator().manual_seed(7))
    log(f"gradcheck: max|psi| walls / obj1 / obj2 {np.round(psi_absmax_cm(), 2)} cm")
    c_s = [cfgs[fidx[200.0]]]; p_s = [p_obs[fidx[200.0]]]; phi.frozen = {}
    J0, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling="torch"); h = args.gc_h
    checks = [(0, 0, "theta x0"), (0, 3, "theta y1"), (1, 0, "beta0 re"), (2, 0, "obj1 cx"), (2, 2, "obj1 r0"), (3, 1, "obj2 cy")]
    for ni, sl in enumerate(slices): checks += [(sl.start, 0, f"net{ni} W0[0,0]"), (sl.stop - 2, 3, f"net{ni} Wlast[3]"), (sl.stop - 1, 0, f"net{ni} blast")]
    for pi, j, name in checks:
        p = params[pi]; vals = []
        for sgn in (+1, -1):
            with torch.no_grad(): p.view(-1)[j] += sgn*h
            vals.append(lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling="torch")[0])
            with torch.no_grad(): p.view(-1)[j] -= sgn*h
        fd = (vals[0] - vals[1])/(2*h); ag = float(grads[pi].view(-1)[j]); log(f"gradcheck {name:14s} autograd {ag:+.6e} FD {fd:+.6e} ratio {ag/fd if fd != 0 else float('nan'):.4f}")
    log("GRADCHECK DONE"); sys.exit(0)

# ---------------------------------------------------------------- start reference
R_start = _make("start", "", *_wobbled_polygon([[th0[0], th0[1]], [th0[2], th0[1]], [th0[2], th0[3]], [th0[0], th0[3]]], np.random.default_rng(0), 0.0), [complex(*bb) for bb in b0],
                [["disc", [float(o[0]), float(o[1]), float(o[2])]] for o in o0], tuple(src[0]), "", "")
rec = dict(start=recon_nmse(R_start)); log(f"recon start {np.round(rec['start'], 1)} dB at {EVAL}")

# ---------------------------------------------------------------- staged optimisation
hist, stage_out = [], []; t0 = time.time(); used = []
for s, band in enumerate(STAGES):
    used = sorted(set(used) | set(band)); sel = [fidx[f] for f in used]; c_s = [cfgs[i] for i in sel]; p_s = [p_obs[i] for i in sel]
    phi.frozen = {}; opt_w = NN and s >= args.w_from_stage
    groups = [dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b), dict(params=objs, lr=args.lr_obj)] + ([dict(params=[p for n in nets for p in n.params], lr=args.lr_w)] if opt_w else [])
    opt = torch.optim.Adam(groups); sched = torch.optim.lr_scheduler.LambdaLR(opt, warm_step_lambda(args.warmup, args.iters_per//3, 0.3))
    caps = [StepCap(n, args.psi_cap) for n in nets] if (opt_w and args.psi_cap > 0) else []
    for it in range(args.iters_per):
        try: J, grads = lt.value_and_grad(phi, c_s, mics, p_s, beta_fn, obj="low", sampling="torch")
        except Exception as e: log(f"stage {s} it {it} FAILED ({e!r})"); break
        if not np.isfinite(float(J)): log(f"stage {s} it {it} FAILED (non-finite objective)"); break
        J = float(J)
        if opt_w and args.prior_w > 0:
            outer, by_obj = loops(); pv, pg = prior_value_and_grad(outer, by_obj); J += pv
            for i in range(len(pg)): grads[NSK + i] = grads[NSK + i] + pg[i]
        for i, (p, g) in enumerate(zip(params, grads)): p.grad = g if (i < NSK or opt_w) else None
        if caps:
            caps[0].before(frame(wall_cap_pts()))
            for k in range(2): caps[k + 1].before(U_CAP)
        opt.step(); sched.step()
        for c in caps: c.after()
        with torch.no_grad():
            betas[:, 0].clamp_(min=0.0)
            for o in objs: o[2:].clamp_(min=0.08)
        th = theta.detach().numpy(); ce = [float(1e3*np.linalg.norm(o.detach().numpy()[:2] - ct)) for o, ct in zip(objs, C_TRUE)]
        hist.append(dict(stage=s, it=it, J=float(J), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), centre_err_mm=ce, objs=[o.detach().numpy().tolist() for o in objs], psi_absmax_cm=psi_absmax_cm()))
        if it % 20 == 0 or it == args.iters_per - 1:
            log(f"stage {s} {used} it {it:3d} obj {J:10.2f} | walls err mm {np.round(1e3*(th - TH_TRUE), 1)} | centres {np.round(ce, 0)} mm r0 {[round(float(o[2]), 3) for o in objs]} | beta "
                + " ".join(f"{bb[0]:.3f}{bb[1]:+.3f}j" for bb in betas.detach().numpy()) + f" | max|psi| {np.round(hist[-1]['psi_absmax_cm'], 1)} cm ({time.time()-t0:.0f}s)")
    th = theta.detach().numpy(); be = betas.detach().numpy(); outer, by_obj = loops(); om = [obj_metrics(k) for k in range(2)]; wm = wall_metrics(outer)
    rs = recon_nmse(est_room())
    stage_out.append(dict(stage=s, freqs=used, obj_fun=hist[-1]["J"] if hist else None, residual_on=opt_w, **summ(th, be), **wm, objects=om, n_inner_loops=[len(x) for x in by_obj],
                          n_capped=[c.n_capped for c in caps], recon_dB=rs, t_s=time.time() - t0))
    log(f"stage {s} END: wall rms {stage_out[-1]['wall_rms_mm']:.1f} mm (outline {wm['outline_rms_mm']:.1f} mm), |beta err| {np.round(stage_out[-1]['beta_err'], 3)}, "
        f"objects centre {[round(m['centre_err_mm']) for m in om]} mm radial rms {[round(m['radial_rms_mm'], 1) for m in om]} mm, inner loops {[len(x) for x in by_obj]}"
        + (f", step cap hit {[c.n_capped for c in caps]}/{caps[0].n}" if caps else "") + f" | recon {np.round(rs, 1)} dB")

# ---------------------------------------------------------------- closed loop: references
th = theta.detach().numpy(); be = betas.detach().numpy(); outer, by_obj = loops()
R_true = T; R_noobj = make_rect(seed=args.seed, objs=False)
rec.update(est=stage_out[-1]["recon_dB"], true=recon_nmse(R_true), noobj=recon_nmse(R_noobj))
run = dict(args=vars(args), K=K, nets=dict(walls=(dict(pe=args.pe_w, n_params=net_w.n_params()) if NN else None), objects=(dict(pe=args.pe_o, n_params=nets_o[0].n_params()) if NN else None)),
           net_params=[[p.detach().numpy().tolist() for p in n.params] for n in nets], seed=args.seed, theta0=th0.tolist(), theta=th.tolist(), beta0=b0.tolist(), beta_true=B_TRUE.tolist(),
           objs_true=OBJS_TRUE, objs0=[o.tolist() for o in o0], objs=[o.detach().numpy().tolist() for o in objs], **summ(th, be), **wall_metrics(outer), objects=[obj_metrics(k) for k in range(2)],
           stages=stage_out, hist=hist, recon_dB=rec, eval_freqs=EVAL, mics=mics.tolist(), alpha=ALPHA.tolist(), rho_true=[r.tolist() for r in RHO_TRUE],
           outline_est=np.asarray(outer).tolist(), obj_loops_est=[[np.asarray(L).tolist() for L in x] for x in by_obj], t_s=time.time() - t0)
JF.write_text(json.dumps(run, indent=1) + "\n")
log(f"DONE: wall err mm {np.round(run['wall_err_mm'], 1)} (start {np.round(1e3*(th0 - TH_TRUE), 0)}), |beta err| {np.round(run['beta_err'], 3)}, "
    f"objects centre {[round(m['centre_err_mm']) for m in run['objects']]} mm radial rms {[round(m['radial_rms_mm'], 1) for m in run['objects']]} mm; "
    f"recon dB per f {EVAL}: est {np.round(rec['est'], 1)} start {np.round(rec['start'], 1)} noobj {np.round(rec['noobj'], 1)} true {np.round(rec['true'], 1)}")
log("CLOSED LOOP RECT DONE")

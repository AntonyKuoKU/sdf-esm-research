# Chapter 5-3 (c): coarse-to-fine FREQUENCY staging (as 5-3 (a)) on the realistic rectangle WITH the two objects: unknowns =
# walls 4 + per-wall complex beta 4 + disc (cx, cy, r) + filleted box (cx, cy, hw, hh) = 19.  Start = walls +-10 cm, beta 0.03,
# object centres `obj_err` m off (external information), sizes `size_err` m off.  Stages cumulative with a fresh Adam each.
# --obj_mode all     : all 19 parameters free in every stage
#            centres0: in stage 0 the object SIZES are frozen (centres move), everything free afterwards      (5-2 lesson: no shrink escape)
#            from1   : objects frozen in stage 0 (walls + beta only), released from stage 1
# Same truth/mics/noise/start convention as run_ident_rect_objs.py (rng(1000*seed+M)).
# Run: python experiments/06_identification/5-3c_staged_with_objects/run_ident_staged_objs.py --obj_mode centres0 --tag _c0
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, forward_backward, rect_objs_robin_model
from fem_cache import get_fem_room
from scene import scene_cfgs
from evalgeo import Context
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET, _wobbled_polygon, _make
from tol_model import Model
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--stages", default="100,200;300,500;700,1000"); ap.add_argument("--cumulative", type=int, default=1)
ap.add_argument("--iters_per", type=int, default=100); ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_obj", type=float, default=0.01)
ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--obj_err", type=float, default=0.20); ap.add_argument("--size_err", type=float, default=0.05)
ap.add_argument("--obj_mode", default="centres0", choices=["all", "centres0", "from1"]); ap.add_argument("--tag", default=""); ap.add_argument("--first_seed", type=int, default=0); ap.add_argument("--autodelta", type=int, default=0, help="1: per-loop delta/spacings (TorchPhi.autodelta), see 5-3 (e)"); ap.add_argument("--debug", type=int, default=0); ap.add_argument("--freeze", type=int, default=0, help="1: freeze the level-set point counts within each stage (continuous J)"); ap.add_argument("--zsmooth", type=int, default=0, help="1: charge layer sampled without corner split (continuous in the walls)"); ap.add_argument("--sgrad", default="st", choices=["st", "fd"], help="st: straight-through projection gradient; fd: exact gradient of the resampled J (FD of the sampling map, needs --freeze 1 --zsmooth 1)")
ap.add_argument("--guard", type=int, default=0, help="1: reject a step that raises J (restore params, halve all lrs); 2: same, but an accepted step grows the lrs x1.2 back up to the stage start value (line-search-like)"); ap.add_argument("--lr_stage_decay", type=float, default=1.0, help="lrs multiplied by this per stage")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"ident_staged_objs{args.tag}.json"
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]
FREQS = sorted({f for s in STAGES for f in s}); fidx = {f: i for i, f in enumerate(FREQS)}
T = make_rect(objs=True); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
D_TRUE = np.array(T["objs"][0][1], float); R_TRUE = np.array(T["objs"][1][1], float)
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in FREQS]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ctxs = [Context(sdf_t, geo_t, c, fem) for c, fem in zip(cfgs, fems)]
log(f"truth {T['name']} with objects, stages {STAGES}, obj_mode {args.obj_mode}, union freqs {FREQS}, FEM ready")

def room_from(theta, betas, disc, rbox, label="推定"):
    x0, y0, x1, y1 = theta; V = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]; out, wid = _wobbled_polygon(V, np.random.default_rng(0), 0.0)
    objs = [["disc", list(map(float, disc))], ["rbox", list(map(float, rbox))]]
    return _make("est_rect_objs", label, out, wid, [complex(*bb) for bb in betas], objs, tuple(src[0]), "", "")
def recon_nmse(R, ctx, mics, p_obs):
    m = Model(R, ctx.cfg, ctx.pin); x, w = m.solve_loo(mics, p_obs); return float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask]))
def summ(th, be, dn, rn):
    return dict(wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(),
                beta_err=np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])).tolist(),
                disc_c_mm=1e3*float(np.linalg.norm(dn[:2] - D_TRUE[:2])), disc_r_mm=1e3*float(dn[2] - D_TRUE[2]),
                rbox_c_mm=1e3*float(np.linalg.norm(rn[:2] - R_TRUE[:2])), rbox_hw_mm=(1e3*(rn[2:] - R_TRUE[2:])).tolist())

res = json.loads(JF.read_text()) if JF.exists() else dict(args=vars(args), stages=STAGES, freqs=FREQS, runs=[])
done = {r["seed"] for r in res["runs"]}
for seed in range(args.first_seed, args.seeds):
    if seed in done: continue
    rng = np.random.default_rng(1000*seed + args.M)
    mics = geo_t.sample_interior(args.M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
    p_obs = []
    for cfg, fem in zip(cfgs, fems):
        p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-args.snr/20)
        p_obs.append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M)))
    th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 4)*rng.uniform(0.5, 1.0, 4); b0 = np.tile([0.03, 0.0], (4, 1))
    a1, a2 = rng.uniform(0, 2*np.pi, 2); r1, r2 = rng.uniform(0.8, 1.0, 2)*args.obj_err; se = args.size_err
    d0 = D_TRUE + np.array([r1*np.cos(a1), r1*np.sin(a1), -se]); rb0 = R_TRUE + np.array([r2*np.cos(a2), r2*np.sin(a2), -se, se])
    theta = torch.tensor(th0, requires_grad=True); betas = torch.tensor(b0, requires_grad=True); disc = torch.tensor(d0, requires_grad=True); rbox = torch.tensor(rb0, requires_grad=True)
    phi_fn, beta_fn, params = rect_objs_robin_model(theta, betas, disc, rbox); phi = TorchPhi(phi_fn, params, T["bbox"]); phi.z_split = not args.zsmooth; phi.corner_min_turn = 45.0 if args.zsmooth else 25.0; phi.wedges = not args.zsmooth; phi.geom_params = [0, 2, 3]; phi.autodelta = bool(args.autodelta); SG = "fd" if args.sgrad == "fd" else None
    hist = []; stage_out = []; t0 = time.time(); used = []; diverged = False
    for s, band in enumerate(STAGES):
        used = sorted(set(used) | set(band)) if args.cumulative else list(band)
        sel = [fidx[f] for f in used]; c_s = [cfgs[i] for i in sel]; p_s = [p_obs[i] for i in sel]
        dec = args.lr_stage_decay**s
        if args.freeze: phi.frozen = {}                                                   # counts taken from the first forward of this stage
        opt = torch.optim.Adam([dict(params=[theta], lr=args.lr_th*dec), dict(params=[betas], lr=args.lr_b*dec), dict(params=[disc, rbox], lr=args.lr_obj*dec)])
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.iters_per//3), gamma=0.3); n_rej = 0
        lr0 = [grp["lr"] for grp in opt.param_groups]; Jacc = []; n_forced = 0
        for it in range(args.iters_per):
            try: J, Js, grads, _ = forward_backward(phi, c_s, mics, p_s, beta_fn=beta_fn, sampling_grad=SG)
            except Exception as e: log(f"seed {seed} stage {s} it {it} DIVERGED ({e!r})"); diverged = True; break
            if s == 0 and args.obj_mode == "centres0": grads[2][2] = 0.0; grads[3][2:] = 0.0
            if s == 0 and args.obj_mode == "from1": grads[2] = torch.zeros_like(grads[2]); grads[3] = torch.zeros_like(grads[3])
            for p, g in zip(params, grads): p.grad = g
            saved = [p.detach().clone() for p in params]
            opt.step(); sched.step()
            with torch.no_grad(): betas[:, 0].clamp_(min=0.0); disc[2].clamp_(min=0.08); rbox[2:].clamp_(min=0.08)
            if args.guard:                                                                 # guard 1: monotone (reject if J rises, halve lrs)
                try: Jn = forward_backward(phi, c_s, mics, p_s, want_grad=False, beta_fn=beta_fn)[0]   # guard 2: non-monotone line search: reference = max J of the
                except Exception: Jn = np.inf                                               #   last 10 accepted iterations; accepted steps grow lrs x1.2 (<= stage start);
                J_ref = J if args.guard == 1 else max(Jacc[-10:] + [J])                     #   at the lr floor (1e-2 x start) the step is taken anyway (never pins on a tiny cliff)
                at_floor = opt.param_groups[0]["lr"] <= lr0[0]*1e-2 + 1e-30
                tol = 1e-3 if args.guard == 1 else 0.0                                       # guard 2: no tolerance (a tolerance lets J ratchet up 0.1 % per step)
                if np.isfinite(Jn) and Jn > J_ref*(1 + tol) and not (args.guard >= 2 and at_floor):
                    if args.debug: log(f"   REJECT it {it}: J {J:.6e} Jn {Jn:.6e} ratio-1 {Jn/J-1:+.2e} |dth| {float((theta.detach()-saved[0]).abs().max()):.1e} |dobj| {float((disc.detach()-saved[2]).abs().max()):.1e} |db| {float((betas.detach()-saved[1]).abs().max()):.1e} lr {opt.param_groups[0]['lr']:.1e}")
                    with torch.no_grad():
                        for p, q in zip(params, saved): p.copy_(q)
                    for grp in opt.param_groups: grp["lr"] *= 0.5
                    n_rej += 1
                elif not np.isfinite(Jn):
                    with torch.no_grad():
                        for p, q in zip(params, saved): p.copy_(q)
                    for grp in opt.param_groups: grp["lr"] *= 0.5
                    n_rej += 1
                else:
                    if at_floor and Jn > J_ref*(1 + tol): n_forced += 1
                    Jacc.append(Jn)
                    if args.guard >= 2:
                        for grp, l0 in zip(opt.param_groups, lr0): grp["lr"] = min(grp["lr"]*1.2, l0)
            th, dn, rn = theta.detach().numpy(), disc.detach().numpy(), rbox.detach().numpy()
            hist.append(dict(stage=s, it=it, J_dB=10*np.log10(J), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), disc_c_mm=1e3*float(np.linalg.norm(dn[:2] - D_TRUE[:2])), disc_r_mm=1e3*float(dn[2] - D_TRUE[2]),
                             rbox_c_mm=1e3*float(np.linalg.norm(rn[:2] - R_TRUE[:2])), rbox_hw_mm=(1e3*(rn[2:] - R_TRUE[2:])).tolist()))
            if it % 20 == 0 or it == args.iters_per - 1:
                h = hist[-1]; log(f"seed {seed} st{s} {used} it {it:3d} J {h['J_dB']:7.2f} dB rej {n_rej:3d} forced {n_forced:2d} lr {opt.param_groups[0]['lr']:.1e} | walls mm {np.round(1e3*(th - TH_TRUE), 1)} | disc c {h['disc_c_mm']:5.0f} r {h['disc_r_mm']:+4.0f} | box c {h['rbox_c_mm']:5.0f} hw {np.round(h['rbox_hw_mm'], 0)} ({time.time()-t0:.0f}s)")
        th, be, dn, rn = theta.detach().numpy(), betas.detach().numpy(), disc.detach().numpy(), rbox.detach().numpy()
        Jall = np.nan if diverged else forward_backward(phi, cfgs, mics, p_obs, beta_fn=beta_fn)[0]
        stage_out.append(dict(stage=s, freqs=used, J_band_dB=hist[-1]["J_dB"] if hist else np.nan, J_all_dB=10*np.log10(Jall), diverged=diverged, n_rejected=n_rej, n_forced=n_forced, **summ(th, be, dn, rn)))
        if diverged: break
        so = stage_out[-1]; log(f"seed {seed} st{s} END: wall rms {so['wall_rms_mm']:.1f} mm, disc c {so['disc_c_mm']:.0f} mm r {so['disc_r_mm']:+.0f}, box c {so['rbox_c_mm']:.0f} mm hw {np.round(so['rbox_hw_mm'], 0)}, |beta err| {np.round(so['beta_err'], 3)}, J(all) {10*np.log10(Jall):.1f} dB")
    th, be, dn, rn = theta.detach().numpy(), betas.detach().numpy(), disc.detach().numpy(), rbox.detach().numpy()
    cases = (("est", None if diverged else room_from(th, be, dn, rn)), ("start", room_from(th0, b0, d0, rb0)), ("flat_trueobj", make_rect(amp=0.0, objs=True)), ("tape", make_rect(amp=0.0, objs=False, betas=False)), ("true", T))
    rec = {name: ([np.nan]*len(cfgs) if R is None else [recon_nmse(R, ctx, mics, po) for ctx, po in zip(ctxs, p_obs)]) for name, R in cases}
    run = dict(seed=seed, diverged=diverged, theta0=th0.tolist(), theta=th.tolist(), beta_true=B_TRUE.tolist(), disc0=d0.tolist(), disc=dn.tolist(), rbox0=rb0.tolist(), rbox=rn.tolist(),
               disc_true=D_TRUE.tolist(), rbox_true=R_TRUE.tolist(), **summ(th, be, dn, rn), stages=stage_out, hist=hist, recon_dB=rec, t_s=time.time() - t0)
    res["runs"].append(run); JF.write_text(json.dumps(res, indent=1) + "\n")
    log(f"seed {seed} DONE: wall err mm {np.round(run['wall_err_mm'], 1)} (start {np.round(1e3*(th0 - TH_TRUE), 0)}) | disc c {run['disc_c_mm']:.0f} mm (start {1e3*np.linalg.norm(d0[:2]-D_TRUE[:2]):.0f}) r {run['disc_r_mm']:+.0f} | box c {run['rbox_c_mm']:.0f} mm (start {1e3*np.linalg.norm(rb0[:2]-R_TRUE[:2]):.0f}) hw {np.round(run['rbox_hw_mm'], 0)} | |beta err| {np.round(run['beta_err'], 3)}\n"
        f"        recon dB: est {np.round(rec['est'], 1)} start {np.round(rec['start'], 1)} flat+true objs {np.round(rec['flat_trueobj'], 1)} tape {np.round(rec['tape'], 1)} true {np.round(rec['true'], 1)}")
log("STAGED OBJS DONE")

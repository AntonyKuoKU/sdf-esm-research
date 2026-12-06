# Chapter 5-3 (a): coarse-to-fine frequency staging of the wall + per-wall beta identification (complex loss), starting from a
# far initial guess (+-10 cm per wall).  Stage 1 uses only the lowest band (basin half-width ~ c/(2 Df) is wide), later stages
# add higher bands (cumulative by default) and continue from the previous stage's estimate with a fresh Adam.  Same truth, mics,
# noise and start as run_ident_rect.py (seed -> rng(1000*seed+M); observations generated for the sorted union of all stage freqs).
# Run: python experiments/06_identification/5-3a_freq_staging/run_ident_staged.py --stages "100,200;300,500;700,1000" --iters_per 100 --start_err 0.10 --tag _st3
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, forward_backward, rect_robin_model
from fem_cache import get_fem_room
from scene import scene_cfgs
from evalgeo import Context
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET, _wobbled_polygon, _make
from tol_model import Model
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--stages", default="100,200;300,500;700,1000", help="';'-separated stages, each a ','-list of Hz")
ap.add_argument("--cumulative", type=int, default=1, help="1: stage s uses all freqs of stages <= s; 0: only its own band")
ap.add_argument("--iters_per", type=int, default=100); ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01)
ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--tag", default="")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"ident_staged{args.tag}.json"
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]
FREQS = sorted({f for s in STAGES for f in s}); fidx = {f: i for i, f in enumerate(FREQS)}
T = make_rect(objs=False); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in FREQS]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ctxs = [Context(sdf_t, geo_t, c, fem) for c, fem in zip(cfgs, fems)]
log(f"truth {T['name']}, stages {STAGES} cumulative={args.cumulative}, union freqs {FREQS}, FEM ready")

def est_room(theta, betas):
    x0, y0, x1, y1 = theta; V = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    out, wid = _wobbled_polygon(V, np.random.default_rng(0), 0.0)
    return _make("est_rect", "推定", out, wid, [complex(*bb) for bb in betas], [], tuple(src[0]), "", "")

def recon_nmse(R, ctx, mics, p_obs):
    m = Model(R, ctx.cfg, ctx.pin); x, w = m.solve_loo(mics, p_obs); return float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask]))

def summ(th, be):
    return dict(wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(),
                beta_err=np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])).tolist())

res = json.loads(JF.read_text()) if JF.exists() else dict(args=vars(args), stages=STAGES, freqs=FREQS, runs=[])
done = {r["seed"] for r in res["runs"]}
for seed in range(args.seeds):
    if seed in done: continue
    rng = np.random.default_rng(1000*seed + args.M)
    mics = geo_t.sample_interior(args.M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
    p_obs = []
    for cfg, fem in zip(cfgs, fems):
        p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-args.snr/20)
        p_obs.append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M)))
    th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 4)*rng.uniform(0.5, 1.0, 4); b0 = np.tile([0.03, 0.0], (4, 1))
    theta = torch.tensor(th0, requires_grad=True); betas = torch.tensor(b0, requires_grad=True)
    phi_fn, beta_fn, params = rect_robin_model(theta, betas); phi = TorchPhi(phi_fn, params, T["bbox"])
    hist = []; stage_out = []; t0 = time.time(); used = []
    for s, band in enumerate(STAGES):
        used = sorted(set(used) | set(band)) if args.cumulative else list(band)
        sel = [fidx[f] for f in used]; c_s = [cfgs[i] for i in sel]; p_s = [p_obs[i] for i in sel]
        opt = torch.optim.Adam([dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b)])
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.iters_per//3), gamma=0.3)
        diverged = False
        for it in range(args.iters_per):
            try: J, Js, grads, _ = forward_backward(phi, c_s, mics, p_s, beta_fn=beta_fn)
            except ValueError as e:                                                        # walls crossed -> empty level set: divergence
                log(f"seed {seed} stage {s} it {it} DIVERGED ({e})"); diverged = True; break
            for p, g in zip(params, grads): p.grad = g
            opt.step(); sched.step()
            with torch.no_grad(): betas[:, 0].clamp_(min=0.0)
            th = theta.detach().numpy(); hist.append(dict(stage=s, it=it, J_dB=10*np.log10(J), wall_err_mm=(1e3*(th - TH_TRUE)).tolist()))
            if it % 20 == 0 or it == args.iters_per - 1:
                log(f"seed {seed} stage {s} {used} it {it:3d} J {10*np.log10(J):7.2f} dB | walls err mm {np.round(1e3*(th - TH_TRUE), 1)} | beta "
                    + " ".join(f"{bb[0]:.3f}{bb[1]:+.3f}j" for bb in betas.detach().numpy()) + f" ({time.time()-t0:.0f}s)")
        th = theta.detach().numpy(); be = betas.detach().numpy()
        # full-band residual at the end of this stage (comparable across stages)
        Jall = np.nan if diverged else forward_backward(phi, cfgs, mics, p_obs, beta_fn=beta_fn)[0]
        stage_out.append(dict(stage=s, freqs=used, J_band_dB=hist[-1]["J_dB"], J_all_dB=10*np.log10(Jall), diverged=diverged, **summ(th, be)))
        if diverged: break
        log(f"seed {seed} stage {s} END: wall rms {stage_out[-1]['wall_rms_mm']:.1f} mm, |beta err| {np.round(stage_out[-1]['beta_err'], 3)}, J(all) {10*np.log10(Jall):.1f} dB")
    th = theta.detach().numpy(); be = betas.detach().numpy()
    R_est = est_room(th, be); R_tape = make_rect(amp=0.0, objs=False, betas=False); R_start = est_room(th0, b0)
    rec = {name: ([np.nan]*len(cfgs) if (name == "est" and diverged) else [recon_nmse(R, ctx, mics, po) for ctx, po in zip(ctxs, p_obs)]) for name, R in (("est", R_est), ("start", R_start), ("tape", R_tape), ("true", T))}
    run = dict(seed=seed, diverged=diverged, theta0=th0.tolist(), theta=th.tolist(), beta_true=B_TRUE.tolist(), **summ(th, be), stages=stage_out, hist=hist, recon_dB=rec, t_s=time.time() - t0)
    res["runs"].append(run); JF.write_text(json.dumps(res, indent=1) + "\n")
    log(f"seed {seed} DONE: wall err mm {np.round(run['wall_err_mm'], 1)} (start {np.round(1e3*(th0 - TH_TRUE), 0)}), |beta err| {np.round(run['beta_err'], 3)}; "
        f"recon dB per f: est {np.round(rec['est'], 1)} start {np.round(rec['start'], 1)} tape {np.round(rec['tape'], 1)} true {np.round(rec['true'], 1)}")
log("STAGED DONE")

# Chapter 5, first identification experiment: truth = realistic rectangle (wobble +-1 cm, per-wall beta, with/without objects);
# model = clean rectangle (x0, y0, x1, y1) + one complex admittance per wall, fitted jointly by the adjoint gradient
# (lib/diffesm.py with Robin walls) from M microphones at several frequencies.  Start = tape-measure dims with +-3 cm
# per-wall error and a uniform guess beta = 0.03.  Reports wall errors (mm), beta errors, and the closed-loop reconstruction
# NMSE of the estimated room (LOO protocol) vs the true room and the tape-measure model.
# Run: python experiments/06_identification/5-1_rect_walls/run_ident_rect.py --objs 0 --seeds 3
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, forward_backward, rect_robin_model, phaseless_targets
from fem_cache import get_fem_room
from scene import scene_cfgs
from evalgeo import Context
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET, _wobbled_polygon, _make
from tol_model import Model
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--objs", type=int, default=0); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--M", type=int, default=10)
ap.add_argument("--freqs", nargs="+", type=float, default=[200, 300, 500, 700, 1000]); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--iters", type=int, default=150); ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01)
ap.add_argument("--start_err", type=float, default=0.03); ap.add_argument("--tag", default="")
ap.add_argument("--loss", default="complex", choices=["complex", "mag"], help="mag = phase-less: fit |p| only (Gerchberg-Saxton phase re-assignment each step)")
ap.add_argument("--gs", type=int, default=2, help="inner phase re-assignment solves per step (mag loss)")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"ident_rect_obj{args.objs}{args.tag}.json"
T = make_rect(objs=bool(args.objs)); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in args.freqs]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ctxs = [Context(sdf_t, geo_t, c, fem) for c, fem in zip(cfgs, fems)]
log(f"truth {T['name']} objs={args.objs}, freqs {args.freqs}, FEM ready")

def est_room(theta, betas):
    """room dict of the estimated clean rectangle with the estimated admittances (for the closed-loop reconstruction)"""
    x0, y0, x1, y1 = theta; V = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    out, wid = _wobbled_polygon(V, np.random.default_rng(0), 0.0)
    return _make("est_rect", "推定", out, wid, [complex(*bb) for bb in betas], [], tuple(src[0]), "", "")

def recon_nmse(R, ctx, mics, p_obs):
    m = Model(R, ctx.cfg, ctx.pin); x, w = m.solve_loo(mics, p_obs); return float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask]))

res = json.loads(JF.read_text()) if JF.exists() else dict(args=vars(args), runs=[])
done = {r["seed"] for r in res["runs"]}
for seed in range(args.seeds):
    if seed in done: continue
    rng = np.random.default_rng(1000*seed + args.M)
    mics = geo_t.sample_interior(args.M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
    p_obs = []
    for cfg, fem in zip(cfgs, fems):
        p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-args.snr/20)
        p_obs.append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M)))
    # start: tape-measure dims with per-wall error, uniform beta guess
    th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 4)*rng.uniform(0.5, 1.0, 4); b0 = np.tile([0.03, 0.0], (4, 1))
    theta = torch.tensor(th0, requires_grad=True); betas = torch.tensor(b0, requires_grad=True)
    phi_fn, beta_fn, params = rect_robin_model(theta, betas); phi = TorchPhi(phi_fn, params, T["bbox"])
    opt = torch.optim.Adam([dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b)])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.iters//3), gamma=0.3)
    hist = []; t0 = time.time(); phases = [np.angle(b.G(mics, src, c.k)[:, 0]) for c in cfgs]     # mag loss: start from the direct-field phase
    for it in range(args.iters):
        if args.loss == "mag":
            geoms = [phi.geometry(c) for c in cfgs]; targets = []
            for i, (c, g) in enumerate(zip(cfgs, geoms)):
                t, phases[i] = phaseless_targets(c, mics, np.abs(p_obs[i]), g, beta_fn(g["col"]).detach().numpy(), phases[i], iters=args.gs); targets.append(t)
            J, Js, grads, _ = forward_backward(phi, cfgs, mics, targets, geoms=geoms, beta_fn=beta_fn)
        else:
            J, Js, grads, _ = forward_backward(phi, cfgs, mics, p_obs, beta_fn=beta_fn)
        for p, g in zip(params, grads): p.grad = g
        opt.step(); sched.step()
        with torch.no_grad(): betas[:, 0].clamp_(min=0.0)                                  # passive walls
        th = theta.detach().numpy(); hist.append(dict(it=it, J_dB=10*np.log10(J), wall_err_mm=(1e3*np.abs(th - TH_TRUE)).tolist()))
        if it % 10 == 0 or it == args.iters - 1:
            log(f"seed {seed} it {it:3d} J {10*np.log10(J):7.2f} dB | walls err mm {np.round(1e3*(th - TH_TRUE), 1)} | beta " + " ".join(f"{bb[0]:.3f}{bb[1]:+.3f}j" for bb in betas.detach().numpy()) + f" ({time.time()-t0:.0f}s)")
    th = theta.detach().numpy(); be = betas.detach().numpy()
    # closed loop: reconstruction with the estimated room vs true room vs tape-measure model (true dims, rigid, flat)
    R_est = est_room(th, be); R_tape = make_rect(amp=0.0, objs=False, betas=False); R_start = est_room(th0, b0)
    rec = {}
    for name, R in (("est", R_est), ("start", R_start), ("tape", R_tape), ("true", T)):
        rec[name] = [recon_nmse(R, ctx, mics, po) for ctx, po in zip(ctxs, p_obs)]
    run = dict(seed=seed, loss=args.loss, theta0=th0.tolist(), theta=th.tolist(), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), betas=be.tolist(), beta_true=B_TRUE.tolist(),
               beta_err=np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])).tolist(), J_final_dB=hist[-1]["J_dB"], hist=hist, recon_dB=rec, t_s=time.time() - t0)
    res["runs"].append(run); JF.write_text(json.dumps(res, indent=1) + "\n")
    log(f"seed {seed} DONE: wall err mm {np.round(run['wall_err_mm'], 1)} (start {np.round(1e3*(th0 - TH_TRUE), 0)}), |beta err| {np.round(run['beta_err'], 3)}; recon dB per f: est {np.round(rec['est'], 1)} start {np.round(rec['start'], 1)} tape {np.round(rec['tape'], 1)} true {np.round(rec['true'], 1)}")
log("IDENT DONE")

# Chapter 5: joint identification with objects, initialised by a LOW-FREQUENCY GRID SEARCH of the data misfit
# (one object at a time, 200 + 300 Hz, walls at the tape-measure start, beta uniform), then the 3-phase gradient
# optimisation of run_ident_rect_objs.py.  Same observations (seeds) as that run so results are comparable.
# Run: python experiments/06_identification/5-3_grid_init/run_ident_rect_objs_grid.py --seeds 3
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, forward_backward, rect_scene_model
from fem_cache import get_fem_room
from scene import scene_cfgs
from evalgeo import Context
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET, _wobbled_polygon, _make
from tol_model import Model
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--M", type=int, default=10)
ap.add_argument("--freqs", nargs="+", type=float, default=[200, 300, 500, 700, 1000]); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--iters", type=int, default=150); ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_obj", type=float, default=0.01)
ap.add_argument("--start_err", type=float, default=0.03); ap.add_argument("--grid_h", type=float, default=0.4); ap.add_argument("--grid_margin", type=float, default=0.6); ap.add_argument("--tag", default="")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"ident_rect_objs_grid{args.tag}.json"
T = make_rect(objs=True); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
D_TRUE = np.array(T["objs"][0][1], float); R_TRUE = np.array(T["objs"][1][1], float)
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in args.freqs]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ctxs = [Context(sdf_t, geo_t, c, fem) for c, fem in zip(cfgs, fems)]
LOW = [i for i, f in enumerate(args.freqs) if f <= 300]
log(f"truth {T['name']} with objects, freqs {args.freqs}, FEM ready")

def room_from(theta, betas, disc, rbox, label="推定"):
    x0, y0, x1, y1 = theta; V = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]; out, wid = _wobbled_polygon(V, np.random.default_rng(0), 0.0)
    return _make("est_rect_objs", label, out, wid, [complex(*bb) for bb in betas], [["disc", list(map(float, disc))], ["rbox", list(map(float, rbox))]], tuple(src[0]), "", "")
def recon_nmse(R, ctx, mics, p_obs):
    m = Model(R, ctx.cfg, ctx.pin); x, w = m.solve_loo(mics, p_obs); return float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask]))
def J_of(theta_np, b_np, objs_np, mics, p_obs, idx):
    """data misfit (dB) of a fixed scene at the frequencies idx; objs_np = list of (kind, array)"""
    theta = torch.tensor(theta_np); betas = torch.tensor(b_np); objs = [(k, torch.tensor(np.asarray(v, float))) for k, v in objs_np]
    phi_fn, beta_fn, params = rect_scene_model(theta, betas, objs); phi = TorchPhi(phi_fn, params, T["bbox"])
    try: J, *_ = forward_backward(phi, [cfgs[i] for i in idx], mics, [p_obs[i] for i in idx], want_grad=False, beta_fn=beta_fn); return 10*np.log10(J)
    except Exception: return np.nan
def grid_search(theta_np, b_np, fixed, kind, size, mics, p_obs):
    """J map over object centres on a grid (walls at theta_np, other objects `fixed`); returns (best centre, map dict)"""
    x0, y0, x1, y1 = theta_np; xs = np.arange(x0 + args.grid_margin, x1 - args.grid_margin + 1e-9, args.grid_h); ys = np.arange(y0 + args.grid_margin, y1 - args.grid_margin + 1e-9, args.grid_h)
    Jm = np.full((len(ys), len(xs)), np.nan)
    for iy, yy in enumerate(ys):
        for ix, xx in enumerate(xs):
            c = np.array([xx, yy]);
            if np.linalg.norm(c - src[0]) < 0.6 or any(np.linalg.norm(c - np.asarray(v[:2])) < 0.6 for _, v in fixed): continue
            Jm[iy, ix] = J_of(theta_np, b_np, fixed + [(kind, np.concatenate([c, size]))], mics, p_obs, LOW)
    iy, ix = np.unravel_index(np.nanargmin(Jm), Jm.shape)
    return np.array([xs[ix], ys[iy]]), dict(xs=xs.tolist(), ys=ys.tolist(), J=Jm.tolist())

res = json.loads(JF.read_text()) if JF.exists() else dict(args=vars(args), runs=[]); done = {r["seed"] for r in res["runs"]}
for seed in range(args.seeds):
    if seed in done: continue
    rng = np.random.default_rng(1000*seed + args.M)
    mics = geo_t.sample_interior(args.M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
    p_obs = []
    for cfg, fem in zip(cfgs, fems):
        p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-args.snr/20)
        p_obs.append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M)))
    th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 4)*rng.uniform(0.5, 1.0, 4); b0 = np.tile([0.03, 0.0], (4, 1))
    # ---- grid initialisation: no objects -> disc -> box (sizes nominal: r 0.25, box 0.30 x 0.30)
    t0 = time.time(); J_none = J_of(th0, b0, [], mics, p_obs, LOW)
    c_disc, map_disc = grid_search(th0, b0, [], "disc", [0.25], mics, p_obs); J_disc = np.nanmin(map_disc["J"])
    c_box, map_box = grid_search(th0, b0, [("disc", np.concatenate([c_disc, [0.25]]))], "rbox", [0.30, 0.30], mics, p_obs); J_box = np.nanmin(map_box["J"])
    d0 = np.concatenate([c_disc, [0.25]]); rb0 = np.concatenate([c_box, [0.30, 0.30]])
    log(f"seed {seed} grid init ({time.time()-t0:.0f}s): J none {J_none:.1f} -> disc {J_disc:.1f} -> box {J_box:.1f} dB | disc start {np.round(c_disc, 2)} (true {D_TRUE[:2]}, err {1e3*np.linalg.norm(c_disc - D_TRUE[:2]):.0f} mm) | box start {np.round(c_box, 2)} (true {R_TRUE[:2]}, err {1e3*np.linalg.norm(c_box - R_TRUE[:2]):.0f} mm)")
    # ---- 3-phase gradient optimisation from the grid starts
    theta = torch.tensor(th0, requires_grad=True); betas = torch.tensor(b0, requires_grad=True); disc = torch.tensor(d0, requires_grad=True); rbox = torch.tensor(rb0, requires_grad=True)
    phi_fn, beta_fn, params = rect_scene_model(theta, betas, [("disc", disc), ("rbox", rbox)]); phi = TorchPhi(phi_fn, params, T["bbox"])
    opt = torch.optim.Adam([dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b), dict(params=[disc, rbox], lr=args.lr_obj)])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.iters//3), gamma=0.3); hist = []; t0 = time.time(); diverged = False; n3 = args.iters//3
    for it in range(args.iters):
        ph = 1 if it < n3 else (2 if it < 2*n3 else 3); idx = LOW if ph == 1 else list(range(len(cfgs)))
        try: J, Js, grads, _ = forward_backward(phi, [cfgs[i] for i in idx], mics, [p_obs[i] for i in idx], beta_fn=beta_fn)
        except Exception as ex: log(f"seed {seed} it {it}: geometry degenerate ({ex!r}) -> stop"); diverged = True; break
        if ph == 1: grads[0] = torch.zeros_like(grads[0]); grads[1] = torch.zeros_like(grads[1]); grads[2][2] = 0.0; grads[3][2:] = 0.0
        if ph == 2: grads[0] = torch.zeros_like(grads[0])
        for p, g in zip(params, grads): p.grad = g
        opt.step(); sched.step()
        with torch.no_grad(): betas[:, 0].clamp_(min=0.0); disc[2].clamp_(min=0.08); rbox[2:].clamp_(min=0.08)
        th, dn, rn = theta.detach().numpy(), disc.detach().numpy(), rbox.detach().numpy()
        hist.append(dict(it=it, J_dB=10*np.log10(J), wall_err_mm=(1e3*np.abs(th - TH_TRUE)).tolist(), disc_c_mm=1e3*float(np.linalg.norm(dn[:2] - D_TRUE[:2])), disc_r_mm=1e3*float(dn[2] - D_TRUE[2]),
                         rbox_c_mm=1e3*float(np.linalg.norm(rn[:2] - R_TRUE[:2])), rbox_hw_mm=(1e3*(rn[2:] - R_TRUE[2:])).tolist()))
        if it % 25 == 0 or it == args.iters - 1:
            h = hist[-1]; log(f"seed {seed} it {it:3d} (ph{ph}) J {h['J_dB']:7.2f} dB | walls mm {np.round(1e3*(th - TH_TRUE), 1)} | disc c {h['disc_c_mm']:5.0f} mm r {h['disc_r_mm']:+4.0f} | box c {h['rbox_c_mm']:5.0f} mm hw {np.round(h['rbox_hw_mm'], 0)} ({time.time()-t0:.0f}s)")
    th, be, dn, rn = theta.detach().numpy(), betas.detach().numpy(), disc.detach().numpy(), rbox.detach().numpy(); rec = {}
    for name, R in (("est", room_from(th, be, dn, rn)), ("start", room_from(th0, b0, d0, rb0)), ("flat_trueobj", make_rect(amp=0.0, objs=True)), ("tape", make_rect(amp=0.0, objs=False, betas=False)), ("true", T)):
        try: rec[name] = [recon_nmse(R, ctx, mics, po) for ctx, po in zip(ctxs, p_obs)]
        except Exception as ex: rec[name] = None; log(f"recon {name} failed: {ex!r}")
    run = dict(seed=seed, theta0=th0.tolist(), theta=th.tolist(), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), betas=be.tolist(), beta_true=B_TRUE.tolist(),
               beta_err=np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])).tolist(), disc0=d0.tolist(), disc=dn.tolist(), rbox0=rb0.tolist(), rbox=rn.tolist(),
               disc_true=D_TRUE.tolist(), rbox_true=R_TRUE.tolist(), grid=dict(J_none=J_none, disc=map_disc, box=map_box), J_final_dB=hist[-1]["J_dB"], hist=hist, recon_dB=rec, t_s=time.time() - t0, diverged=diverged)
    res["runs"].append(run); JF.write_text(json.dumps(res, indent=1) + "\n")
    h = hist[-1]; log(f"seed {seed} DONE: walls mm {np.round(run['wall_err_mm'], 1)} | disc centre {h['disc_c_mm']:.0f} mm r {h['disc_r_mm']:+.0f} | box centre {h['rbox_c_mm']:.0f} mm hw {np.round(h['rbox_hw_mm'], 0)} | |beta err| {np.round(run['beta_err'], 3)}\n        recon dB: " + "  ".join(f"{k} {np.round(v, 1) if v else None}" for k, v in rec.items()))
log("IDENT OBJS GRID DONE")

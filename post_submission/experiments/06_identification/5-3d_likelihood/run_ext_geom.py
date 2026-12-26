# 5-3 (d): an externally measured shape used AS IS (no identification) versus the shape refined with the microphones.
# Question: how accurate must an external measurement of the walls (tape measure, LiDAR, drawing) be so that using it as is
# gives a better sound-field reconstruction than the shape identified from the microphones alone?
# Truth, microphones and noise are those of run_ident_lik.py (seed -> rng(1000*seed+M)): rectangle 5 x 4 m, walls with the +-1 cm
# wobble, no objects, per-wall admittance.  The external shape is a rectangle whose four walls are off by eps x (0.5 ... 1.0),
# random sign: exactly the start value that run_ident_lik.py --start_err eps draws for the same seed, so "as is" here and
# "refined" there start from the same room.  Reconstruction as in run_ident_lik.py (tol_model.Model, leave-one-out weight).
# Wall admittance of the external shape (an external measurement gives the geometry, not the admittance):
#   guess : 0.03 on every wall (the start value of the identification)      rigid : 0      true : the true values (best case)
# Run: python experiments/06_identification/5-3d_likelihood/run_ext_geom.py --M 10
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, time, argparse, dataclasses
from pathlib import Path
import numpy as np
import method_b_esm as b
from fem_cache import get_fem_room
from scene import scene_cfgs
from evalgeo import Context
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET, _wobbled_polygon, _make
from tol_model import Model
ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, default=10); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--eps", default="0,0.001,0.003,0.01,0.03,0.1", help="error of the external shape [m] (each wall 0.5-1.0 x the value, random sign)")
ap.add_argument("--start_keep", type=float, default=0.1); ap.add_argument("--tag", default="")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/f"ext_geom_asis_M{args.M}{args.tag}.json"
EVAL = [100.0, 200.0, 300.0, 500.0, 700.0, 1000.0]; EPS = [float(x) for x in args.eps.split(",")]
T = make_rect(seed=0, objs=False); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"]); TW = make_rect(objs=False); geo_mic = SDFGeometryProj(TW["sdf"](), TW["bbox"]); src = np.array([T["src"]])
TH_TRUE = np.array([0, 0, 5, 4], float); B_TRUE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
cfgs = [dataclasses.replace(scene_cfgs([f], M=args.M, src=T["src"])[0], snr_db=args.snr, known_strength=False) for f in EVAL]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]; ctxs = [Context(sdf_t, geo_t, c, fm) for c, fm in zip(cfgs, fems)]
log(f"truth {T['name']}, M {args.M}, eps {EPS}, FEM ready")

def rect_room(theta, betas):
    x0, y0, x1, y1 = theta; out, wid = _wobbled_polygon([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.random.default_rng(0), 0.0)
    return _make("est_rect", "外部形状", out, wid, [complex(*bb) for bb in betas], [], tuple(src[0]), "", "")
def recon(R, mics, p_obs):
    out = []
    for ctx, y in zip(ctxs, p_obs):
        m = Model(R, ctx.cfg, ctx.pin); x, w = m.solve_loo(mics, y); out.append(float(b.nmse_db(m.field_at_pin(x)[ctx.mask], ctx.p_gt[ctx.mask])))
    return out
BETAS = dict(guess=np.tile([0.03, 0.0], (4, 1)), rigid=np.zeros((4, 2)), true=B_TRUE)

res = json.loads(JF.read_text()) if JF.exists() else dict(args=vars(args), eval_freqs=EVAL, runs=[])
done = {(r["seed"], r["eps"]) for r in res["runs"]}
for seed in range(args.seeds):
    rng = np.random.default_rng(1000*seed + args.M)
    mics = geo_mic.sample_interior(args.M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
    p_obs = []
    for cfg, fem in zip(cfgs, fems):                                        # same noise draws as run_ident_lik.py
        p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-args.snr/20)
        p_obs.append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M)))
    pat = rng.choice([-1, 1], 4)*rng.uniform(0.5, 1.0, 4)                   # same draw as the start value of run_ident_lik.py
    ref = None
    for eps in EPS:
        if (seed, eps) in done: continue
        th = TH_TRUE + eps*pat; P = np.vstack([mics, src]); thc = th.copy()
        thc[:2] = np.minimum(thc[:2], P.min(0) - args.start_keep); thc[2:] = np.maximum(thc[2:], P.max(0) + args.start_keep)
        clipped = bool(np.any(thc != th)); th = thc
        if ref is None: ref = dict(exact=recon(T, mics, p_obs))             # true walls (with the wobble) and true admittance
        rec = {name: recon(rect_room(th, be), mics, p_obs) for name, be in BETAS.items()}
        run = dict(seed=seed, eps=eps, theta=th.tolist(), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), clipped=clipped, recon_dB=rec, exact_dB=ref["exact"])
        res["runs"].append(run); JF.write_text(json.dumps(res, indent=1) + "\n")
        log(f"seed {seed} eps {1e3*eps:5.0f} mm (rms {run['wall_rms_mm']:5.1f} mm{', clipped' if clipped else ''}): mean dB guess {np.mean(rec['guess']):6.1f} rigid {np.mean(rec['rigid']):6.1f} true-beta {np.mean(rec['true']):6.1f} | exact {np.mean(ref['exact']):6.1f}"
            f" | 1 kHz guess {rec['guess'][-1]:6.1f} exact {ref['exact'][-1]:6.1f}")
log("EXT GEOM DONE")

# F1 step 4 (+ the frequency sweep of step 5): object-adaptive discretisation derived FROM THE SDF ITSELF
# (autodelta.auto_discretisation) vs the manual parametric rule (scene.Scene.geometry, knows which loop is a
# disc / box) vs the room-level rule (one delta for everything).  True SDF at 100-1000 Hz, and the three
# usable F1 nets with the automatic rule at the same frequencies.
# Run: python experiments/01_neural_sdf_forward/5_F1_mixed_scene/run_f1_step4.py [--freqs 100 300 500 700 1000] [--seeds 3]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import torch
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room
from corner_basis import solve_esm_aug
from neural_sdf import SDFNet, NeuralSDF
from hybrid_sdf import HybridSDF
from evalgeo import Context
from autodelta import auto_discretisation
from scene import TRUE, SRC, NAME, scene_sdf, scene_bbox, true_room_dict, scene_cfgs, Scene
sys.argv, argv = [sys.argv[0]], sys.argv; import run_f1_scene_defs as D; sys.argv = argv

ap = argparse.ArgumentParser()
ap.add_argument("--freqs", nargs="+", type=float, default=[100, 300, 500, 700, 1000]); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--nets", nargs="+", default=["igr_w128_pe0", "igr_w256_pe0", "hybrid_w128_pe4"]); ap.add_argument("--tag", default="")
args = ap.parse_args()
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
RD = true_room_dict(); sdf_true = scene_sdf(TRUE); bbox = scene_bbox(TRUE); geo_true = SDFGeometryProj(sdf_true, bbox); scn = Scene(TRUE)
x0, y0, x1, y1 = bbox; lo = np.array([x0 - 0.5, y0 - 0.5]); hi = np.array([x1 + 0.5, y1 + 0.5]); center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)

def load(v):
    kind, w, pe = v.split("_"); width = int(w[1:]); pe = int(pe[2:])
    net = SDFNet(width, 4, pe=pe) if kind == "igr" else HybridSDF(D.csg_scene_torch(), D.ROOM_CORNERS, center, scale, r0=0.15, width=width, gate=True, pe=pe)
    net.load_state_dict(torch.load(HERE/f"net_f1_{v}.pt")); net.double().eval(); ns = NeuralSDF(net, center, scale)
    return SDFGeometryProj(ns.sdf, bbox, grad_fn=ns.grad)

def solve_eval(ctx, Z, col, n, seeds):
    cfg = ctx.cfg; cfg_bvp = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
    est, _, _, _ = solve_esm_aug(cfg_bvp, np.zeros((0, 2)), np.zeros(0), Z, col, n, None)
    bvp = float(b.nmse_db(est(ctx.pin, with_direct=False), ctx.p_refl_gt)); tots = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        mics = geo_true.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=ctx.src[0], avoid_r=cfg.mic_margin)
        p_mic = cfg.beta_true*b.G(mics, ctx.src, cfg.k)[:, 0] + ctx.fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
        p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
        e, _, _, _ = solve_esm_aug(cfg, mics, p_obs, Z, col, n, None); tots.append(float(b.nmse_db(e(ctx.pin)[ctx.mask], ctx.p_gt[ctx.mask])))
    return dict(B=len(Z), Nc=len(col), bvp_refl_dB=bvp, est_total_dB=tots, est_median_dB=float(np.median(tots)))

def room_level(geo, cfg):
    lam = cfg.wavelength; Z, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam); col, n = geo.level_set(0.0, cfg.col_spacing_frac*lam); return Z, col, n

rows = {}; inr = {}
geos = {"true": geo_true}; geos.update({v: load(v) for v in args.nets})
for f in args.freqs:
    cfg = scene_cfgs([f], M=10, src=SRC)[0]; fem = get_fem_room(NAME + "v2", RD, cfg.k); ctx = Context(sdf_true, geo_true, cfg, fem); lam = cfg.wavelength
    log(f"== {f:.0f} Hz  lambda {lam:.3f} m  room delta {min(0.1*lam, 0.10)*100:.1f} cm")
    for name, geo in geos.items():
        rows.setdefault(name, {}); r = {}
        t0 = time.time(); loops = geo.oriented_loops(0.0)
        if name == "true":
            g = scn.geometry(TRUE, cfg); r["manual"] = dict(solve_eval(ctx, g["Z"], g["col"], g["n"], args.seeds), t_s=time.time() - t0); t0 = time.time()
        Z, col, n = room_level(geo, cfg); r["room"] = dict(solve_eval(ctx, Z, col, n, args.seeds), t_s=time.time() - t0); t0 = time.time()
        g = auto_discretisation(geo, lam, loops=loops); r["auto"] = dict(solve_eval(ctx, g["Z"], g["col"], g["n"], args.seeds), t_s=time.time() - t0, loops=g["loops"], n_loops=len(loops))
        if f == args.freqs[0]: inr[name] = g["inradius"]
        rows[name][f"{f:.0f}"] = r
        s = "  ".join(f"{k}: B {v['B']} Nc {v['Nc']} BVP {v['bvp_refl_dB']:6.1f} est {v['est_median_dB']:6.1f} ({v['t_s']:.0f}s)" for k, v in r.items())
        dl = " ".join(f"{e['delta']*100:.1f}" for e in g["loops"]); log(f"  {name:16s} loops {len(loops)} delta[cm] {dl} | {s}")
    (HERE/f"f1_step4{args.tag}.json").write_text(json.dumps(dict(rows=rows, args=vars(args)), indent=1) + "\n")
np.savez(HERE/f"f1_step4_inradius{args.tag}.npz", **{f"{k}_{i}_{w}": a for k, st in inr.items() for i, (p, r) in enumerate(st) for w, a in (("pts", p), ("r", r))})
log("STEP4 DONE")

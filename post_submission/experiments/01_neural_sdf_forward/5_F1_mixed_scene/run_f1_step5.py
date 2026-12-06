# F1 step 5: amplification law "geometry error -> forward-solve error" vs frequency, with the automatic
# discretisation of step 4.  Two families of controlled perturbations of the TRUE SDF:
#   net   : phi_a = phi_true + a (phi_net - phi_true), a in ALPHAS   (the real error pattern of the pure-IGR net, scaled)
#   noise : phi_e = phi_true + eps * eta(x), eta = random Fourier field with correlation length ell, eps set so that
#           the zero-set RMS displacement equals a target (0.1 / 0.3 / 1 / 3 mm), 2 seeds
# Output f1_step5.json: zero-set RMS/max, BVP, estimation (M = 10) per perturbation and frequency.
# Run: python experiments/01_neural_sdf_forward/5_F1_mixed_scene/run_f1_step5.py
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
from evalgeo import Context
from autodelta import auto_discretisation
from scene import TRUE, SRC, NAME, scene_sdf, scene_bbox, true_room_dict, scene_cfgs

ap = argparse.ArgumentParser()
ap.add_argument("--freqs", nargs="+", type=float, default=[100, 300, 500, 700, 1000]); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0, 4.0]); ap.add_argument("--targets_mm", nargs="+", type=float, default=[0.1, 0.3, 1.0, 3.0])
ap.add_argument("--ells", nargs="+", type=float, default=[0.05, 0.20]); ap.add_argument("--nseeds", type=int, default=2); ap.add_argument("--net", default="igr_w128_pe0"); ap.add_argument("--tag", default="")
args = ap.parse_args()
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
RD = true_room_dict(); sdf_true = scene_sdf(TRUE); bbox = scene_bbox(TRUE); geo_true = SDFGeometryProj(sdf_true, bbox)
x0, y0, x1, y1 = bbox; lo = np.array([x0 - 0.5, y0 - 0.5]); hi = np.array([x1 + 0.5, y1 + 0.5]); center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
net = SDFNet(128, 4, pe=0); net.load_state_dict(torch.load(HERE/f"net_f1_{args.net}.pt")); net.double().eval(); sdf_net = NeuralSDF(net, center, scale).sdf
S0, _ = geo_true.level_set(0.0, 0.01)                       # reference surface points for RMS normalisation
CTX = {}
def ctx_for(f):
    if f not in CTX:
        cfg = scene_cfgs([f], M=10, src=SRC)[0]; CTX[f] = Context(sdf_true, geo_true, cfg, get_fem_room(NAME + "v2", RD, cfg.k))
    return CTX[f]

def evaluate(sdf, tag):
    geo = SDFGeometryProj(sdf, bbox); loops = geo.oriented_loops(0.0); col0, _ = geo.level_set(0.0, 0.03); dz = np.abs(sdf_true(col0))
    out = dict(tag=tag, n_loops=len(loops), zero_rms_mm=1e3*float(np.sqrt(np.mean(dz**2))), zero_max_mm=1e3*float(dz.max()), freqs={})
    for f in args.freqs:
        ctx = ctx_for(f); cfg = ctx.cfg; g = auto_discretisation(geo, cfg.wavelength, loops=loops); Z, col, n = g["Z"], g["col"], g["n"]
        cfg_bvp = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
        est, _, _, _ = solve_esm_aug(cfg_bvp, np.zeros((0, 2)), np.zeros(0), Z, col, n, None)
        bvp = float(b.nmse_db(est(ctx.pin, with_direct=False), ctx.p_refl_gt)); tots = []
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            mics = geo_true.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=ctx.src[0], avoid_r=cfg.mic_margin)
            p_mic = cfg.beta_true*b.G(mics, ctx.src, cfg.k)[:, 0] + ctx.fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
            p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
            e, _, _, _ = solve_esm_aug(cfg, mics, p_obs, Z, col, n, None); tots.append(float(b.nmse_db(e(ctx.pin)[ctx.mask], ctx.p_gt[ctx.mask])))
        out["freqs"][f"{f:.0f}"] = dict(B=len(Z), bvp_refl_dB=bvp, est_median_dB=float(np.median(tots)), est_total_dB=tots)
    log(f"  {tag:28s} loops {len(loops)}  zero {out['zero_rms_mm']:.3f}/{out['zero_max_mm']:.2f} mm  BVP " + " ".join(f"{out['freqs'][k]['bvp_refl_dB']:6.1f}" for k in out["freqs"]) + "  est " + " ".join(f"{out['freqs'][k]['est_median_dB']:6.1f}" for k in out["freqs"]))
    return out

rows = {"true": evaluate(sdf_true, "true"), "net": evaluate(sdf_net, f"net {args.net}")}
JF = HERE/f"f1_step5{args.tag}.json"; save = lambda: JF.write_text(json.dumps(dict(rows=rows, args=vars(args)), indent=1) + "\n")
for a in args.alphas:
    rows[f"net_a{a}"] = evaluate(lambda q, a=a: sdf_true(q) + a*(sdf_net(q) - sdf_true(q)), f"net error x {a}"); rows[f"net_a{a}"]["alpha"] = a; save()
def field(ell, seed, K=40):
    rng = np.random.default_rng(seed); th = rng.uniform(0, 2*np.pi, K); kv = (2*np.pi/ell)*np.stack([np.cos(th), np.sin(th)], 1); ph = rng.uniform(0, 2*np.pi, K); amp = rng.standard_normal(K)
    eta = lambda q: np.cos(np.atleast_2d(q) @ kv.T + ph) @ amp
    s = np.sqrt(np.mean(eta(S0)**2)); return lambda q: eta(q)/s
for ell in args.ells:
    for seed in range(args.nseeds):
        eta = field(ell, seed)
        for tmm in args.targets_mm:
            eps = tmm*1e-3; key = f"noise_l{ell}_s{seed}_t{tmm}"
            rows[key] = evaluate(lambda q, eps=eps, eta=eta: sdf_true(q) + eps*eta(q), f"noise ell {ell*100:.0f} cm seed {seed} {tmm} mm"); rows[key].update(ell=ell, seed=seed, target_mm=tmm); save()
log("STEP5 DONE")

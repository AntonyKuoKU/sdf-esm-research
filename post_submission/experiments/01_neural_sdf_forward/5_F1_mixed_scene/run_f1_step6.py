# F1 step 6: reduce the fine-detail error of the PURE (parameter-free) neural SDF.
#   twostage  : frozen igr_w128_pe0 (coarse shape, no PE) + residual MLP with PE 4 trained on the same point cloud
#               (hyb loss: surface + normals + strong Eikonal + normal-ray band supervision limited by the local
#               inradius from the point cloud + residual prior); the base net pins the zero set so PE cannot
#               create spurious loops.
#   twostage_noband : same without the ray supervision (pure IGR loss on the residual).
#   igr_pe4_rep1    : single-stage pure IGR with PE 4 and 10x stronger repulsion (hypothesis (i) of F1 1-3).
# Each variant: per-component zero-set errors at checkpoints and, at the end, the forward sweep 100-1000 Hz
# with the automatic delta rule (step 4).
# Run: python experiments/01_neural_sdf_forward/5_F1_mixed_scene/run_f1_step6.py [--variants ...] [--iters 8000]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import torch, torch.nn as nn
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room
from corner_basis import solve_esm_aug
from neural_sdf import SDFNet, NeuralSDF, train_neural_sdf
from evalgeo import Context
from autodelta import auto_discretisation
from scene import TRUE, SRC, NAME, scene_sdf, scene_bbox, true_room_dict, obj_sdf, scene_cfgs

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["twostage", "twostage_noband", "igr_pe4_rep1"])
ap.add_argument("--iters", type=int, default=8000); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--width", type=int, default=128)
ap.add_argument("--pe", type=int, default=4); ap.add_argument("--band", type=float, default=0.10); ap.add_argument("--base", default="igr_w128_pe0")
ap.add_argument("--freqs", nargs="+", type=float, default=[100, 300, 500, 700, 1000]); ap.add_argument("--tag", default="")
args = ap.parse_args()
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
RD = true_room_dict(); sdf_true = scene_sdf(TRUE); bbox = scene_bbox(TRUE); geo_true = SDFGeometryProj(sdf_true, bbox)
x0, y0, x1, y1 = bbox; lo = np.array([x0 - 0.5, y0 - 0.5]); hi = np.array([x1 + 0.5, y1 + 0.5]); center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
xl, yb, xr, yt = TRUE["room"]; OBJS = TRUE["objs"]
def zone_obj(i): o = obj_sdf(*OBJS[i]); return lambda p: np.abs(o(p)) < 0.03
def zone_bump(p): return (np.abs(p[:, 0] - 2.0) < 0.55) & (p[:, 1] < yb + 0.20)
def zone_dent(p): return (np.abs(p[:, 0] - 3.9) < 0.50) & (p[:, 1] > yt - 0.20)
def zone_rbox_corners(p):
    cx, cy, hw, hh = OBJS[2][1]; cs = np.array([[cx + sx*hw, cy + sy*hh] for sx in (-1, 1) for sy in (-1, 1)])
    return np.linalg.norm(p[:, None] - cs[None], axis=-1).min(1) < 0.15
def zone_walls(p):
    m = np.ones(len(p), bool)
    for i in range(len(OBJS)): m &= ~zone_obj(i)(p)
    return m & ~zone_bump(p) & ~zone_dent(p)
ZONES = {"walls": zone_walls, "bump": zone_bump, "dent": zone_dent, "disc_r30": zone_obj(0), "disc_r22": zone_obj(1), "rbox": zone_obj(2), "rbox_corners": zone_rbox_corners}
CTX = {}
def ctx_for(f):
    if f not in CTX:
        cfg = scene_cfgs([f], M=10, src=SRC)[0]; CTX[f] = Context(sdf_true, geo_true, cfg, get_fem_room(NAME + "v2", RD, cfg.k))
    return CTX[f]

def geom_errors(geo):
    col, n = geo.level_set(0.0, 0.03); loops = geo.oriented_loops(0.0)
    dz = np.abs(sdf_true(col)); n_true = geo_true.normals(col); ang = np.degrees(np.arccos(np.clip(np.sum(n*n_true, 1), -1, 1)))
    zones = {zn: dict(n=int(zf(col).sum()), zero_rms_mm=1e3*float(np.sqrt(np.mean(dz[zf(col)]**2))) if zf(col).any() else None, zero_max_mm=1e3*float(dz[zf(col)].max()) if zf(col).any() else None) for zn, zf in ZONES.items()}
    return dict(n_loops=len(loops), zero_rms_mm=1e3*float(np.sqrt(np.mean(dz**2))), zero_max_mm=1e3*float(dz.max()), normal_rms_deg=float(np.sqrt(np.mean(ang**2))), zones=zones), loops

def forward(geo, loops, f, seeds):
    ctx = ctx_for(f); cfg = ctx.cfg; g = auto_discretisation(geo, cfg.wavelength, loops=loops); Z, col, n = g["Z"], g["col"], g["n"]
    cfg_bvp = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
    est, _, _, _ = solve_esm_aug(cfg_bvp, np.zeros((0, 2)), np.zeros(0), Z, col, n, None)
    bvp = float(b.nmse_db(est(ctx.pin, with_direct=False), ctx.p_refl_gt)); tots = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        mics = geo_true.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=ctx.src[0], avoid_r=cfg.mic_margin)
        p_mic = cfg.beta_true*b.G(mics, ctx.src, cfg.k)[:, 0] + ctx.fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
        p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
        e, _, _, _ = solve_esm_aug(cfg, mics, p_obs, Z, col, n, None); tots.append(float(b.nmse_db(e(ctx.pin)[ctx.mask], ctx.p_gt[ctx.mask])))
    return dict(B=len(Z), Nc=len(col), delta_cm=[e["delta"]*100 for e in g["loops"]], bvp_refl_dB=bvp, est_total_dB=tots, est_median_dB=float(np.median(tots)))

class TwoStage(nn.Module):
    """phi = phi_base (frozen, no PE) + residual MLP (PE); residual() exposed for the prior."""
    def __init__(self, base, width, pe):
        super().__init__(); self.base = base
        for p in self.base.parameters(): p.requires_grad_(False)
        self.net = SDFNet(width, 4, pe=pe)
        with torch.no_grad(): last = self.net.layers[-1]; last.weight.mul_(1e-3); last.bias.zero_()
    def residual(self, x): return self.net(x)
    def forward(self, x): return self.base(x) + self.net(x)

JF = HERE/f"f1_step6{args.tag}.json"
def save_rows(new):
    cur = json.loads(JF.read_text()) if JF.exists() else {"rows": {}}
    cur["rows"].update(new); cur["args"] = vars(args); JF.write_text(json.dumps(cur, indent=1) + "\n")
CK = sorted({c for c in (1000, 3000, 8000) if c <= args.iters} | {args.iters})
log(f"base net {args.base}; variants {args.variants}; width {args.width} pe {args.pe} band {args.band}")
for v in args.variants:
    rows = []
    def cb(nsdf, it, v=v, rows=rows):
        geo = SDFGeometryProj(nsdf.sdf, bbox, grad_fn=nsdf.grad)
        try:
            r, loops = geom_errors(geo); r["iters"] = it; rows.append(r)
            zs = "  ".join(f"{k}: {z['zero_rms_mm']:.2f}/{z['zero_max_mm']:.1f}" for k, z in r["zones"].items() if z["zero_rms_mm"] is not None)
            log(f"  {v}@{it}: loops {r['n_loops']}  zero {r['zero_rms_mm']:.3f}/{r['zero_max_mm']:.2f} mm  normal {r['normal_rms_deg']:.2f} deg  [mm: {zs}]")
        except Exception as e: log(f"  {v}@{it}: evaluation failed: {e!r}"); rows.append(dict(iters=it, error=repr(e)))
    t0 = time.time(); log(f"train {v}")
    if v.startswith("twostage"):
        base = SDFNet(128, 4, pe=0); base.load_state_dict(torch.load(HERE/f"net_f1_{args.base}.pt")); base.float()
        fac = lambda c, s: TwoStage(base, args.width, args.pe)
        if v == "twostage":
            nsdf, hist = train_neural_sdf(sdf_true, geo_true, bbox, mode="hyb", width=args.width, iters=args.iters, pe=args.pe, checkpoints=CK, callback=cb, model_factory=fac, res_w=0.01, band=args.band, rep_w=0.1, band_inradius=True, verbose=False)
        else:
            nsdf, hist = train_neural_sdf(sdf_true, geo_true, bbox, mode="igr", width=args.width, iters=args.iters, pe=args.pe, checkpoints=CK, callback=cb, model_factory=fac, res_w=0.01, rep_w=0.1, verbose=False)
    else:   # igr_pe4_rep1
        nsdf, hist = train_neural_sdf(sdf_true, geo_true, bbox, mode="igr", width=args.width, iters=args.iters, pe=args.pe, checkpoints=CK, callback=cb, rep_w=1.0, verbose=False)
    torch.save(nsdf.net.state_dict(), HERE/f"net_f1_{v}{args.tag}.pt"); train_s = time.time() - t0; log(f"  {v} trained in {train_s:.0f}s")
    geo = SDFGeometryProj(nsdf.sdf, bbox, grad_fn=nsdf.grad); loops = geo.oriented_loops(0.0); fw = {}
    if 2 <= len(loops) <= 6:
        for f in args.freqs:
            fw[f"{f:.0f}"] = forward(geo, loops, f, args.seeds); r = fw[f"{f:.0f}"]
            log(f"  {v} {f:5.0f} Hz: delta {' '.join(f'{d:.1f}' for d in r['delta_cm'])} cm  B {r['B']}  BVP {r['bvp_refl_dB']:6.1f}  est {r['est_median_dB']:6.1f} dB")
    else: log(f"  {v}: {len(loops)} loops, forward sweep skipped")
    save_rows({v: dict(checkpoints=rows, train_s=train_s, forward=fw, n_loops=len(loops))})
log("STEP6 DONE")

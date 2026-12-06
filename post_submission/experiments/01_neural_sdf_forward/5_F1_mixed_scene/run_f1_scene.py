# F1 steps 1-3: learn ONE neural SDF for the whole mixed scene (rect room + 2 discs + filleted box + bump + dent,
# scene.TRUE), no parametric knowledge, and measure the geometry error PER COMPONENT (+ loop count = spurious
# zero sets, + BVP / estimation at 500 Hz with the S-series room discretisation; the object-adaptive delta from
# the SDF itself is step 4, not here).  Variants: pure IGR (w128 pe0 / w128 pe4 / w256 pe0), hybrid (skeleton =
# exact rect + objects, residual learns bump/dent).
# Run: python experiments/01_neural_sdf_forward/5_F1_mixed_scene/run_f1_scene.py [--variants ...] [--iters 8000] [--seeds 3]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import torch
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room
from corner_basis import solve_esm_aug
from neural_sdf import train_neural_sdf
from hybrid_sdf import HybridSDF
from evalgeo import Context
from rooms_hybrid import _box_torch
from scene import TRUE, SRC, NAME, RF, scene_sdf, scene_bbox, true_room_dict, obj_sdf, scene_cfgs

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["igr_w128_pe0", "igr_w128_pe4", "igr_w256_pe0", "hybrid_w128_pe4"])
ap.add_argument("--iters", type=int, default=8000); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--rep", type=float, default=0.1)
ap.add_argument("--f", type=float, default=500.0); ap.add_argument("--tag", default=""); ap.add_argument("--band", type=float, default=0.10)
args = ap.parse_args()
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
RD = true_room_dict(); sdf_true = scene_sdf(TRUE); bbox = scene_bbox(TRUE); geo_true = SDFGeometryProj(sdf_true, bbox)
cfg = scene_cfgs([args.f], M=10, src=SRC)[0]; fem = get_fem_room(NAME + "v2", RD, cfg.k)
ctx = Context(sdf_true, geo_true, cfg, fem)
xl, yb, xr, yt = TRUE["room"]; OBJS = TRUE["objs"]
# ---- per-component zones on the collocation points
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
log(f"F1 scene: f {args.f} Hz, lambda {cfg.wavelength:.3f} m, delta {cfg.delta_frac*cfg.wavelength*100:.1f} cm, ES {cfg.es_spacing_frac*cfg.wavelength*100:.1f} cm, col {cfg.col_spacing_frac*cfg.wavelength*100:.1f} cm; FEM ndof {fem.ndof}")

def evaluate(geo, tag, seeds):
    lam = cfg.wavelength; t0 = time.time()
    Z, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam); col, n = geo.level_set(0.0, cfg.col_spacing_frac*lam)
    loops = geo.oriented_loops(0.0); t_geo = time.time() - t0
    dz = np.abs(sdf_true(col)); n_true = geo_true.normals(col); ang = np.degrees(np.arccos(np.clip(np.sum(n*n_true, 1), -1, 1)))
    zones = {}
    for zn, zf in ZONES.items():
        m = zf(col); zones[zn] = dict(n=int(m.sum()), zero_rms_mm=1e3*float(np.sqrt(np.mean(dz[m]**2))) if m.any() else None,
                                       zero_max_mm=1e3*float(dz[m].max()) if m.any() else None, normal_rms_deg=float(np.sqrt(np.mean(ang[m]**2))) if m.any() else None)
    cfg_bvp = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
    est, _, _, _ = solve_esm_aug(cfg_bvp, np.zeros((0, 2)), np.zeros(0), Z, col, n, None)
    bvp = float(b.nmse_db(est(ctx.pin, with_direct=False), ctx.p_refl_gt)); tots = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        mics = geo_true.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=ctx.src[0], avoid_r=cfg.mic_margin)
        p_mic = cfg.beta_true*b.G(mics, ctx.src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
        p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
        e, _, _, _ = solve_esm_aug(cfg, mics, p_obs, Z, col, n, None); tots.append(float(b.nmse_db(e(ctx.pin)[ctx.mask], ctx.p_gt[ctx.mask])))
    r = dict(tag=tag, B=len(Z), Nc=len(col), n_loops=len(loops), loop_len_m=[float(np.sum(np.linalg.norm(np.diff(np.vstack([L, L[:1]]), axis=0), axis=1))) for L in loops],
             zero_rms_mm=1e3*float(np.sqrt(np.mean(dz**2))), zero_max_mm=1e3*float(dz.max()), normal_rms_deg=float(np.sqrt(np.mean(ang**2))), normal_max_deg=float(ang.max()),
             zones=zones, bvp_refl_dB=bvp, est_total_dB=tots, est_median_dB=float(np.median(tots)), t_geo_s=t_geo)
    zs = "  ".join(f"{k}: {v['zero_rms_mm']:.2f}/{v['zero_max_mm']:.1f}" for k, v in zones.items() if v["zero_rms_mm"] is not None)
    log(f"  {tag:22s} loops {len(loops)}  zero {r['zero_rms_mm']:.3f}/{r['zero_max_mm']:.2f} mm  normal {r['normal_rms_deg']:.2f}/{r['normal_max_deg']:.1f} deg  BVP {bvp:6.1f}  est {r['est_median_dB']:6.1f} dB  [mm: {zs}]")
    return r

JF = HERE/f"f1_scene{args.tag}.json"
def save_rows(new):
    cur = json.loads(JF.read_text()) if JF.exists() else {"rows": {}}
    cur["rows"].update(new); cur["args"] = vars(args); JF.write_text(json.dumps(cur, indent=1) + "\n")
CK = sorted({c for c in (1000, 3000, 8000) if c <= args.iters} | {args.iters})

def csg_scene_torch():
    box = _box_torch(xr - xl, yt - yb, xl, yb); objs = []
    for k, p in OBJS:
        if k == "disc":
            c, r = torch.tensor(p[:2]), p[2]; objs.append(lambda q, c=c, r=r: (q - c.to(q.dtype)).norm(dim=-1) - r)
        else:
            cx, cy, hw, hh = p; rf = min(RF, hw, hh); c = torch.tensor([cx, cy]); hs = torch.tensor([hw - rf, hh - rf])
            def f(q, c=c, hs=hs, rf=rf):
                d = (q - c.to(q.dtype)).abs() - hs.to(q.dtype)
                return torch.clamp(d, min=0).norm(dim=-1) + torch.clamp(torch.maximum(d[..., 0], d[..., 1]), max=0) - rf
            objs.append(f)
    return lambda q: torch.maximum(box(q), -torch.stack([o(q) for o in objs], 0).min(0).values)
ROOM_CORNERS = np.array([[xl, yb], [xr, yb], [xr, yt], [xl, yt]], float)

save_rows({"true": evaluate(geo_true, "true", args.seeds)})
for v in args.variants:
    kind, w, pe = v.split("_"); width = int(w[1:]); pe = int(pe[2:]); rows = []
    def cb(nsdf, it, v=v, rows=rows):
        geo = SDFGeometryProj(nsdf.sdf, bbox, grad_fn=nsdf.grad)
        try: rows.append(dict(evaluate(geo, f"{v}@{it}", args.seeds), iters=it))
        except Exception as e: log(f"  {v}@{it}: evaluation failed: {e!r}"); rows.append(dict(tag=f"{v}@{it}", iters=it, error=repr(e)))
    t0 = time.time(); log(f"train {v} (width {width}, pe {pe}, rep {args.rep})")
    if kind == "igr":
        nsdf, hist = train_neural_sdf(sdf_true, geo_true, bbox, mode="igr", width=width, iters=args.iters, pe=pe, checkpoints=CK, callback=cb, rep_w=args.rep, verbose=False)
    else:
        fac = lambda c, s, width=width, pe=pe: HybridSDF(csg_scene_torch(), ROOM_CORNERS, c, s, r0=0.15, width=width, gate=True, pe=pe)
        nsdf, hist = train_neural_sdf(sdf_true, geo_true, bbox, mode="hyb", width=width, iters=args.iters, pe=pe, checkpoints=CK, callback=cb, model_factory=fac, res_w=0.01, band=args.band, rep_w=args.rep, verbose=False)
    torch.save(nsdf.net.state_dict(), HERE/f"net_f1_{v}{args.tag}.pt")
    save_rows({v: dict(checkpoints=rows, train_s=time.time() - t0, width=width, pe=pe, kind=kind)}); log(f"  {v} trained in {time.time()-t0:.0f}s")
log("F1 DONE")

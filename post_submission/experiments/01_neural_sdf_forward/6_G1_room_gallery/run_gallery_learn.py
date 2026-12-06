# Empty-room shape gallery, step 2: learn every room as a neural SDF from its oriented point cloud only
# (1-stage pure IGR w128 no-PE, and the F1 two-stage: frozen stage 1 + PE-4 residual with inradius-limited
# normal-ray supervision), then measure geometry (zero / normal / offset-set errors, corner rounding,
# re-entrant corner detection) and the forward problem with the fine discretisation (auto delta, spacing 0.4 delta,
# wedge bases at the corners detected FROM THE NET) at 100-1000 Hz against the true-SDF upper bound.
# Run: python experiments/01_neural_sdf_forward/6_G1_room_gallery/run_gallery_learn.py [--rooms ...] [--iters 8000] [--seeds 3]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses, traceback
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import torch, torch.nn as nn
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from geometry_sdf import detect_corners
from fem_cache import get_fem_room
from corner_basis import solve_esm_aug, corner_bases_from_sdf
from evalgeo import Context
from autodelta import auto_discretisation
from scene import scene_cfgs
from neural_sdf import train_neural_sdf, SDFNet, NeuralSDF
from rooms_gallery import GALLERY

class TwoStage(nn.Module):
    """phi = base + w(x) * residual; w = 1 within `band` of the point cloud, cosine-tapered to 0 at 2*band
    (cloud / band in normalised units). Without the window the PE-4 residual, which is only supervised
    near the walls, can grow a spurious zero loop far inside the room (seen on the cross)."""
    def __init__(self, base, width, pe, cloud=None, band=None):
        super().__init__(); self.base = base
        for p in self.base.parameters(): p.requires_grad_(False)
        self.net = SDFNet(width, 4, pe=pe)
        with torch.no_grad(): last = self.net.layers[-1]; last.weight.mul_(1e-3); last.bias.zero_()
        self.cloud = None if cloud is None else torch.as_tensor(cloud, dtype=torch.float32); self.band = band
    def window(self, x):
        if self.cloud is None: return 1.0
        d = torch.cdist(x, self.cloud.to(x.dtype)).min(dim=1).values
        return 0.5*(1 + torch.cos(np.pi*torch.clamp((d - self.band)/self.band, 0, 1)))
    def residual(self, x): return self.net(x)
    def forward(self, x): return self.base(x) + self.window(x)*self.net(x)

ap = argparse.ArgumentParser()
ap.add_argument("--rooms", nargs="+", default=["rect", "triangle", "star5_r0.5", "lroom", "circle", "hexagon", "cross", "star5_r0.6", "ellipse", "rounded_rect"])
ap.add_argument("--freqs", nargs="+", type=float, default=[100, 300, 500, 700, 1000]); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--iters", type=int, default=8000); ap.add_argument("--width", type=int, default=128); ap.add_argument("--pe", type=int, default=4); ap.add_argument("--band", type=float, default=0.10)
ap.add_argument("--variants", nargs="+", default=["igr", "twostage"]); ap.add_argument("--tag", default="")
ap.add_argument("--off_clear", type=float, default=0.02, help="repulsion only farther than this (m) from the cloud; 0 = old behaviour")
ap.add_argument("--window", type=int, default=1, help="1: window the two-stage residual to 2*band around the cloud")
args = ap.parse_args()
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
JF = HERE/f"gallery_learn{args.tag}.json"; rows = json.loads(JF.read_text())["rows"] if JF.exists() else {}
UP = json.loads((HERE/"gallery_upper.json").read_text())["rows"]

def solve_eval(ctx, geo_true, Z, col, n, extra, seeds):
    cfg = ctx.cfg; cfg_bvp = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
    est, _, _, diag = solve_esm_aug(cfg_bvp, np.zeros((0, 2)), np.zeros(0), Z, col, n, extra)
    bvp = float(b.nmse_db(est(ctx.pin, with_direct=False), ctx.p_refl_gt)); tots = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        mics = geo_true.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=ctx.src[0], avoid_r=cfg.mic_margin)
        p_mic = cfg.beta_true*b.G(mics, ctx.src, cfg.k)[:, 0] + ctx.fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
        p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
        e, _, _, _ = solve_esm_aug(cfg, mics, p_obs, Z, col, n, extra); tots.append(float(b.nmse_db(e(ctx.pin)[ctx.mask], ctx.p_gt[ctx.mask])))
    return dict(B=len(Z), Nc=len(col), n_wedge=int(diag["n_extra"]), bvp_refl_dB=bvp, est_total_dB=tots, est_median_dB=float(np.median(tots)))

def geom_metrics(geo, sdf_true, geo_true, R):
    loops = geo.oriented_loops(0.0)
    col, n = geo.level_set(0.0, 0.01); dz = np.abs(sdf_true(col)); nt = geo_true.normals(col)
    ang = np.degrees(np.arccos(np.clip(np.sum(n*nt, 1), -1, 1)))
    Z, _ = geo.level_set(0.069, 0.02); dZ = np.abs(sdf_true(Z) - 0.069)
    V = np.vstack(loops)
    conv = [(np.array(p), a) for p, a in R["corners"] if a < 180]; reen = [(np.array(p), a) for p, a in R["corners"] if a > 180]
    rnd = lambda cs: [1e3*float(np.linalg.norm(V - p, axis=1).min()) for p, a in cs]
    det = [c for c in detect_corners(geo) if c["reentrant"]]
    match = []
    for p, a in reen:
        if det:
            j = int(np.argmin([np.linalg.norm(c["pos"] - p) for c in det])); c = det[j]
            match.append(dict(pos_err_mm=1e3*float(np.linalg.norm(c["pos"] - p)), alpha_err_deg=float(np.degrees(c["alpha"]) - a)))
        else: match.append(None)
    return dict(n_loops=len(loops), zero_rms_mm=1e3*float(np.sqrt(np.mean(dz**2))), zero_max_mm=1e3*float(dz.max()),
                normal_rms_deg=float(np.sqrt(np.mean(ang**2))), normal_max_deg=float(ang.max()),
                offset_rms_mm=1e3*float(np.sqrt(np.mean(dZ**2))), offset_max_mm=1e3*float(dZ.max()),
                corner_gap_convex_mm=rnd(conv), corner_gap_reentrant_mm=rnd(reen), n_reentrant_true=len(reen), n_reentrant_detected=len(det), reentrant_match=match), loops

for rk in args.rooms:
    try:
        R = GALLERY[rk](); sdf_true = R["sdf"](); geo_true = SDFGeometryProj(sdf_true, R["bbox"]); bbox = R["bbox"]
        rows.setdefault(rk, dict(label=R["label"], corners=R["corners"], variants={}))
        log(f"==== {rk} ({R['label']})")
        nets = {}
        t0 = time.time()
        ns1, _ = train_neural_sdf(sdf_true, geo_true, bbox, mode="igr", width=args.width, iters=args.iters, pe=0, rep_w=0.1, off_clear=args.off_clear, verbose=False)
        torch.save(ns1.net.state_dict(), HERE/f"net_gal_{rk}_igr{args.tag}.pt"); nets["igr"] = (ns1, time.time() - t0); log(f"  igr trained in {time.time()-t0:.0f}s")
        if "twostage" in args.variants:
            t0 = time.time(); base = SDFNet(args.width, 4, pe=0); base.load_state_dict({k: v.float() for k, v in ns1.net.state_dict().items()}); base.float().eval()
            S_cloud, _ = geo_true.level_set(0.0, 0.02)          # same point cloud (coarser) in the normalised coordinates of train_neural_sdf
            fac = (lambda c, s: TwoStage(base, args.width, args.pe, cloud=(S_cloud - c)/s, band=args.band/s)) if args.window else (lambda c, s: TwoStage(base, args.width, args.pe))
            ns2, _ = train_neural_sdf(sdf_true, geo_true, bbox, mode="hyb", width=args.width, iters=args.iters, pe=args.pe, model_factory=fac,
                                      res_w=0.01, band=args.band, rep_w=0.1, band_inradius=True, off_clear=args.off_clear, verbose=False)
            torch.save(ns2.net.state_dict(), HERE/f"net_gal_{rk}_twostage{args.tag}.pt"); nets["twostage"] = (ns2, time.time() - t0); log(f"  twostage trained in {time.time()-t0:.0f}s")
        geos = {}
        for v, (ns, ts) in nets.items():
            ns.net.double().eval(); geo = SDFGeometryProj(ns.sdf, bbox, grad_fn=ns.grad)
            gm, loops = geom_metrics(geo, sdf_true, geo_true, R); geos[v] = (geo, loops)
            rows[rk]["variants"][v] = dict(train_s=ts, geom=gm, freqs={})
            mm = " ".join(f"{m['pos_err_mm']:.1f}mm/{m['alpha_err_deg']:+.1f}deg" if m else "miss" for m in gm["reentrant_match"])
            log(f"  {v:9s} loops {gm['n_loops']}  zero {gm['zero_rms_mm']:.3f}/{gm['zero_max_mm']:.2f} mm  normal {gm['normal_rms_deg']:.2f}/{gm['normal_max_deg']:.1f} deg  offset {gm['offset_rms_mm']:.2f}/{gm['offset_max_mm']:.1f} mm  "
                f"corner gap convex {max(gm['corner_gap_convex_mm'], default=0):.1f} reentrant {max(gm['corner_gap_reentrant_mm'], default=0):.1f} mm  reentrant det {gm['n_reentrant_detected']}/{gm['n_reentrant_true']} [{mm}]")
        for f in args.freqs:
            cfg = scene_cfgs([f], M=10, src=R["src"])[0]; lam = cfg.wavelength; fem = get_fem_room("gal_" + rk, R, cfg.k); ctx = Context(sdf_true, geo_true, cfg, fem)
            up = UP[rk]["freqs"][f"{f:.0f}"]; ub = up.get("fine+wedge", up["fine"])
            for v, (geo, loops) in geos.items():
                t0 = time.time(); g = auto_discretisation(geo, lam, loops=loops); e0 = g["loops"][0]
                Z, _ = geo.level_set(e0["delta"], 0.5*e0["es"]); col, n = geo.level_set(0.0, 0.5*e0["cs"])
                r = {}
                try: extra = corner_bases_from_sdf(geo, cfg.k, 2)
                except Exception as ex: log(f"  wedge failed: {ex!r}"); extra = None
                r["fine"] = solve_eval(ctx, geo_true, Z, col, n, None, args.seeds)
                if extra is not None: r["fine+wedge"] = solve_eval(ctx, geo_true, Z, col, n, extra, args.seeds)
                r["delta_cm"] = e0["delta"]*100; r["true_bvp"] = ub["bvp_refl_dB"]; r["true_est"] = ub["est_median_dB"]; r["t_s"] = time.time() - t0
                rows[rk]["variants"][v]["freqs"][f"{f:.0f}"] = r
                bb = r.get("fine+wedge", r["fine"])
                log(f"  {v:9s} {f:5.0f} Hz  delta {e0['delta']*100:.1f} cm  B {bb['B']}  wedge {bb['n_wedge']}  BVP {bb['bvp_refl_dB']:6.1f} (true {ub['bvp_refl_dB']:6.1f}, gap {bb['bvp_refl_dB']-ub['bvp_refl_dB']:+5.1f})  est {bb['est_median_dB']:6.1f} (true {ub['est_median_dB']:6.1f})  ({r['t_s']:.0f}s)")
            JF.write_text(json.dumps(dict(rows=rows, args=vars(args)), indent=1) + "\n")
    except Exception as ex:
        log(f"  ROOM {rk} FAILED: {ex!r}"); traceback.print_exc()
log("GALLERY LEARN DONE")

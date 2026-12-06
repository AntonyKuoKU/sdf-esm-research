# Decompose the forward loss of a learned (two-stage, v2) SDF: which part hurts, the zero set (collocation
# points + normals), the offset level set (equivalent-source positions), or the wedge bases?
# Variants at one frequency: all-true / net col + true ES / true col + net ES / all-net (+ wedge from true or net).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np, torch, torch.nn as nn
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room
from corner_basis import solve_esm_aug, corner_bases_from_sdf
from evalgeo import Context
from autodelta import auto_discretisation
from scene import scene_cfgs
from neural_sdf import SDFNet, NeuralSDF
from rooms_gallery import GALLERY

class TwoStage(nn.Module):
    def __init__(self, base, width, pe, cloud=None, band=None):
        super().__init__(); self.base = base; self.net = SDFNet(width, 4, pe=pe)
        self.cloud = None if cloud is None else torch.as_tensor(cloud, dtype=torch.float32); self.band = band
    def window(self, x):
        if self.cloud is None: return 1.0
        d = torch.cdist(x, self.cloud.to(x.dtype)).min(dim=1).values
        return 0.5*(1 + torch.cos(np.pi*torch.clamp((d - self.band)/self.band, 0, 1)))
    def forward(self, x): return self.base(x) + self.window(x)*self.net(x)

def load_net(rk, R, geo_true, tag="_v2", band=0.10):
    x0, y0, x1, y1 = R["bbox"]; m = 0.5; lo = np.array([x0 - m, y0 - m]); hi = np.array([x1 + m, y1 + m]); c = (lo + hi)/2; s = float(np.linalg.norm(hi - lo)/2)
    S_cloud, _ = geo_true.level_set(0.0, 0.02)
    net = TwoStage(SDFNet(128, 4, pe=0), 128, 4, cloud=(S_cloud - c)/s, band=band/s)
    net.load_state_dict(torch.load(EXP/"01_neural_sdf_forward"/"6_G1_room_gallery"/f"net_gal_{rk}_twostage{tag}.pt")); net.double().eval()
    return NeuralSDF(net, c, s)

ap = argparse.ArgumentParser(); ap.add_argument("--rooms", nargs="+", default=["circle", "ellipse", "rounded_rect", "rect", "triangle", "hexagon", "lroom", "cross", "star5_r0.5", "star5_r0.6"]); ap.add_argument("--freqs", nargs="+", type=float, default=[300, 500, 1000]); ap.add_argument("--tag", default="_v2")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:5.0f}s] {s}", flush=True)
out = {}
for rk in args.rooms:
    R = GALLERY[rk](); sdf_true = R["sdf"](); geo_true = SDFGeometryProj(sdf_true, R["bbox"])
    ns = load_net(rk, R, geo_true, args.tag); geo_net = SDFGeometryProj(ns.sdf, R["bbox"], grad_fn=ns.grad)
    reen = any(a > 180 for _, a in R["corners"])
    for f in args.freqs:
        cfg = scene_cfgs([f], M=10, src=R["src"])[0]; lam = cfg.wavelength; fem = get_fem_room("gal_" + rk, R, cfg.k); ctx = Context(sdf_true, geo_true, cfg, fem)
        cfg_bvp = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
        g = auto_discretisation(geo_true, lam, loops=geo_true.oriented_loops(0.0)); e0 = g["loops"][0]
        Zt, _ = geo_true.level_set(e0["delta"], 0.5*e0["es"]); colt, nt = geo_true.level_set(0.0, 0.5*e0["cs"])
        Zn, _ = geo_net.level_set(e0["delta"], 0.5*e0["es"]); coln, nn_ = geo_net.level_set(0.0, 0.5*e0["cs"])
        # mixed: net collocation positions with TRUE normals at those positions
        nt_at_n = geo_true.normals(coln)
        wt = corner_bases_from_sdf(geo_true, cfg.k, 2) if reen else None; wn = corner_bases_from_sdf(geo_net, cfg.k, 2) if reen else None
        # ES positions: project net's zero set outward along TRUE sdf?  simpler: true offset set (Zt) vs net offset set (Zn)
        cases = {"all true": (Zt, colt, nt, wt), "net col+normal, true ES": (Zt, coln, nn_, wt), "net col, true normal, true ES": (Zt, coln, nt_at_n, wt),
                 "true col, net ES": (Zn, colt, nt, wt), "all net, true wedge": (Zn, coln, nn_, wt), "all net": (Zn, coln, nn_, wn)}
        dZ = np.abs(sdf_true(Zn) - e0["delta"]); dc = np.abs(sdf_true(coln)); ang = np.degrees(np.arccos(np.clip(np.sum(nn_*geo_true.normals(coln), 1), -1, 1)))
        log(f"== {rk} {f:.0f} Hz  delta {e0['delta']*100:.1f} cm  |  net ES offset err rms {1e3*np.sqrt(np.mean(dZ**2)):.2f} max {1e3*dZ.max():.1f} mm  (B true {len(Zt)} net {len(Zn)})  |  net col err rms {1e3*np.sqrt(np.mean(dc**2)):.3f} max {1e3*dc.max():.2f} mm  normal rms {np.sqrt(np.mean(ang**2)):.2f} max {ang.max():.1f} deg")
        res = dict(delta_cm=e0["delta"]*100, es_err_rms_mm=1e3*float(np.sqrt(np.mean(dZ**2))), es_err_max_mm=1e3*float(dZ.max()), col_err_rms_mm=1e3*float(np.sqrt(np.mean(dc**2))), col_err_max_mm=1e3*float(dc.max()),
                   normal_rms_deg=float(np.sqrt(np.mean(ang**2))), normal_max_deg=float(ang.max()), B_true=len(Zt), B_net=len(Zn))
        for name, (Z, col, n, ex) in cases.items():
            est, _, _, _ = solve_esm_aug(cfg_bvp, np.zeros((0, 2)), np.zeros(0), Z, col, n, ex)
            bvp = float(b.nmse_db(est(ctx.pin, with_direct=False), ctx.p_refl_gt)); res[name] = bvp; log(f"   {name:32s} BVP {bvp:6.1f} dB")
        out[f"{rk}@{f:.0f}"] = res
(HERE/f"learn_decomp{args.tag}.json").write_text(json.dumps(out, indent=1)); log("DECOMP DONE")

# Hybrid parameterisation test on the L-room with a smooth wall bump.
# Variants (all through the same projection layer + solver):
#   true        : exact polygon SDF of the bump room (reference)
#   csg-only    : L-room skeleton that ignores the bump
#   pure-igr    : neural SDF alone (yesterday's method, IGR w128)
#   hybrid      : skeleton + gated residual (corners exact)
#   hybrid-nogate : skeleton + ungated residual
# Run from esm_core:  python experiments/01_neural_sdf_forward/2_hybrid_param/run_hybrid.py [--a 0.1 --W 0.4 --x0 2.8]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(ROOT/"lib")); sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg")
import torch
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room
from rooms_hybrid import make_lroom_bump
from neural_sdf import train_neural_sdf
from hybrid_sdf import HybridSDF
from evalgeo import Context, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--a", type=float, default=0.10); ap.add_argument("--W", type=float, default=0.40); ap.add_argument("--x0", type=float, default=2.8)
ap.add_argument("--width", type=int, default=128); ap.add_argument("--iters", type=int, default=8000); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--r0", type=float, default=0.15); ap.add_argument("--res_w", type=float, default=0.1); ap.add_argument("--hyb_mode", default="hyb"); ap.add_argument("--band", type=float, default=0.10); ap.add_argument("--pe", type=int, default=0); ap.add_argument("--tag", default="")
ap.add_argument("--variants", nargs="+", default=["true", "csg-only", "pure-igr", "hybrid", "hybrid-nogate"])
ap.add_argument("--reeval", nargs="*", default=[], help="re-evaluate saved nets (variant names) and merge the rows")
args = ap.parse_args()

R = make_lroom_bump(x0=args.x0, a=args.a, W=args.W)
sdf_true = R["sdf"](); geo_true = SDFGeometryProj(sdf_true, R["bbox"])
cfg = dataclasses.replace(b.Config(), src=R["src"], M=10, es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=False)
fem = get_fem_room(R["name"], R, cfg.k)
x0, W = args.x0, args.W
zones = {"bump": lambda p: (np.abs(p[:, 0] - x0) < W) & (p[:, 1] < 0.3), "corner": lambda p: np.linalg.norm(p - np.array([2.0, 3.0]), axis=1) < 0.3,
         "rest": lambda p: ~((np.abs(p[:, 0] - x0) < W) & (p[:, 1] < 0.3)) & ~(np.linalg.norm(p - np.array([2.0, 3.0]), axis=1) < 0.3)}
ctx = Context(sdf_true, geo_true, cfg, fem, true_corners=[((2.0, 3.0), 270.0)], zones=zones)
print(f"[{R['name']}] FEM ndof={fem.ndof}; variants={args.variants}", flush=True)
JF = HERE/f"hybrid_{R['name']}.json"
results = json.loads(JF.read_text()) if JF.exists() else {"room": R["name"], "bump": R["bump"], "rows": {}}
results["args"] = vars(args)

def save_rows(new_rows):
    """read-modify-write so that concurrent runs do not clobber each other's variants"""
    cur = json.loads(JF.read_text()) if JF.exists() else {"room": R["name"], "bump": R["bump"], "rows": {}}
    cur["rows"].update(new_rows); cur["args"] = vars(args); results["rows"].update(cur["rows"])
    JF.write_text(json.dumps(cur, indent=1) + "\n")
CK = sorted({c for c in (1000, 3000, 8000) if c <= args.iters} | {args.iters})

if "true" in args.variants:
    save_rows({"true": evaluate(geo_true, "true", ctx, args.seeds)})
if "csg-only" in args.variants:
    save_rows({"csg-only": evaluate(SDFGeometryProj(R["csg"](), R["bbox"]), "csg-only", ctx, args.seeds)})

def train_variant(name, factory, res_w=0.0, mode="igr", band=0.0):
    name = name + args.tag; rows = []
    def cb(nsdf, it):
        geo = SDFGeometryProj(nsdf.sdf, R["bbox"], grad_fn=nsdf.grad)
        rows.append(dict(evaluate(geo, f"{name}@{it}", ctx, args.seeds), iters=it))
    t0 = time.time()
    nsdf, hist = train_neural_sdf(sdf_true, geo_true, R["bbox"], mode=mode, width=args.width, iters=args.iters, checkpoints=CK, callback=cb,
                                  model_factory=factory, res_w=res_w, band=band, verbose=False)
    torch.save(nsdf.net.state_dict(), HERE/f"net_{R['name']}_{name}.pt")
    results["rows"][name] = dict(checkpoints=rows, train_s=time.time() - t0, loss_hist=hist[::100], mode=mode, res_w=res_w, band=band, pe=args.pe, width=args.width, iters=args.iters)
    save_rows({name: results["rows"][name]})

for name in args.reeval:
    f = HERE/f"net_{R['name']}_{name}.pt"
    if name.startswith("pure"): m = __import__("neural_sdf").SDFNet(args.width, 4, pe=args.pe)
    else: m = HybridSDF(R["csg_torch"](), R["csg_corners"], (np.array(R["bbox"][:2]) + np.array(R["bbox"][2:]))/2, float(np.linalg.norm(np.array(R["bbox"][2:]) - np.array(R["bbox"][:2]) + 1.0)/2), r0=args.r0, width=args.width, gate=("nogate" not in name), pe=args.pe)
    m.load_state_dict(torch.load(f)); m.double()
    from neural_sdf import NeuralSDF
    lo = np.array(R["bbox"][:2]) - 0.5; hi = np.array(R["bbox"][2:]) + 0.5
    ns = NeuralSDF(m, (lo + hi)/2, float(np.linalg.norm(hi - lo)/2))
    row = dict(evaluate(SDFGeometryProj(ns.sdf, R["bbox"], grad_fn=ns.grad), name + "(reeval)", ctx, args.seeds), iters=args.iters)
    save_rows({name: dict(checkpoints=[row], reeval=True, pe=args.pe, width=args.width, iters=args.iters)})
if "pure-igr" in args.variants:
    print("[train] pure-igr", flush=True); train_variant("pure-igr", None)
if "hybrid" in args.variants:
    print("[train] hybrid (gated residual)", flush=True)
    train_variant("hybrid", lambda c, s: HybridSDF(R["csg_torch"](), R["csg_corners"], c, s, r0=args.r0, width=args.width, gate=True), args.res_w, args.hyb_mode)
if "hybrid-band" in args.variants:
    print("[train] hybrid-band (gated residual + normal-ray band supervision)", flush=True)
    train_variant("hybrid-band", lambda c, s: HybridSDF(R["csg_torch"](), R["csg_corners"], c, s, r0=args.r0, width=args.width, gate=True, pe=args.pe), 0.01, args.hyb_mode, args.band)
if "hybrid-band-nogate" in args.variants:
    print("[train] hybrid-band-nogate", flush=True)
    train_variant("hybrid-band-nogate", lambda c, s: HybridSDF(R["csg_torch"](), R["csg_corners"], c, s, r0=args.r0, width=args.width, gate=False, pe=args.pe), 0.01, args.hyb_mode, args.band)
if "hybrid-nogate" in args.variants:
    print("[train] hybrid-nogate", flush=True)
    train_variant("hybrid-nogate", lambda c, s: HybridSDF(R["csg_torch"](), R["csg_corners"], c, s, r0=args.r0, width=args.width, gate=False), args.res_w, args.hyb_mode)
print("ALL DONE")

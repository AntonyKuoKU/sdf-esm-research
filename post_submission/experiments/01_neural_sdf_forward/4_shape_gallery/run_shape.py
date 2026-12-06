# Generic shape runner for the "arbitrary shape" gallery: true / csg-only / pure-igr / hybrid-band on any
# room from rooms_hybrid.ROOM_MAKERS.  Run from esm_core:
#   python experiments/01_neural_sdf_forward/4_shape_gallery/run_shape.py --room curved --variants true csg-only pure-igr hybrid-band --pe 5
#   python experiments/01_neural_sdf_forward/4_shape_gallery/run_shape.py --room curved --fem-only      (build the FEM cache and exit)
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
from rooms_hybrid import ROOM_MAKERS
from neural_sdf import train_neural_sdf, SDFNet, NeuralSDF
from hybrid_sdf import HybridSDF
from evalgeo import Context, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--room", required=True, choices=sorted(ROOM_MAKERS))
ap.add_argument("--width", type=int, default=128); ap.add_argument("--iters", type=int, default=8000); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--r0", type=float, default=0.15); ap.add_argument("--band", type=float, default=0.10); ap.add_argument("--pe", type=int, default=5); ap.add_argument("--tag", default=""); ap.add_argument("--rep", type=float, default=0.0)
ap.add_argument("--variants", nargs="+", default=["true", "csg-only", "pure-igr", "hybrid-band"]); ap.add_argument("--fem-only", action="store_true")
args = ap.parse_args()

R = ROOM_MAKERS[args.room](); sdf_true = R["sdf"](); geo_true = SDFGeometryProj(sdf_true, R["bbox"])
cfg = dataclasses.replace(b.Config(), src=R["src"], M=10, es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=False)
fem = get_fem_room(R["name"], R, cfg.k)
if args.fem_only: print(f"[{R['name']}] FEM cached, ndof={fem.ndof}"); sys.exit(0)
csg_np = R["csg"](); cc = R["csg_corners"]
zones = {"feature": lambda p: np.abs(csg_np(p)) > 1e-3,
         "corner": lambda p: np.linalg.norm(p[:, None] - cc[None], axis=-1).min(1) < 0.3,
         "rest": lambda p: ~(np.abs(csg_np(p)) > 1e-3) & ~(np.linalg.norm(p[:, None] - cc[None], axis=-1).min(1) < 0.3)}
ctx = Context(sdf_true, geo_true, cfg, fem, true_corners=R["true_corners"], zones=zones)
print(f"[{R['name']}] FEM ndof={fem.ndof}; variants={args.variants}", flush=True)
JF = HERE/f"shape_{R['name']}.json"
def save_rows(new_rows):
    cur = json.loads(JF.read_text()) if JF.exists() else {"room": R["name"], "rows": {}}
    cur["rows"].update(new_rows); cur["args"] = vars(args); JF.write_text(json.dumps(cur, indent=1) + "\n")
CK = sorted({c for c in (1000, 3000, 8000) if c <= args.iters} | {args.iters})

if "true" in args.variants: save_rows({"true": evaluate(geo_true, "true", ctx, args.seeds)})
if "csg-only" in args.variants: save_rows({"csg-only": evaluate(SDFGeometryProj(csg_np, R["bbox"]), "csg-only", ctx, args.seeds)})

def train_variant(name, factory, res_w, mode, band, pe, rep_w=0.0):
    name = name + args.tag; rows = []
    def cb(nsdf, it):
        geo = SDFGeometryProj(nsdf.sdf, R["bbox"], grad_fn=nsdf.grad)
        try: rows.append(dict(evaluate(geo, f"{name}@{it}", ctx, args.seeds), iters=it))
        except Exception as e: print(f"  {name}@{it}: evaluation failed: {e!r}", flush=True); rows.append(dict(tag=f"{name}@{it}", iters=it, error=repr(e)))
    t0 = time.time()
    nsdf, hist = train_neural_sdf(sdf_true, geo_true, R["bbox"], mode=mode, width=args.width, iters=args.iters, pe=pe, checkpoints=CK, callback=cb,
                                  model_factory=factory, res_w=res_w, band=band, rep_w=rep_w, verbose=False)
    torch.save(nsdf.net.state_dict(), HERE/f"net_{R['name']}_{name}.pt")
    save_rows({name: dict(checkpoints=rows, train_s=time.time() - t0, mode=mode, res_w=res_w, band=band, pe=pe, rep_w=rep_w, r0=args.r0, width=args.width, iters=args.iters, gate=("nogate" not in name))})

if "pure-igr" in args.variants:
    print("[train] pure-igr (width %d, no PE)" % args.width, flush=True); train_variant("pure-igr", None, 0.0, "igr", 0.0, 0)
if "hybrid-band" in args.variants:
    print(f"[train] hybrid-band (gated residual, band {args.band} m, pe {args.pe})", flush=True)
    train_variant("hybrid-band", lambda c, s: HybridSDF(R["csg_torch"](), R["csg_corners"], c, s, r0=args.r0, width=args.width, gate=True, pe=args.pe), 0.01, "hyb", args.band, args.pe, args.rep)
print("ALL DONE")

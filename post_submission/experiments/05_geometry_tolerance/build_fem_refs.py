# Precompute the FEM references ("truth") of the three realistic rooms at the chapter-4 frequencies.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, time, argparse
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
from fem_cache import get_fem_room
from scene import scene_cfgs
from rooms_real import REAL, ORDER
ap = argparse.ArgumentParser(); ap.add_argument("--rooms", nargs="+", default=ORDER); ap.add_argument("--freqs", nargs="+", type=float, default=[100, 200, 300, 500, 700, 1000, 1250, 1500]); ap.add_argument("--h", type=float, default=0.02)
args = ap.parse_args(); t00 = time.time()
for rk in args.rooms:
    R = REAL[rk]()
    for f in args.freqs:
        cfg = scene_cfgs([f], M=10, src=R["src"])[0]; t0 = time.time(); fem = get_fem_room(R["name"], R, cfg.k, h=args.h)
        print(f"[{time.time()-t00:6.0f}s] {rk:8s} {f:5.0f} Hz  ndof {fem.ndof}  ({time.time()-t0:.0f}s)", flush=True)
print("FEM REFS DONE")

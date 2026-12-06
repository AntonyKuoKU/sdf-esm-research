# Build the FEM references for the bump rooms one at a time (frequency-major so low-frequency tests can start early).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, time
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
from fem_cache import get_fem_room
from scene import scene_cfgs
from rooms_bump import make_rect_bump
HEIGHTS = [float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0.05,0.10,0.20,0.30").split(",")]
FREQS = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "100,200,300,500,700,1000").split(",")]
t0 = time.time()
for f in FREQS:
    for a in HEIGHTS:
        T = make_rect_bump(a); cfg = scene_cfgs([f], M=10, src=T["src"])[0]
        get_fem_room(T["name"], T, cfg.k); print(f"[{time.time()-t0:6.0f}s] a {a} f {f} ready", flush=True)
print("BUMP FEMS DONE")

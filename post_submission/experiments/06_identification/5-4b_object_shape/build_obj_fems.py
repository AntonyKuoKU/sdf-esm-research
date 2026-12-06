# Build the FEM references for the case (b) object rooms (frequency-major).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, time
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
from fem_cache import get_fem_room
from scene import scene_cfgs
from rooms_obj import make_rect_obj
KINDS = (sys.argv[1] if len(sys.argv) > 1 else "box").split(",")
FREQS = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "100,200,300,500,700,1000").split(",")]
t0 = time.time()
for f in FREQS:
    for kd in KINDS:
        T = make_rect_obj(kd); cfg = scene_cfgs([f], M=10, src=T["src"])[0]
        get_fem_room(T["name"], T, cfg.k); print(f"[{time.time()-t0:6.0f}s] {kd} f {f} ready", flush=True)
print("OBJ FEMS DONE")

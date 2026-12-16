# Pre-build the FEM references of the 5-4 (e) truths (so that parallel identification runs do not race on the cache).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))
import sys, time, dataclasses
import numpy as np
from rooms_feat import make_rect_feat, parse_feats, wall_frame
from scene import scene_cfgs
from fem_cache import get_fem_room
FREQS = [100.0, 200.0, 300.0, 500.0, 700.0, 1000.0]
SEED = 0                                # "--seed=N" switches the seed (wobble of the truth) for the specs that follow it
for spec in sys.argv[1:]:
    if spec.startswith("--seed="): SEED = int(spec[7:]); continue
    T = make_rect_feat(parse_feats(spec), seed=SEED); o = T["outline"]; t0 = time.time(); spec = f"{spec} seed {SEED}"
    for w in range(4):
        a0, e, nin, L = wall_frame(w); m = T["wall_id"] == w; d = (o[m] - a0) @ nin
        print(f"{spec}: wall {w} inward displacement min {100*d.min():+.1f} max {100*d.max():+.1f} cm", flush=True)
    for c in scene_cfgs(FREQS, M=10, src=T["src"]): get_fem_room(T["name"], T, c.k)
    print(f"{spec}: FEM ready ({time.time()-t0:.0f}s)", flush=True)

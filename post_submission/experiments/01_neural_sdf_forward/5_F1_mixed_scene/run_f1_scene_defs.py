import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, numpy as np, torch
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
from rooms_hybrid import _box_torch
from scene import TRUE, RF
xl, yb, xr, yt = TRUE["room"]; OBJS = TRUE["objs"]
ROOM_CORNERS = np.array([[xl, yb], [xr, yb], [xr, yt], [xl, yt]], float)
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

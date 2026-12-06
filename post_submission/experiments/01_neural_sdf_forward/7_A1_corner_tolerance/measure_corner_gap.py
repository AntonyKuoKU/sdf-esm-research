# Proper convex-corner rounding of a learned SDF: walk from the true vertex INTO the room along the interior
# bisector and find the first zero crossing of phi_net (bisection, 0..5 cm).  Exact sharp SDF -> 0.
# (The 'corner_gap' in gallery_learn*.json is the distance from the vertex to the nearest refined zero-loop
#  vertex, which is ~4 mm even for the exact polygon: a sampling artefact, not rounding.)
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import sys, json, argparse
from pathlib import Path
import numpy as np, torch, torch.nn as nn
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
from geometry_sdf_proj import SDFGeometryProj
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

def norm_coords(R):
    x0, y0, x1, y1 = R["bbox"]; m = 0.5; lo = np.array([x0 - m, y0 - m]); hi = np.array([x1 + m, y1 + m]); return (lo + hi)/2, float(np.linalg.norm(hi - lo)/2)

def load(rk, v, R, geo_true, tag):
    c, s = norm_coords(R)
    if v == "igr": net = SDFNet(128, 4, pe=0)
    else:
        S_cloud, _ = geo_true.level_set(0.0, 0.02); net = TwoStage(SDFNet(128, 4, pe=0), 128, 4, cloud=(S_cloud - c)/s, band=0.10/s) if tag == "_v2" else TwoStage(SDFNet(128, 4, pe=0), 128, 4)
    net.load_state_dict(torch.load(EXP/"01_neural_sdf_forward"/"6_G1_room_gallery"/f"net_gal_{rk}_{v}{tag}.pt")); net.double().eval(); return NeuralSDF(net, c, s)

def corner_gaps(sdf, R):
    V = np.array([p for p, a in R["corners"]]); A = np.array([a for p, a in R["corners"]]); n = len(V); out = []
    for i in range(n):
        if A[i] >= 180: continue
        e1 = V[i - 1] - V[i]; e2 = V[(i + 1) % n] - V[i]; bis = e1/np.linalg.norm(e1) + e2/np.linalg.norm(e2); bis /= np.linalg.norm(bis)   # interior bisector
        lo, hi = 0.0, 0.05
        if sdf(np.array([V[i] + hi*bis]))[0] > 0: out.append(dict(angle=float(A[i]), gap_mm=None)); continue
        for _ in range(30):
            mid = 0.5*(lo + hi); (lo, hi) = (lo, mid) if sdf(np.array([V[i] + mid*bis]))[0] < 0 else (mid, hi)
        out.append(dict(angle=float(A[i]), gap_mm=1e3*0.5*(lo + hi)))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="_v2"); ap.add_argument("--rooms", nargs="+", default=["rect", "triangle", "hexagon", "lroom", "cross", "star5_r0.5", "star5_r0.6"]); args = ap.parse_args()
    res = {}
    for rk in args.rooms:
        R = GALLERY[rk](); sdf_true = R["sdf"](); geo_true = SDFGeometryProj(sdf_true, R["bbox"]); res[rk] = {}
        g0 = corner_gaps(sdf_true, R); print(f"{rk:12s} true     : " + " ".join(f"{g['gap_mm']:.2f}" for g in g0) + " mm")
        for v in ("igr", "twostage"):
            g = corner_gaps(load(rk, v, R, geo_true, args.tag).sdf, R); res[rk][v] = g
            print(f"{rk:12s} {v:9s}: " + " ".join(f"{x['gap_mm']:.2f}" if x['gap_mm'] is not None else "miss" for x in g) + f" mm  (angle {g[0]['angle']:.0f} deg)")
    (HERE/f"corner_gap{args.tag}.json").write_text(json.dumps(res, indent=1))

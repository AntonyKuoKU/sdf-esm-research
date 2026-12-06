# 5-4 case (b): realistic rectangle (per-wall beta, +-1 cm wobble) with ONE rigid object whose shape the model is NOT told:
# truth = the filleted box of the realistic room (centre (3.3, 0.9), half-widths 0.35 x 0.25, fillet 0.10), disc removed.
# Helpers: radial profile rho(alpha) of a star-shaped boundary (ray casting on an SDF) for shape metrics.
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for d in ("esm_core", "verify_proj", "neural_sdf", "inverse", "realroom"): sys.path.insert(0, str(ROOT/d))
from rooms_real import make_rect

BOX = [3.3, 0.9, 0.35, 0.25]          # cx, cy, hw, hh (fillet RF = 0.10 in inverse/scene.py)
ELL = [3.3, 0.9, 0.45, 0.15]          # an elongated variant (aspect 3:1)

def make_rect_obj(kind="box", seed=0):
    p = {"box": BOX, "ell": ELL}[kind]
    r = make_rect(seed=seed, objs_override=[["rbox", list(p)]], tag_extra=f"_{kind}1")
    r["label"] = f"矩形 5×4 ＋ 物体 1（{2*p[2]:.2f}×{2*p[3]:.2f} m の角丸箱，起伏 ±1 cm，壁ごとの β）"; r["obj_true"] = list(p); return r

def radial_profile(sdf, centre, alphas, r_lo=0.02, r_hi=0.9, n=60):
    """rho(alpha): distance from `centre` to the zero set of `sdf` (numpy, (N,2)->(N,)) along each ray, by bisection between
    r_lo (inside, sdf<0) and the first sign change (searched on n points up to r_hi).  NaN where the ray never leaves the object."""
    c = np.asarray(centre, float); d = np.stack([np.cos(alphas), np.sin(alphas)], 1); rs = np.linspace(r_lo, r_hi, n)
    v = sdf((c[None, None, :] + rs[None, :, None]*d[:, None, :]).reshape(-1, 2)).reshape(len(alphas), n)
    out = np.full(len(alphas), np.nan)
    for i in range(len(alphas)):
        j = np.nonzero((v[i, :-1] < 0) & (v[i, 1:] >= 0))[0]
        if len(j) == 0: continue
        a, b_ = rs[j[0]], rs[j[0] + 1]; fa = v[i, j[0]]
        for _ in range(40):
            m = 0.5*(a + b_); fm = sdf((c + m*d[i])[None])[0]
            if (fm < 0) == (fa < 0): a, fa = m, fm
            else: b_ = m
        out[i] = 0.5*(a + b_)
    return out

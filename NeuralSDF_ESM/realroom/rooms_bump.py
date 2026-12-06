# 5-4 case (a): realistic rectangle (per-wall beta, +-1 cm wobble, no objects) with ONE smooth bump of height a and half-width W
# on the bottom wall (into the room for a > 0).  Truth for the "wall residual" identification (phi = phi_rect(theta) + g psi).
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for d in ("esm_core", "verify_proj", "neural_sdf", "inverse", "realroom"): sys.path.insert(0, str(ROOT/d))
from rooms_real import _wobbled_polygon, _make, BETA_SET, WOBBLE_AMP
from rooms_hybrid import bump_profile

RECT = [[0, 0], [5, 0], [5, 4], [0, 4]]

def bump_true(x, a, W=0.5, x0=2.6):
    """inward displacement of the bottom wall by the bump alone (m)"""
    return bump_profile((np.asarray(x, float) - x0)/W, a)

def make_rect_bump(a, W=0.5, x0=2.6, seed=0, amp=WOBBLE_AMP, betas=True):
    rng = np.random.default_rng(seed)
    out, wid = _wobbled_polygon(RECT, rng, amp)                 # wall 0 = bottom, runs (0,0) -> (5,0), inward normal +y
    m = wid == 0; out[m, 1] += bump_true(out[m, 0], a, W, x0)
    bt = BETA_SET[:4] if betas else [0.0]*4
    r = _make("real_rect_bump", f"矩形 5×4 ＋ 下壁の凸部 {100*a:.0f} cm（起伏 ±1 cm，壁ごとの β）", out, wid, bt, [], (1.1, 1.4), f"seed {seed}",
              f"_rb{int(betas)}o0w{int(1e3*amp)}s{seed}_a{100*a:.0f}W{100*W:.0f}x{x0}")
    r["base"] = dict(kind="poly", verts=RECT); r["bump"] = dict(a=a, W=W, x0=x0); r["bottom_mask"] = m
    return r

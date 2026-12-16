# 5-4 (e): realistic rectangle (per-wall beta, +-1 cm wobble, no objects) with SEVERAL smooth wall features (bumps into the room,
# a > 0, or dents out of the room, a < 0) on any of the four walls.  Generalises rooms_bump.make_rect_bump (one inward bump on the
# bottom wall).  A feature is (wall, s0, W, a): wall 0 bottom / 1 right / 2 top / 3 left (CCW order of RECT), s0 = centre along the
# wall measured from the wall's first vertex [m], W = half-width [m], a = signed height [m] (inward positive).
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
from rooms_real import _wobbled_polygon, _make, BETA_SET, WOBBLE_AMP
from rooms_hybrid import bump_profile

RECT = np.array([[0, 0], [5, 0], [5, 4], [0, 4]], float)

def parse_feats(s):
    """'0:2.6:0.5:-0.10;1:2.2:0.5:0.10' -> [(0, 2.6, 0.5, -0.10), (1, 2.2, 0.5, 0.10)]"""
    out = []
    for part in s.split(";"):
        w, s0, W, a = part.split(":"); out.append((int(w), float(s0), float(W), float(a)))
    return out

def wall_frame(w, V=RECT):
    """first vertex a, unit tangent e, inward unit normal nin and length L of wall w of the CCW polygon V"""
    a, b = V[w], V[(w + 1) % len(V)]; L = np.linalg.norm(b - a); e = (b - a)/L; return a, e, np.array([-e[1], e[0]]), L

def make_rect_feat(feats, seed=0, amp=WOBBLE_AMP, betas=True):
    rng = np.random.default_rng(seed)
    out, wid = _wobbled_polygon(RECT, rng, amp)                 # same wobble as make_rect(seed) / make_rect_bump(seed)
    for w, s0, W, a in feats:
        a0, e, nin, L = wall_frame(w); m = wid == w; s = (out[m] - a0) @ e
        # the feature must lie on its wall; it MAY touch a corner (5-4 (g)).  Until 5-4 (f) every truth kept 0.3 m clear of the corners
        # (the reach of the corner gate of the identification model), which was a choice of the experiments, not a limit of the geometry.
        assert W <= s0 <= L - W, f"feature {w, s0, W, a} extends beyond its wall"
        out[m] += bump_profile((s - s0)/W, a)[:, None]*nin
    bt = BETA_SET[:4] if betas else [0.0]*4
    tag = "_".join(f"w{w}s{s0}W{W}a{100*a:+.0f}" for w, s0, W, a in feats)
    r = _make("real_rect_feat", "矩形 5×4 ＋ 壁の凹凸 " + ", ".join(f"壁{w} {100*a:+.0f} cm" for w, s0, W, a in feats) + "（起伏 ±1 cm，壁ごとの β）", out, wid, bt, [], (1.1, 1.4),
              f"seed {seed}", f"_rb{int(betas)}o0w{int(1e3*amp)}s{seed}_{tag}")
    r["base"] = dict(kind="poly", verts=RECT.tolist()); r["feats"] = [list(f) for f in feats]
    return r

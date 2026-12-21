# Setup figure for the 3-D experiments (09 shoebox, 11 L-shaped room, 12 wall bump): the TRUE walls, the starting guess given to the model,
# the microphones of one trial and the source, seen from above (x-y) and from the side (x-z).  -> fig_setup_3d.png
# Reads the microphones and start values stored in the result JSONs.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; EXP = HERE.parent
CT, CS, CG = "k", "#c0392b", "#e08a1e"
box = json.loads((EXP/"09_3d_shoebox/ident_box3d_M10_s0_f500_w10.json").read_text())
lrm = json.loads((EXP/"11_3d_lroom/ident_l3d_M10_s0_w4_bc10.json").read_text())
bmp = json.loads((EXP/"12_3d_bump/ident_bump3d_f0c2.2-1.4W0.7a+30_res_M40_s0_G_M40_dsigl1_s0_bc10.json").read_text())


def rect(ax, lo, hi, **kw): ax.plot([lo[0], hi[0], hi[0], lo[0], lo[0]], [lo[1], lo[1], hi[1], hi[1], lo[1]], **kw)
def lshape(ax, t, **kw):
    x0, y0, x1, y1, cx, cy = t[:6]; ax.plot([x0, x1, x1, cx, cx, x0, x0], [y0, y0, cy, cy, y1, y1, y0], **kw)
def prof(rho, W=0.7, a=0.30):
    u2 = (rho/W)**2; return np.where(u2 < 1, a*np.exp(1 - 1/(1 - np.where(u2 < 1, u2, 0))), 0.0)
def finish(ax, mics, src, i, j, lab, xl, yl):
    m = np.array(mics); ax.plot(m[:, i], m[:, j], "x", color="0.25", ms=6, label="マイク（(a)(b) は 10 本，(c) は 40 本の試行）"); ax.plot(src[i], src[j], "*", color="darkorange", ms=15, label="音源")
    ax.set_aspect("equal"); ax.set_xlabel(lab[0]); ax.set_ylabel(lab[1]); ax.set_xlim(*xl); ax.set_ylim(*yl); ax.grid(alpha=0.2)


fig, ax = plt.subplots(2, 3, figsize=(17, 9.6), gridspec_kw=dict(height_ratios=[1.45, 1], hspace=0.22, wspace=0.18))
# ---------------------------------------------------------------- (a) shoebox: theta = (x0, y0, z0, x1, y1, z1)
t, t0, src = np.array(box["theta_true"]), np.array(box["theta0"]), (1.1, 1.4, 1.2)
for r, (i, j, lab) in enumerate(((0, 1, ("x [m]", "y [m]")), (0, 2, ("x [m]", "z [m]")))):
    a = ax[r, 0]; rect(a, t[[i, j]], t[[3 + i, 3 + j]], color=CT, lw=2.2, label="真の壁"); rect(a, t0[[i, j]], t0[[3 + i, 3 + j]], color=CS, lw=1.3, ls="--", label="初期値")
    finish(a, box["mics"], src, i, j, lab, (-0.4, 5.4), (-0.4, 4.4 if j == 1 else 3.4))
ax[0, 0].set_title("(a) 直方体 5 × 4 × 3 m（壁 6 面）\n上から見た図", fontsize=12); ax[1, 0].set_title("横から見た図", fontsize=11)
# ---------------------------------------------------------------- (b) L-shaped prism: theta = (x0, y0, x1, y1, cx, cy, z0, z1)
t, t0, src = np.array(lrm["theta_true"]), np.array(lrm["theta0"]), (1.3, 2.1, 1.2)
a = ax[0, 1]; lshape(a, t, color=CT, lw=2.2, label="真の壁"); lshape(a, t0, color=CS, lw=1.3, ls="--", label="初期値"); a.plot(t[4], t[5], "o", color="#2b6cb0", ms=9, mfc="none", mew=2, label="凹んだ稜（特異関数を置く）")
finish(a, lrm["mics"], src, 0, 1, ("x [m]", "y [m]"), (-0.4, 4.4), (-0.4, 6.4)); a.set_title("(b) L 形の柱体（4 × 6 × 3 m から 2 × 3 m を除く，壁 8 面）\n上から見た図", fontsize=12)
a = ax[1, 1]; rect(a, (t[0], t[6]), (t[2], t[7]), color=CT, lw=2.2); rect(a, (t0[0], t0[6]), (t0[2], t0[7]), color=CS, lw=1.3, ls="--"); a.plot([t[4], t[4]], [t[6], t[7]], color="#2b6cb0", lw=1.2, ls=":")
finish(a, lrm["mics"], src, 0, 2, ("x [m]", "z [m]"), (-0.4, 4.4), (-0.4, 3.4)); a.set_title("横から見た図（点線 ＝ 凹んだ稜）", fontsize=11)
# ---------------------------------------------------------------- (c) shoebox with a bump on the wall x = 0, centre (y, z) = (2.2, 1.4), radius 0.7 m, height 0.30 m
t, t0, src = np.array(bmp["theta_true"]), np.array(bmp["theta0"]), (1.1, 1.4, 1.2); s = np.linspace(0, 4, 801)
a = ax[0, 2]; rect(a, t[[0, 1]], t[[3, 4]], color=CT, lw=2.2, label="真の壁"); a.fill_betweenx(s, 0, prof(abs(s - 2.2)), color="0.7"); a.plot(prof(abs(s - 2.2)), s, color=CT, lw=2.2)
rect(a, t0[[0, 1]], t0[[3, 4]], color=CS, lw=1.3, ls="--", label="初期値（凸部なしの直方体）"); a.plot([], [], color=CG, lw=6, alpha=0.45, label="残差が作用する範囲（6 面すべて）")
for (xa, ya), (xb, yb) in (((0.1, 0), (4.9, 0)), ((0.1, 4), (4.9, 4)), ((0, 0.1), (0, 3.9)), ((5, 0.1), (5, 3.9))): a.plot([xa, xb], [ya, yb], color=CG, lw=7, alpha=0.4, solid_capstyle="butt", zorder=0)
finish(a, bmp["mics"], src, 0, 1, ("x [m]", "y [m]"), (-0.4, 5.4), (-0.4, 4.4)); a.set_title("(c) 壁 x = 0 に凸部のある直方体（裾の半径 0.7 m，高さ 0.30 m）\n上から見た図（z = 1.4 m の断面）", fontsize=12)
s = np.linspace(0, 3, 601); a = ax[1, 2]; rect(a, t[[0, 2]], t[[3, 5]], color=CT, lw=2.2); a.fill_betweenx(s, 0, prof(abs(s - 1.4)), color="0.7"); a.plot(prof(abs(s - 1.4)), s, color=CT, lw=2.2)
rect(a, t0[[0, 2]], t0[[3, 5]], color=CS, lw=1.3, ls="--")
for (xa, ya), (xb, yb) in (((0.1, 0), (4.9, 0)), ((0.1, 3), (4.9, 3)), ((0, 0.1), (0, 2.9)), ((5, 0.1), (5, 2.9))): a.plot([xa, xb], [ya, yb], color=CG, lw=7, alpha=0.4, solid_capstyle="butt", zorder=0)
finish(a, bmp["mics"], src, 0, 2, ("x [m]", "z [m]"), (-0.4, 5.4), (-0.4, 3.4)); a.set_title("横から見た図（y = 2.2 m の断面）", fontsize=11)
H = {}
for a in ax.ravel():
    for h, l in zip(*a.get_legend_handles_labels()):
        l = "初期値（各壁を 5〜10 cm ずらす；(c) は凸部なしの直方体）" if l.startswith("初期値") else l; H.setdefault(l, h)
fig.legend(H.values(), H.keys(), loc="lower center", ncol=3, fontsize=10.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(bottom=0.13)
fig.savefig(HERE/"fig_setup_3d.png", dpi=110, bbox_inches="tight"); print("saved fig_setup_3d.png")

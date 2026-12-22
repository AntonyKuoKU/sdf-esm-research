# Perspective views of the three rooms of the 3-D experiments (09 shoebox, 11 L-shaped room, 12 wall bump): true walls, the microphones of one
# trial (with their height above the floor) and the source.  Companion of make_setup_figs_3d.py (plan and side views).  -> fig_setup_3d_persp.png
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; EXP = HERE.parent
box = json.loads((EXP/"09_3d_shoebox/ident_box3d_M10_s0_f500_w10.json").read_text())
lrm = json.loads((EXP/"11_3d_lroom/ident_l3d_M10_s0_w4_bc10.json").read_text())
bmp = json.loads((EXP/"12_3d_bump/ident_bump3d_f0c2.2-1.4W0.7a+30_res_M40_s0_G_M40_dsigl1_s0_bc10.json").read_text())
WALL, FLOOR, EDGE = "#9fb8d8", "#d9d2c4", "#2b2b2b"
CM = matplotlib.colors.LinearSegmentedColormap.from_list("bump", ["#dde5f1", "#f2b48c", "#c0392b"])      # flat wall -> top of the bump


def face(ax, P, color, alpha): ax.add_collection3d(Poly3DCollection([P], facecolor=color, edgecolor="none", alpha=alpha))
def prism(ax, xy, h, back):
    """floor polygon xy (CCW), height h: floor, the walls listed in `back` filled (the ones behind the room for the viewer), all edges"""
    xy = np.asarray(xy, float); n = len(xy); fl = np.c_[xy, np.zeros(n)]; face(ax, fl, FLOOR, 0.55)
    for i in back:
        a, b = xy[i], xy[(i + 1) % n]; face(ax, [[*a, 0], [*b, 0], [*b, h], [*a, h]], WALL, 0.35)
    for i in range(n):
        a, b = xy[i], xy[(i + 1) % n]; kw = dict(color=EDGE, lw=1.6, zorder=5)
        ax.plot([a[0], b[0]], [a[1], b[1]], [0, 0], **kw); ax.plot([a[0], b[0]], [a[1], b[1]], [h, h], **kw); ax.plot([a[0], a[0]], [a[1], a[1]], [0, h], **kw)
def points(ax, mics, src):
    m = np.array(mics)
    for p in m: ax.plot([p[0], p[0]], [p[1], p[1]], [0, p[2]], color="0.6", lw=0.7)
    ax.scatter(*m.T, marker="o", s=26, color="#1f4e8c", depthshade=False, zorder=10)
    ax.plot([src[0]]*2, [src[1]]*2, [0, src[2]], color="#e08a1e", lw=1.0); ax.scatter(*src, marker="*", s=230, color="#e08a1e", edgecolor="k", lw=0.5, depthshade=False, zorder=11)
def dims(ax, L, lab):
    ax.text(L[0]/2, -0.55, 0, lab[0], ha="center", fontsize=11); ax.text(L[0] + 0.35, L[1]/2, 0, lab[1], ha="left", fontsize=11); ax.text(L[0] - 0.12, 0, L[2]*0.42, lab[2], ha="right", fontsize=11, zorder=20)
def finish(ax, L, title, zoom=0.93):
    ax.set_xlim(0, L[0]); ax.set_ylim(0, L[1]); ax.set_zlim(0, L[2]); ax.set_box_aspect(L, zoom=zoom); ax.view_init(elev=24, azim=-58); ax.set_axis_off(); ax.set_title(title, fontsize=13, y=1.0)


fig = plt.figure(figsize=(19, 6.6)); ax = [fig.add_subplot(1, 3, j + 1, projection="3d", computed_zorder=False) for j in range(3)]
# (a) shoebox: viewer at x > 5, y < 0 -> the walls x = 0 and y = 4 are behind the room
a = ax[0]; prism(a, [(0, 0), (5, 0), (5, 4), (0, 4)], 3, back=(2, 3)); points(a, box["mics"], (1.1, 1.4, 1.2)); dims(a, (5, 4, 3), ("5 m", "4 m", "3 m")); finish(a, (5, 4, 3), "(a) 実験 C：直方体（壁 6 面）")
# (b) L-shaped prism: 4 x 6 m minus x > 2, y > 3
a = ax[1]; prism(a, [(0, 0), (4, 0), (4, 3), (2, 3), (2, 6), (0, 6)], 3, back=(2, 3, 4, 5)); points(a, lrm["mics"], (1.3, 2.1, 1.2)); a.plot([2, 2], [3, 3], [0, 3], color="#c0392b", lw=3.5, zorder=12)
a.text(2.25, 3.0, 3.25, "凹んだ稜", color="#c0392b", fontsize=12, fontweight="bold", ha="left", zorder=20); a.text(2, -0.55, 0, "4 m", ha="center", fontsize=11); a.text(4.2, 1.5, 0, "3 m", fontsize=11); a.text(3.88, 0, 1.2, "3 m", ha="right", fontsize=11, zorder=20); a.text(-0.15, 3, 3.2, "6 m", ha="right", fontsize=11)
finish(a, (4, 6, 3), "(b) 実験 D：L 字型の柱体（壁 8 面）", zoom=1.08)
# (c) shoebox with the bump on x = 0 (centre y 2.2, z 1.4; radius 0.7 m; height 0.30 m): the wall x = 0 as a surface
a = ax[2]; prism(a, [(0, 0), (5, 0), (5, 4), (0, 4)], 3, back=(2,)); y, z = np.meshgrid(np.linspace(0, 4, 161), np.linspace(0, 3, 121)); u2 = ((y - 2.2)**2 + (z - 1.4)**2)/0.49
x = np.where(u2 < 1, 0.30*np.exp(1 - 1/(1 - np.where(u2 < 1, u2, 0))), 0.0)
a.plot_surface(x, y, z, facecolors=CM(x/0.30), rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=2)
points(a, bmp["mics"], (1.1, 1.4, 1.2)); dims(a, (5, 4, 3), ("5 m", "4 m", "3 m")); a.text(0, 1.9, 3.3, "凸部（高さ 0.30 m）", color="#a52a1a", fontsize=11, ha="right", zorder=20); finish(a, (5, 4, 3), "(c) 実験 E：壁に凸部のある直方体")
h = [plt.Line2D([], [], ls="", marker="o", color="#1f4e8c", ms=6, label="マイク（1 試行の配置，(a)(b) 10 本，(c) 40 本；縦線 ＝ 床からの高さ）"), plt.Line2D([], [], ls="", marker="*", color="#e08a1e", mec="k", ms=14, label="音源")]
fig.legend(handles=h, loc="lower center", ncol=2, fontsize=11.5, frameon=False, bbox_to_anchor=(0.5, 0.0)); fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.07, wspace=0.02)
fig.savefig(HERE/"fig_setup_3d_persp.png", dpi=120, bbox_inches="tight"); print("saved fig_setup_3d_persp.png")

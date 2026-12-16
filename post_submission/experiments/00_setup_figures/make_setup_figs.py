# Setup figures for the weekly reports / thesis: for every experiment, the TRUE room, objects, source, microphones (M = 10),
# the starting guess given to the model, and the region where the learned residual can act (gate g > 0).
# Reads the mics / start values stored in the result JSONs.  -> fig_setup_{A_bump,C_object,D_rect,F_lroom}.png
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; EXP = HERE.parent
from rooms_real import make_rect, make_lroom
from rooms_bump import make_rect_bump
from rooms_obj import make_rect_obj
from scene import obj_outline
R_IN, R0, BAND = 0.10, 0.30, 0.09
CG, CT, CS, CM, CI = "#e08a1e", "k", "#c0392b", "#2b6cb0", "0.45"

def sstep(t): t = np.clip(t, 0, 1); return t*t*t*(t*(6*t - 15) + 10)
def seg_dist(P, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); ab = b - a; t = np.clip(((P - a)@ab)/(ab@ab), 0, 1); return np.linalg.norm(P - (a + t[:, None]*ab), axis=1)
def draw_gate(ax, V):
    """shade the band along the skeleton walls with opacity = gate value g (0 within R_IN of a corner, 1 beyond R0)"""
    V = np.asarray(V, float); lo, hi = V.min(0) - 0.3, V.max(0) + 0.3; h = 0.01
    xs, ys = np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h); X, Y = np.meshgrid(xs, ys); P = np.c_[X.ravel(), Y.ravel()]
    dw = np.min([seg_dist(P, V[i], V[(i + 1) % len(V)]) for i in range(len(V))], 0); dc = np.min([np.linalg.norm(P - v, axis=1) for v in V], 0)
    g = sstep((dc - R_IN)/(R0 - R_IN)); A = np.where(dw < BAND, 0.75*g, 0.0).reshape(X.shape)
    rgba = np.zeros(X.shape + (4,)); rgba[..., :3] = matplotlib.colors.to_rgb(CG); rgba[..., 3] = A
    ax.imshow(rgba, extent=(xs[0], xs[-1], ys[0], ys[-1]), origin="lower", zorder=1, interpolation="bilinear")
    for v in V: ax.add_patch(plt.Circle(v, R_IN, fill=False, ec=CG, lw=0.8, ls=":", zorder=2))
def closed(o): o = np.asarray(o); return np.vstack([o, o[:1]]).T
def draw_common(ax, T, mics, src, start_poly, objs0=()):
    ax.plot(*closed(T["outline"]), "-", color=CT, lw=1.8, zorder=4)
    for k, p in T.get("objs", []): o = obj_outline(k, p); ax.fill(*closed(o), color="0.82", zorder=3); ax.plot(*closed(o), "-", color=CT, lw=1.8, zorder=4)
    ax.plot(*closed(start_poly), "--", color=CI, lw=1.1, zorder=3)
    al = np.linspace(0, 2*np.pi, 80)
    for o in objs0: ax.plot(o[0] + o[2]*np.cos(al), o[1] + o[2]*np.sin(al), "--", color=CI, lw=1.1, zorder=5); ax.plot(o[0], o[1], "+", color=CI, ms=7, zorder=5)
    m = np.asarray(mics); ax.plot(m[:, 0], m[:, 1], "x", color=CM, ms=8, mew=1.8, zorder=6); ax.plot(*src, "*", color=CS, ms=16, zorder=6)
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(alpha=0.2)
def legend(ax, objs, extra=(), **kw):
    H = [Line2D([], [], color=CT, lw=1.8, label="真値の壁（起伏 ±1 cm を含む）")]
    if objs: H += [Patch(fc="0.82", ec=CT, label="真値の物体（剛体）")]
    H += [Line2D([], [], color=CI, ls="--", lw=1.1, label="モデルに与える初期値（壁" + ("・物体の円" if objs else "") + "）"),
          Line2D([], [], color=CS, marker="*", ls="", ms=13, label="音源（位置は既知）"), Line2D([], [], color=CM, marker="x", ls="", ms=8, mew=1.8, label="マイク 10 本（位置は既知）"),
          Patch(fc=CG, alpha=0.75, label="壁の残差（学習する補正）が作用する範囲"), Line2D([], [], color=CG, ls=":", lw=0.8, label="角から 10 cm：残差は 0（骨格のみ）")] + list(extra)
    ax.legend(handles=H, fontsize=8, **kw)
def rect_poly(th): return [[th[0], th[1]], [th[2], th[1]], [th[2], th[3]], [th[0], th[3]]]
def lroom_poly(th): x0, y0, x1, y1, cx, cy = th; return [[x0, y0], [x1, y0], [x1, cy], [cx, cy], [cx, y1], [x0, y1]]
J = lambda p: json.loads((EXP/p).read_text())

# ---------------------------------------------------------------- A: wall bump
r = J("06_identification/5-4d_neural_residual/ident_bump_nn_a10.json"); fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
T = make_rect_bump(0.30); draw_gate(ax, [[0, 0], [5, 0], [5, 4], [0, 4]]); draw_common(ax, T, r["mics"], T["src"], rect_poly(r["theta0"]))
ax.annotate("凸部（図は高さ 30 cm の場合）\n位置・形はモデルに教えない", xy=(2.75, 0.27), xytext=(3.45, 2.05), ha="center", fontsize=9, arrowprops=dict(arrowstyle="->", color="k"), zorder=7)
ax.text(2.5, 4.22, "上の壁 β = 0.10 + 0.05 j", ha="center", fontsize=8.5); ax.text(2.5, -0.34, "下の壁 β = 0.01", ha="center", fontsize=8.5)
ax.text(-0.25, 2.0, "左の壁 β = 0.02 + 0.01 j", rotation=90, va="center", ha="center", fontsize=8.5); ax.text(5.25, 2.0, "右の壁 β = 0.03 + 0.03 j", rotation=90, va="center", ha="center", fontsize=8.5)
ax.set_xlim(-0.55, 5.55); ax.set_ylim(-0.55, 4.55); ax.set_title("実験 A・B：矩形 5 × 4 m，下の壁に凸部 1 個，物体なし", fontsize=11); legend(ax, False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
xs = np.linspace(1.4, 3.8, 600)
for a, c in ((0.05, "#9ecae1"), (0.10, "#4292c6"), (0.20, "#2171b5"), (0.30, "#08306b")):
    Tb = make_rect_bump(a); o = np.asarray(Tb["outline"])[Tb["bottom_mask"]]; ax2.plot(o[:, 0], 100*o[:, 1], "-", color=c, lw=1.8, label=f"高さ a = {100*a:.0f} cm")
T0 = make_rect_bump(0.0); o = np.asarray(T0["outline"])[T0["bottom_mask"]]; ax2.plot(o[:, 0], 100*o[:, 1], "-", color="0.5", lw=1.2, label="凸部なし（実験 B の対照）")
ax2.axvspan(2.1, 3.1, color="0.92", zorder=0); ax2.text(2.6, 33, "幅 1.0 m（x = 2.1〜3.1 m）", ha="center", fontsize=9)
ax2.set_xlim(1.4, 3.8); ax2.set_ylim(-3, 36); ax2.set_xlabel("下の壁に沿った位置 x [m]"); ax2.set_ylabel("真値の下の壁の高さ [cm]（室内側が正）"); ax2.grid(alpha=0.25); ax2.legend(fontsize=8.5, loc="upper left")
ax2.set_title("真値の下の壁の形（凸部 ＋ 起伏 ±1 cm）", fontsize=11)
fig.tight_layout(); fig.savefig(HERE/"fig_setup_A_bump.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- C: one object of unknown shape
r = J("06_identification/5-4d_neural_residual/ident_obj_nn_pe4.json"); T = make_rect_obj(); T["objs"] = [["rbox", r["obj_true"]]]
fig, ax = plt.subplots(figsize=(8.6, 6.4)); draw_gate(ax, [[0, 0], [5, 0], [5, 4], [0, 4]]); draw_common(ax, T, r["mics"], T["src"], rect_poly(r["theta0"]), [r["obj0"]])
ax.annotate("角丸箱 0.70 × 0.50 m（剛体）\n形・大きさは教えない", xy=(3.3, 1.15), xytext=(2.0, 2.05), ha="center", fontsize=9, arrowprops=dict(arrowstyle="->", color="k"), zorder=7)
ax.annotate("初期値：半径 0.30 m の円\n（中心は真値から 19 cm ずれ）", xy=(3.75, 0.75), xytext=(4.05, 1.75), ha="center", fontsize=9, color="0.3", arrowprops=dict(arrowstyle="->", color="0.4"), zorder=7)
ax.set_xlim(-0.4, 5.4); ax.set_ylim(-0.4, 4.4); ax.set_title("実験 C：矩形 5 × 4 m ＋ 形を教えない物体 1 個\n（この実験では壁の残差は使わず，物体の残差のみ：物体の輪郭全体に作用）", fontsize=10.5)
H = [Line2D([], [], color=CT, lw=1.8, label="真値の壁（起伏 ±1 cm を含む）"), Patch(fc="0.82", ec=CT, label="真値の物体（剛体）"), Line2D([], [], color=CI, ls="--", lw=1.1, label="モデルに与える初期値（壁・物体の円）"),
     Line2D([], [], color=CS, marker="*", ls="", ms=13, label="音源（位置は既知）"), Line2D([], [], color=CM, marker="x", ls="", ms=8, mew=1.8, label="マイク 10 本（位置は既知）")]
ax.legend(handles=H, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
for im in list(ax.images): im.remove()
for p in list(ax.patches):
    if isinstance(p, plt.Circle) and abs(p.get_radius() - R_IN) < 1e-9: p.remove()
fig.tight_layout(); fig.savefig(HERE/"fig_setup_C_object.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- D: rectangle + two objects
r = J("07_closed_loop/c1_rect/closed_loop_rect_M10.json"); T = make_rect(objs=True)
fig, ax = plt.subplots(figsize=(8.8, 6.6)); draw_gate(ax, [[0, 0], [5, 0], [5, 4], [0, 4]]); draw_common(ax, T, r["mics"], T["src"], rect_poly(r["theta0"]), r["objs0"])
ax.annotate("円柱 半径 0.30 m", xy=(3.6, 3.2), xytext=(2.3, 3.55), ha="center", fontsize=9, arrowprops=dict(arrowstyle="->", color="k"), zorder=7)
ax.annotate("角丸箱 0.70 × 0.50 m", xy=(3.3, 1.15), xytext=(2.2, 2.05), ha="center", fontsize=9, arrowprops=dict(arrowstyle="->", color="k"), zorder=7)
ax.set_xlim(-0.4, 5.4); ax.set_ylim(-0.4, 4.4); ax.set_title("実験 D・E：矩形 5 × 4 m ＋ 形を教えない物体 2 個（マイクは M = 10 の配置）\n物体の初期値はどちらも半径 0.30 m の円（中心は真値から 16〜20 cm ずれ）。物体の残差は輪郭全体に作用", fontsize=10.5); legend(ax, True, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
fig.tight_layout(); fig.savefig(HERE/"fig_setup_D_rect.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- F: L-room + two objects
r = J("07_closed_loop/c2_lroom/closed_loop_lroom_M10.json"); T = make_lroom(objs=True); VL = [[0, 0], [4, 0], [4, 3], [2, 3], [2, 6], [0, 6]]
fig, ax = plt.subplots(figsize=(6.4, 8.6)); draw_gate(ax, VL); draw_common(ax, T, r["mics"], T["src"], lroom_poly(r["theta0"]), r["objs0"])
ax.annotate("凹角 (2, 3)\n楔基底を置く", xy=(2.0, 3.0), xytext=(3.2, 3.75), ha="center", fontsize=9, arrowprops=dict(arrowstyle="->", color="k"), zorder=7)
ax.annotate("円柱 半径 0.30 m", xy=(1.0, 4.9), xytext=(1.0, 5.55), ha="center", fontsize=9, arrowprops=dict(arrowstyle="->", color="k"), zorder=7)
ax.annotate("角丸箱 0.70 × 0.50 m", xy=(2.9, 1.35), xytext=(2.6, 2.35), ha="center", fontsize=9, arrowprops=dict(arrowstyle="->", color="k"), zorder=7)
ax.set_xlim(-0.4, 4.4); ax.set_ylim(-0.4, 6.4); ax.set_title("実験 F：L 形（4 × 6 m から右上 2 × 3 m を除く）＋ 形を教えない物体 2 個（M = 10 の配置）\n物体の初期値はどちらも半径 0.30 m の円（中心は真値から 16〜20 cm ずれ）。物体の残差は輪郭全体に作用", fontsize=10); legend(ax, True, loc="upper left", bbox_to_anchor=(1.02, 1.0))
fig.tight_layout(); fig.savefig(HERE/"fig_setup_F_lroom.png", dpi=130, bbox_inches="tight"); plt.close(fig)
print("saved 4 setup figures")

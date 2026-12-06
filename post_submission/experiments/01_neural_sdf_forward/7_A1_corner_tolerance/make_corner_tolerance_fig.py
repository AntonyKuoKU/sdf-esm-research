# Figure for A1: (a)-(d) BVP loss vs fillet radius per room (one line per frequency), with the real rounding of the
# learned nets marked; (e) the amplification law: wall error RMS of the learned nets' collocation set vs BVP
# (net collocation + true sources) at 300/500/1000 Hz, with the exact-SDF bound and a -20 dB/decade guide.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import sys, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager, gridspec
HERE = Path(__file__).resolve().parent
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
T = json.loads((HERE/"corner_tolerance.json").read_text())["rows"]; D = json.loads((HERE/"learn_decomp_v2.json").read_text()); G = json.loads((HERE/"corner_gap_v2.json").read_text())
L = json.loads((EXP/"01_neural_sdf_forward"/"6_G1_room_gallery"/"gallery_learn_v2.json").read_text())["rows"]
rooms = [k for k in ["rect", "hexagon", "triangle", "star5_r0.5"] if k in T]; freqs = ["100", "300", "500", "700", "1000"]
FC = {"100": "#9a9892", "300": "#1baf7a", "500": "#2a78d6", "700": "#e3a008", "1000": "#e34948"}
LAB = {"circle": "円", "ellipse": "楕円", "rounded_rect": "角丸矩形", "rect": "矩形 90°", "triangle": "正三角形 60°", "hexagon": "正六角形 120°", "lroom": "L 形", "cross": "十字", "star5_r0.5": "5 角星 53°", "star5_r0.6": "5 角星 69°"}
fig = plt.figure(figsize=(17, 10), facecolor=BG); gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.5, wspace=0.3, left=0.05, right=0.99, top=0.9, bottom=0.08)
for i, rk in enumerate(rooms):
    ax = fig.add_subplot(gs[0, i]); ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    rad = sorted(T[rk]["radii"], key=float); xs = [float(r) for r in rad]
    for f in freqs:
        y = [T[rk]["radii"][r]["freqs"][f]["bvp_refl_dB"] - T[rk]["radii"][r]["freqs"][f]["true_bvp"] if f in T[rk]["radii"][r]["freqs"] else np.nan for r in rad]
        ax.plot(xs, y, "-o", color=FC[f], ms=4, lw=1.4, label=f"{f} Hz")
    ang = T[rk]["convex_deg"][0]; gap = [g["gap_mm"] for g in G.get(rk, {}).get("twostage", []) if g["gap_mm"] is not None]
    if gap: ax.axvspan(min(gap), max(gap), color="#2a78d6", alpha=0.15, lw=0); ax.text(max(gap)*1.1, ax.get_ylim()[1]*0.9 if ax.get_ylim()[1] > 0 else 1, "2 段学習の丸まり", fontsize=8.5, color="#2a78d6")
    gi = [g["gap_mm"] for g in G.get(rk, {}).get("igr", []) if g["gap_mm"] is not None]
    if gi: ax.axvline(np.mean(gi), color="#9a9892", lw=1.2, ls="--"); ax.text(np.mean(gi)*1.05, 0.5, "1 段", fontsize=8.5, color="#6f6e6a")
    ax.set_xscale("symlog", linthresh=0.5); ax.set_xticks([0, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0", "0.5", "1", "2", "4", "8"])
    ax.set_xlabel("凸角のフィレット半径 R (mm)"); ax.set_ylabel("BVP の損失 (dB)" if i == 0 else ""); ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title(f"({'abcd'[i]}) {T[rk]['label']}：角の丸まり → 損失（真の SDF）", loc="left", fontsize=10.5)
    if i == 0: ax.legend(fontsize=8.5, frameon=False, loc="upper left")
# (e) amplification law
ax = fig.add_subplot(gs[1, :2]); ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
MK = {"300": "s", "500": "o", "1000": "^"}
for key, r in D.items():
    rk, f = key.split("@"); e = r["col_err_rms_mm"]
    ax.scatter([e], [r["net col+normal, true ES"]], marker=MK.get(f, "o"), s=42, color=FC.get(f, INK2), zorder=3)
    ax.scatter([e], [r["all true"]], marker=MK.get(f, "o"), s=42, facecolors="none", edgecolors=FC.get(f, INK2), zorder=2)
    ax.plot([e, e], [r["all true"], r["net col+normal, true ES"]], color=FC.get(f, INK2), lw=0.6, alpha=0.5)
    if f == "500": ax.annotate(LAB[rk], (e, r["net col+normal, true ES"]), fontsize=8, xytext=(4, -3), textcoords="offset points", color=INK2)
ee = np.array([1e-3, 1.0]); ax.plot(ee, -30 + 20*np.log10(ee), color=INK2, lw=1, ls="--"); ax.text(0.002, -30 + 20*np.log10(0.002) + 3, "−30 + 20 log₁₀(ε / 1 mm)", fontsize=9, color=INK2)
ax.set_xscale("log"); ax.set_xlabel("学習 SDF の壁の誤差 ε（配置点での RMS，mm）"); ax.set_ylabel("BVP (dB)")
ax.set_title("(e) 増幅則：学習 SDF の壁の誤差 → BVP", loc="left", fontsize=10.5)
ax.text(0.02, 0.04, "塗り = 学習 SDF の配置点 ＋ 真の音源位置　白抜き = 真の SDF の上限\n■ 300 Hz　● 500 Hz　▲ 1000 Hz", transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
# (f) decomposition bars at 500 Hz
ax = fig.add_subplot(gs[1, 2:]); ax.set_facecolor(BG); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
order = [k for k in ["circle", "ellipse", "rounded_rect", "rect", "triangle", "hexagon", "lroom", "cross", "star5_r0.5", "star5_r0.6"] if f"{k}@500" in D]
cases = [("all true", "#52514e", "真の SDF"), ("true col, net ES", "#9a9892", "音源位置だけ学習"), ("net col+normal, true ES", "#2a78d6", "配置点・法線だけ学習"), ("all net", "#e34948", "すべて学習")]
xx = np.arange(len(order)); w = 0.2
for j, (c, col, name) in enumerate(cases): ax.bar(xx + (j - 1.5)*w, [D[f"{k}@500"][c] for k in order], w, color=col, label=name)
ax.set_xticks(xx); ax.set_xticklabels([LAB[k] for k in order], rotation=35, ha="right", fontsize=9); ax.set_ylabel("BVP (dB)"); ax.legend(fontsize=8.5, frameon=False, loc="lower right", ncol=2)
ax.set_title("(f) 損失の内訳（500 Hz）：どの部分を学習 SDF に置き換えると落ちるか", loc="left", fontsize=10.5)
fig.suptitle("凸角の丸まり（≤ 2 mm）は効かない：壁全体の 0.01 mm 級の誤差が BVP を決める", x=0.05, y=0.97, ha="left", fontsize=13)
fig.savefig(HERE/"fig_corner_tolerance.png", dpi=150, facecolor=BG); print("saved")

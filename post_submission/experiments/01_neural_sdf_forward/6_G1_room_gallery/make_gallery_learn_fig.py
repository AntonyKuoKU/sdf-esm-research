# Figure for gallery step 2 (learned SDFs): geometry errors per room (1-stage vs two-stage), corner rounding,
# re-entrant corner detection error, and the forward gap (learned - true upper bound) vs frequency.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager, gridspec
HERE = Path(__file__).resolve().parent
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
tag = sys.argv[1] if len(sys.argv) > 1 else ""
R = json.loads((HERE/f"gallery_learn{tag}.json").read_text()); rows = R["rows"]; freqs = [f"{f:.0f}" for f in R["args"]["freqs"]]
ORDER = ["circle", "ellipse", "rounded_rect", "rect", "triangle", "hexagon", "lroom", "cross", "star5_r0.5", "star5_r0.6"]
order = [k for k in ORDER if k in rows and "twostage" in rows[k]["variants"]]
GROUP = {"circle": 0, "ellipse": 0, "rounded_rect": 0, "rect": 1, "triangle": 1, "hexagon": 1, "lroom": 2, "cross": 2, "star5_r0.5": 2, "star5_r0.6": 2}
GC = {0: "#1baf7a", 1: "#2a78d6", 2: "#e34948"}; LS = {"circle": "-", "ellipse": "--", "rounded_rect": ":", "rect": "-", "triangle": "--", "hexagon": ":", "lroom": "-", "cross": "--", "star5_r0.5": ":", "star5_r0.6": "-."}
lab = {k: rows[k]["label"] for k in order}; x = np.arange(len(order)); xf = np.arange(len(freqs))
fig = plt.figure(figsize=(17, 15), facecolor=BG)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.28, left=0.05, right=0.99, top=0.95, bottom=0.08)
def bars(ax, key, ttl, ylab, log=False, sub=None):
    for j, (v, c, name) in enumerate((("igr", "#9a9892", "1 段（純 IGR，PE なし）"), ("twostage", "#2a78d6", "2 段（＋PE4 残差，法線射線）"))):
        vals = [(sub(rows[k]["variants"][v]["geom"]) if sub else rows[k]["variants"][v]["geom"][key]) if v in rows[k]["variants"] else np.nan for k in order]
        ax.bar(x + (j - 0.5)*0.38, vals, 0.38, color=c, label=name)
    ax.set_xticks(x); ax.set_xticklabels([lab[k].split("（")[0] for k in order], fontsize=8.5, rotation=35, ha="right"); ax.set_ylabel(ylab); ax.set_title(ttl, loc="left", fontsize=10.5)
    ax.set_facecolor(BG); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    if log: ax.set_yscale("log")
a1 = fig.add_subplot(gs[0, 0]); bars(a1, "zero_rms_mm", "(a) 零等値面の誤差 RMS", "mm", log=True); a1.legend(fontsize=8.5, frameon=False, loc="upper left")
a2 = fig.add_subplot(gs[0, 1]); bars(a2, "normal_rms_deg", "(b) 法線の誤差 RMS", "deg", log=True)
a3 = fig.add_subplot(gs[0, 2]); bars(a3, "offset_rms_mm", "(c) オフセット等値面（δ = 6.9 cm）の誤差 RMS", "mm", log=True)
a4 = fig.add_subplot(gs[1, 0]); bars(a4, None, "(d) 凸角の丸まり：真の角から零等値面までの最大距離", "mm", sub=lambda g: max(g["corner_gap_convex_mm"], default=np.nan))
a5 = fig.add_subplot(gs[1, 1]); bars(a5, None, "(e) 再入角の丸まり（同上）", "mm", sub=lambda g: max(g["corner_gap_reentrant_mm"], default=np.nan))
a6 = fig.add_subplot(gs[1, 2]); bars(a6, None, "(f) 検出した再入角の位置誤差（最大；× = 誤対応）", "mm", sub=lambda g: (lambda e: np.nan if not e else min(25.0, max(e)))([m["pos_err_mm"] for m in g["reentrant_match"] if m]))
for i, k in enumerate(order):
    for j, v in enumerate(("igr", "twostage")):
        g = rows[k]["variants"].get(v, {}).get("geom")
        if g and g["n_reentrant_true"] and (g["n_reentrant_detected"] != g["n_reentrant_true"] or any(m is None or m["pos_err_mm"] > 25 for m in g["reentrant_match"])):
            a6.text(i + (j - 0.5)*0.4, 25.5, "×", ha="center", va="bottom", fontsize=11, color=["#8c8c8c", "#1f77d0"][j])
a6.set_ylim(0, 29)
for ax, v, ttl in ((fig.add_subplot(gs[2, 0]), "igr", "(g) 1 段：BVP の差（学習 − 真の上限）"), (fig.add_subplot(gs[2, 1]), "twostage", "(h) 2 段：BVP の差（学習 − 真の上限）")):
    ax.set_facecolor(BG); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for k in order:
        fr = rows[k]["variants"].get(v, {}).get("freqs", {})
        y = [(fr[f].get("fine+wedge", fr[f]["fine"])["bvp_refl_dB"] - fr[f]["true_bvp"]) if f in fr else np.nan for f in freqs]
        ax.plot(xf, y, LS[k], color=GC[GROUP[k]], marker="o", ms=4, lw=1.4, label=lab[k])
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(xf); ax.set_xticklabels([f + " Hz" for f in freqs]); ax.set_ylabel("ΔNMSE (dB)"); ax.set_title(ttl, loc="left", fontsize=10.5)
    if v == "igr": ax.legend(fontsize=8, frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.16))
ax = fig.add_subplot(gs[2, 2]); ax.set_facecolor(BG); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for k in order:
    fr = rows[k]["variants"]["twostage"]["freqs"]
    y = [(fr[f].get("fine+wedge", fr[f]["fine"])["est_median_dB"] - fr[f]["true_est"]) if f in fr else np.nan for f in freqs]
    ax.plot(xf, y, LS[k], color=GC[GROUP[k]], marker="o", ms=4, lw=1.4)
ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(xf); ax.set_xticklabels([f + " Hz" for f in freqs]); ax.set_ylabel("ΔNMSE (dB)"); ax.set_title("(i) 2 段：推定モード（M = 10）の差", loc="left", fontsize=10.5)
fig.suptitle("空の部屋 10 形状を点雲だけから neural SDF で学習：幾何誤差と，真の SDF の上限との差", x=0.05, y=0.985, ha="left", fontsize=13)
fig.savefig(HERE/f"fig_gallery_learn{tag}.png", dpi=150, facecolor=BG); print("saved")

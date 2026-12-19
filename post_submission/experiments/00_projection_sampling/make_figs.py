# Figure of the geometry-layer verification: (a) layer comparison, (b) sampling-phase sweep, (c) estimation mode.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
HERE = Path(__file__).resolve().parent
ps = json.loads((HERE / "phase_sweep.json").read_text()); es = json.loads((HERE / "estimation_check.json").read_text())
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
cases = [("lroom", 0.01, "L 形，損失 0.01"), ("lroom", 0.001, "L 形，損失 0.001"), ("pillar", 0.01, "柱，損失 0.01"), ("pillar", 0.001, "柱，損失 0.001")]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="#fcfcfb", gridspec_kw=dict(width_ratios=[1.25, 1, 0.9]))
for ax in axes: ax.set_facecolor("#fcfcfb"); ax.grid(True, axis="x" if ax is axes[0] else "y", color=GRID, lw=0.8); ax.set_axisbelow(True)

# (a) layer comparison: NMSE per layer, rows = cases
ax = axes[0]; y0 = np.arange(len(cases))[::-1]
style = {"contour g=0.005": (BLUE, "o", "contourpy 格子幅 0.005"), "contour g=0.0025": (BLUE, "s", "contourpy 格子幅 0.0025"),
         "proj-loop g=0.02": (ORANGE, "o", "射影・ループ全体で 1 起点"), "proj-corner g=0.04": (AQUA, "D", "射影・角で分割（0.04/0.02/0.01 が重なる）"),
         "proj-corner g=0.02": (AQUA, "D", None), "proj-corner g=0.01": (AQUA, "D", None)}
for yi, (room, loss, lab) in zip(y0, cases):
    rows = ps[room][f"layers_loss{loss}"]
    for r in rows:
        c, m, _ = style[r["layer"]]
        ax.plot(r["nmse_refl_dB"], yi, m, color=c, ms=8, mec="#fcfcfb", mew=1.2, zorder=3)
    pc = [r["nmse_refl_dB"] for r in rows if r["layer"].startswith("proj-corner")]
    ax.annotate(f"{pc[0]:.2f}", (pc[0], yi), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
ax.set_yticks(y0); ax.set_yticklabels([c[2] for c in cases]); ax.set_xlabel("BVP 反射場 NMSE (dB，低いほど良い)")
ax.set_title("(a) 幾何層の比較（音源間隔 λ/4，配置点 λ/5，FEM 参照）", loc="left", fontsize=11)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=c, marker=m, ls="", ms=7, label=l) for k, (c, m, l) in style.items() if l],
          loc="lower left", fontsize=8.5, frameon=False)

# (b) phase sweep: degradation relative to symmetric sampling
ax = axes[1]; cols = [BLUE, ORANGE, AQUA, YELLOW]
for (room, loss, lab), c in zip(cases, cols):
    sw = ps[room][f"phase_loss{loss}"]; st = np.array([r["stagger"] for r in sw]); v = np.array([r["nmse_refl_dB"] for r in sw])
    ref = np.mean(v[np.abs(st) < 0.1]); d = v - ref
    ax.plot(st, d, "-", color=c, lw=2, zorder=3); ax.plot(st, d, "o", color=c, ms=5, mec="#fcfcfb", mew=1, zorder=4)
    ax.annotate(lab, (st[-1], d[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=c)
ax.axhline(0, color=INK2, lw=0.8); ax.set_xlim(-0.5, 0.75); ax.set_xticks([-0.45, -0.25, 0, 0.25, 0.45])
ax.set_xlabel("標本化の位相（壁に沿った移動 / 間隔）\n0 = 壁に対して対称，±0.5 = 点が角に乗る")
ax.set_ylabel("対称な標本化からの NMSE の変化 (dB)"); ax.set_title("(b) 標本化の位相の掃引（射影・角で分割）", loc="left", fontsize=11)
ax.text(-0.47, ax.get_ylim()[1]*0.92, "配置点が角から 1.6 mm", fontsize=8, color=INK2, va="top"); 

# (c) estimation mode, 20 seeds
ax = axes[2]; rng = np.random.default_rng(0)
layers = [("contour g=0.005", BLUE, "contourpy 0.005"), ("proj-corner g=0.02", AQUA, "射影・角で分割")]
xt = []
for i, room in enumerate(("lroom", "pillar")):
    for j, (key, c, lab) in enumerate(layers):
        x = i*3 + j; vals = np.array([s["nmse_total_dB"] for s in es[room][key]["seeds"]])
        ax.plot(x + rng.uniform(-0.18, 0.18, len(vals)), vals, "o", color=c, ms=5, alpha=0.55, mec="none", zorder=3)
        ax.hlines(np.median(vals), x - 0.3, x + 0.3, color=c, lw=2.5, zorder=4)
        ax.annotate(f"{np.median(vals):.1f}", (x + 0.34, np.median(vals)), fontsize=8.5, color=INK2, va="center")
        xt.append((x, "L 形" if room == "lroom" else "柱"))
ax.set_xticks([0.5, 3.5]); ax.set_xticklabels(["L 形", "柱"]); ax.set_xlim(-0.8, 5.2)
ax.set_ylabel("全音場 NMSE (dB)，M=10，SNR 30 dB，20 seeds"); ax.set_title("(c) 推定モード：点 = seed，線 = 中央値", loc="left", fontsize=11)
ax.legend(handles=[Line2D([], [], color=c, marker="o", ls="", ms=6, label=l) for _, c, l in layers], loc="upper right", fontsize=8.5, frameon=False)
fig.suptitle("射影サンプリング幾何層 vs contourpy 幾何層（2026-10-07）", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(HERE / "fig_geometry_layer.png", dpi=170); print("saved", HERE / "fig_geometry_layer.png")

# S3 figure: TD-peak initialisation -> block NM ladder -> backward elimination (room + features known, 8 sources, M = 10)
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, sys, re, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); from scene import room_outline, obj_outline, TRUE
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_T, C_E, C_P, C_U, C_D = "#1baf7a", "#e34948", "#eb6834", "#2a78d6", "#9a9892"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
R = json.loads((HERE/"s3_td_init.json").read_text()); st = R["stages"]; SRCS = [(1.1, 1.4), (4.3, 3.3), (2.4, 1.9), (0.8, 3.2), (4.4, 0.6), (0.7, 0.7), (2.6, 3.5), (4.5, 2.0)]
def draw(ax, sc, color, lw, ls="-", label=None, fill=False):
    o = room_outline(sc["room"], sc.get("feats", [])); ax.plot(*np.vstack([o, o[:1]]).T, color=color, lw=lw, ls=ls, label=label)
    for k, p in sc.get("objs", []):
        h = obj_outline(k, p); ax.plot(*np.vstack([h, h[:1]]).T, color=color, lw=lw, ls=ls)
        if fill: ax.fill(h[:, 0], h[:, 1], color=color, alpha=0.08)
fig = plt.figure(figsize=(19, 7.2), facecolor=BG); gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1.0], wspace=0.25)
# (a) init at peaks
ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor(BG); ax.set_aspect("equal")
draw(ax, TRUE, C_T, 3.0, label="真のシーン", fill=True)
for p in R["peaks"]: ax.plot(*p, "o", mfc="none", mec=C_P, mew=2, ms=16)
draw(ax, st[0]["scene"], C_P, 1.3, "--", label="初期値：位相微分マップの上位ピークに r 22 cm の円柱")
for s in SRCS: ax.plot(*s, marker="*", color=C_U, ms=11, ls="none")
ax.plot([], [], marker="*", color=C_U, ms=11, ls="none", label="音源 8 か所"); ax.set_xlim(-0.4, 5.4); ax.set_ylim(-0.4, 4.4); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.set_title(f"(a) 初期値（補完 {st[0]['completion_mean_dB']:.1f} dB）", loc="left"); ax.legend(loc="upper left", fontsize=8.5, frameon=False, bbox_to_anchor=(0, -0.1), ncol=1)
# (b) final
ax = fig.add_subplot(gs[0, 1]); ax.set_facecolor(BG); ax.set_aspect("equal")
draw(ax, TRUE, C_T, 3.0, label="真のシーン", fill=True); draw(ax, st[-1]["scene"], C_E, 1.8, label="最終（NM 階段 500→700→1000 Hz，後退消去後）")
mid = [e for e in st if e["tag"].startswith("ladder 3")]
if mid: draw(ax, mid[0]["scene"], C_D, 1.0, ":", label="後退消去の前")
for s in SRCS: ax.plot(*s, marker="*", color=C_U, ms=11, ls="none")
ax.set_xlim(-0.4, 5.4); ax.set_ylim(-0.4, 4.4); ax.set_xlabel("x (m)"); ax.set_title(f"(b) 最終（補完 {st[-1]['completion_mean_dB']:.1f} dB，上限 {R['upper']:.1f}）", loc="left"); ax.legend(loc="upper left", fontsize=8.5, frameon=False, bbox_to_anchor=(0, -0.1))
# (c) stage completion + text
ax = fig.add_subplot(gs[0, 2]); ax.set_facecolor(BG); ax.grid(True, axis="y", color=GRID); ax.set_axisbelow(True)
labels = ["初期" if e["tag"].startswith("init") else ("消去後" if e["tag"].startswith("after") else e["tag"].split(" @")[0].replace("ladder ", "階段")) for e in st]
vals = [e["completion_mean_dB"] for e in st]; ax.bar(range(len(st)), vals, color=[C_P] + [C_E]*(len(st) - 1), width=0.65)
ax.axhline(R["upper"], color=C_T, lw=2, label=f"上限：真のシーン {R['upper']:.1f}"); ax.axhline(R["room_only"], color=INK2, lw=1, ls=":", label=f"部屋＋凹凸のみ {R['room_only']:.1f}")
for i, v in enumerate(vals): ax.text(i, v - 0.6, f"{v:.1f}", ha="center", va="top", fontsize=9)
ax.set_xticks(range(len(st))); ax.set_xticklabels(labels, fontsize=9); ax.set_ylabel("補完 NMSE (dB)，8 音源 × 500/700/1000 Hz 平均"); ax.set_title("(c) 段階ごとの補完精度", loc="left"); ax.legend(frameon=False, fontsize=9, loc="lower right")
ax.set_ylim(min(vals + [R["upper"]]) - 4, 2)
fig.suptitle("S3：部屋＋凹凸は既知。音源 8 か所 × マイク 10 本の位相微分マップのピークを初期値に，物体（個数未知）をブロック NM の階段で精緻化し，寄与の小さい物体を後退消去", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.savefig(HERE/"fig_s3.png", dpi=150, bbox_inches="tight", facecolor=BG); print("saved fig_s3.png")

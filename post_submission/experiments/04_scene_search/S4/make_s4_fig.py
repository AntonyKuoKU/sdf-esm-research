# S4 figure: (a) TD map with centroid candidates, (b) truth vs final, (c) per-stage hits and completion
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, sys, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); from scene import room_outline, obj_outline, TRUE
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_T, C_E, C_P, C_U, C_D = "#1baf7a", "#e34948", "#eb6834", "#2a78d6", "#9a9892"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
tag = sys.argv[1] if len(sys.argv) > 1 else ""
R = json.loads((HERE/f"s4{tag}.json").read_text()); st = R["stages"]; D = np.load(HERE/f"s4_tdmap{tag}.npz"); SRCS = [(1.1, 1.4), (4.3, 3.3), (2.4, 1.9), (0.8, 3.2), (4.4, 0.6), (0.7, 0.7), (2.6, 3.5), (4.5, 2.0)]
def draw(ax, sc, color, lw, ls="-", label=None, fill=False):
    o = room_outline(sc["room"], sc.get("feats", [])); ax.plot(*np.vstack([o, o[:1]]).T, color=color, lw=lw, ls=ls, label=label)
    for k, p in sc.get("objs", []):
        h = obj_outline(k, p); ax.plot(*np.vstack([h, h[:1]]).T, color=color, lw=lw, ls=ls)
        if fill: ax.fill(h[:, 0], h[:, 1], color=color, alpha=0.08)
fig = plt.figure(figsize=(19, 7.2), facecolor=BG); gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1.0], wspace=0.25)
ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor(BG); ax.set_aspect("equal"); I = D["total"].reshape(tuple(D["shape"]))
ax.pcolormesh(D["xs"], D["ys"], I, cmap="RdBu_r", vmin=-np.max(np.abs(I)), vmax=np.max(np.abs(I)), shading="auto")
ax.contour(D["xs"], D["ys"], I, levels=[0.35*I.max()], colors=[C_P], linewidths=1.2)
draw(ax, TRUE, C_T, 2.5)
for c in R["candidates"]: ax.plot(*c, "x", color=INK, ms=11, mew=2.5)
ax.plot([], [], "x", color=INK, ms=9, mew=2, label="候補 = 正の領域（橙の等高線，最大の 35 %）の重心")
for s in SRCS: ax.plot(*s, marker="*", color=C_U, ms=10, ls="none")
ax.set_xlim(-0.4, 5.4); ax.set_ylim(-0.4, 4.4); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title("(a) 位相微分マップ（8 音源 × 300/500/700 Hz）と候補", loc="left"); ax.legend(loc="upper left", fontsize=8.5, frameon=False, bbox_to_anchor=(0, -0.1))
ax = fig.add_subplot(gs[0, 1]); ax.set_facecolor(BG); ax.set_aspect("equal")
draw(ax, TRUE, C_T, 3.0, label="真のシーン", fill=True); draw(ax, st[0]["scene"], C_D, 1.0, ":", label="局所格子＋NM で組み立てた初期シーン"); draw(ax, st[-1]["scene"], C_E, 1.8, label="最終（同時 NM，後退消去後）")
for s in SRCS: ax.plot(*s, marker="*", color=C_U, ms=10, ls="none")
ax.set_xlim(-0.4, 5.4); ax.set_ylim(-0.4, 4.4); ax.set_xlabel("x (m)"); ax.set_title(f"(b) 最終：一致 {st[-1]['hits']}/3，物体数 {st[-1]['n_obj']}，補完 {st[-1]['completion_mean_dB']:.1f} dB（上限 {R['upper']:.1f}）", loc="left"); ax.legend(loc="upper left", fontsize=8.5, frameon=False, bbox_to_anchor=(0, -0.1))
ax = fig.add_subplot(gs[0, 2]); ax.set_facecolor(BG); ax.grid(True, axis="y", color=GRID); ax.set_axisbelow(True)
def _lab(e):
    t = e["tag"]
    if t.startswith("assembled"): return "局所格子\n組立"
    if t.startswith("after"): return "後退消去\n後"
    n = t.split(" @")[1].count(",") + 1
    return f"同時 NM\n{n} 周波数"
labels = [_lab(e) for e in st]
x = np.arange(len(st)); ax.bar(x - 0.2, [e["hits"] for e in st], 0.4, color=C_T, label="一致した真の物体数（中心 < 10 cm，寸法 < 5 cm）"); ax.bar(x + 0.2, [e["n_obj"] for e in st], 0.4, color=C_D, label="推定した物体の数")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5); ax.set_ylim(0, 7); ax.set_ylabel("個数")
ax2 = ax.twinx(); ax2.plot(x, [e["completion_mean_dB"] for e in st], "o-", color=C_E, label="補完 NMSE (dB)"); ax2.axhline(R["upper"], color=C_E, ls="--", lw=1); ax2.set_ylabel("補完 NMSE (dB)", color=C_E); ax2.set_ylim(R["upper"] - 4, 3)
for e_, xi in zip(st, x):
    for m in e_["match"]:
        pass
ax.set_title("(c) 段階ごとの一致数と補完（2 周波数 = 500/700，3 = +1000 Hz）", loc="left", fontsize=10); h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5, frameon=False, bbox_to_anchor=(0, -0.18))
fig.suptitle("S4：S3 の 3 改良 — 候補 = マップの正領域の重心，各候補の周りで局所格子（±40 cm，10 cm，r 20/30 cm）→ NM，評価は物体ごとの一致（部屋＋凹凸既知，音源 8 × マイク 10）", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.savefig(HERE/f"fig_s4{tag}.png", dpi=150, bbox_inches="tight", facecolor=BG); print(f"saved fig_s4{tag}.png")

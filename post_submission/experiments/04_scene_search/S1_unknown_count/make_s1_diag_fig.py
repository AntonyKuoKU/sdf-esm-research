# S1 diagnostic figure: why greedy one-object-at-a-time fails. Numbers from test_s1_rank.py runs (2026-10-21, seed 0,
# TRUE room in the model, no objects / features; disc candidates r = 25 cm on a 30 cm grid).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path
HERE = Path(__file__).resolve().parent
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_T, C_E, C_A = "#1baf7a", "#e34948", "#2a78d6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
# (label, J room-only, [J with each true object alone], best phantom J, J all true)
D = [("M10\n200 Hz", -27.6, [-28.2, -29.8, -27.2], -30.4, -38.5), ("M10\n300 Hz", -30.1, [-30.3, -29.8, -41.2], -34.0, -47.7), ("M10\n200+300", -28.5, [-29.1, -29.7, -30.0], -31.5, -41.2),
     ("M10\n300+500", -29.6, [-30.9, -31.5, -33.7], -33.0, -50.2), ("M10\n500 Hz", -29.3, [-31.7, -34.1, -31.1], -34.8, -55.1), ("M10\n500/700/1000", -31.9, [-34.2, -35.4, -34.1], -35.5, -58.0),
     ("M10\n300〜1000\n(8 周波数)", -32.3, [-34.2, -33.5, -36.4], -34.6, -54.0), ("M16\n200 Hz", -17.3, [-22.3, -18.3, -19.5], -21.5, -41.0), ("M16\n300+500", -22.5, [-22.7, -24.9, -25.1], -25.4, -44.6),
     ("M20\n500 Hz", -19.2, [-20.1, -24.4, -20.7], -23.4, -40.6), ("M20\n500/700/1000", -22.3, [-23.8, -26.3, -24.0], -24.8, -44.9)]
fig, ax = plt.subplots(figsize=(15, 6), facecolor=BG); ax.set_facecolor(BG); ax.grid(True, axis="y", color=GRID); ax.set_axisbelow(True)
x = np.arange(len(D)); w = 0.18
for j, name in enumerate(["円柱 r30（真）", "円柱 r22（真）", "角丸箱（真）"]):
    ax.bar(x - 1.5*w + j*w, [d[1] - d[2][j] for d in D], w, color=C_T, alpha=0.45 + 0.25*j, label=f"真の物体を 1 個だけ入れたときの残差改善：{name}")
ax.bar(x + 1.5*w, [d[1] - d[3] for d in D], w, color=C_E, label="格子上の最良候補（真の物体ではない位置）の改善")
ax.plot(x, [d[1] - d[4] for d in D], "o--", color=C_A, label="全部の真の構造を入れたときの改善（到達可能な総量）")
ax.set_xticks(x); ax.set_xticklabels([d[0] for d in D], fontsize=9.5); ax.set_ylabel("あてはめ残差 J の改善 (dB)，部屋のみのモデルに対して"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
ax.set_title("S1 診断：真の部屋を与えても，物体を 1 個ずつ足す基準では真の物体が選ばれない（真の物体 1 個の改善 0.5〜5 dB は幻影候補と同程度，残りの構造の残差が支配的）", loc="left", fontsize=11.5, fontweight="bold")
fig.savefig(HERE/"fig_s1_diag.png", dpi=150, bbox_inches="tight", facecolor=BG); print("saved")

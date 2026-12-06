import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG = "#fcfcfb"
from rooms_real import REAL, ORDER, BETA_SET
cols = ["#1baf7a", "#2a78d6", "#e34948", "#e3a008", "#8e5bd1", "#52514e"]
fig, axs = plt.subplots(1, 3, figsize=(17, 6.2), facecolor=BG)
for ax, rk in zip(axs, ORDER):
    R = REAL[rk](); out, wid = R["outline"], R["wall_id"]
    for i in sorted(set(wid)):
        m = wid == i; ax.plot(out[m, 0], out[m, 1], ".", ms=2, color=cols[i % 6], label=f"壁 {i}: β = {R['betas'][i]:.3g}")
    for h in R["holes"]: hh = np.vstack([h, h[:1]]); ax.fill(hh[:, 0], hh[:, 1], color="#d9d8d4", ec="#52514e", lw=1)
    ax.plot(*R["src"], "k*", ms=12)
    # wobble, exaggerated x10 in an inset-like second trace
    if R["base"]["kind"] == "poly":
        V = np.array(R["base"]["verts"]); VV = np.vstack([V, V[:1]]); ax.plot(VV[:, 0], VV[:, 1], "--", color="#9a9892", lw=0.8, label="基準の多角形")
    ax.set_aspect("equal"); ax.set_facecolor(BG); ax.set_title(f"{R['label']}", loc="left", fontsize=10.5); ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_xlabel("m"); ax.set_ylabel("m")
fig.suptitle("第 4 章の「現実的な部屋」3 間：壁の起伏 ±1 cm（相関 30 cm），剛な物体 2，壁ごとの比アドミタンス β；★ 音源", x=0.03, y=0.98, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE/"fig_rooms_real.png", dpi=150, facecolor=BG); print("saved")

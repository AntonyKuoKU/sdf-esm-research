# Overfitting curve for the neural wall residual: geometry error and completion vs training step,
# with the data objective J crossing the level of the TRUE geometry (discrepancy principle).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
HERE = Path(__file__).resolve().parent
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C = {"curve": "#e34948", "curve_fine": "#2a78d6", "curve_lowprior": "#eda100", "curve_pe6": "#6b6b6b"}; LAB = {"curve": "基準（ESM λ/4，事前分布 0.01，PE 4 oct，幅 64）", "curve_fine": "求解器を細かく（ESM λ/6）", "curve_lowprior": "事前分布を弱く（0.001）", "curve_pe6": "網の表現力を上げる（PE 6 oct，幅 128）"}
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
runs = {k: json.loads((HERE/f"x2_seed0_{k}.json").read_text()) for k in ("curve", "curve_fine", "curve_lowprior", "curve_pe6") if (HERE/f"x2_seed0_{k}.json").exists()}
JTRUE = {"curve": [-37.9, -35.6, -43.3], "curve_fine": [-39.1, -43.4, -44.8]}   # J at the true geometry, seed 0
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), facecolor=BG)
for ax in axes: ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlabel("学習ステップ（150 歩ごとに 500 → +700 → +1000 Hz）")
for k, J in runs.items():
    ev = [e for e in J["evals"] if "step" in e]; st = [e["step"] for e in ev]
    axes[0].plot(st, [e["profile_rms_mm"] for e in ev], "-o", color=C[k], ms=5, mec=BG, lw=1.8, label=LAB[k])
    
    axes[1].plot(st, [e["completion_mean_dB"] for e in ev], "-o", color=C[k], ms=5, mec=BG, lw=1.8, label=LAB[k])
    axes[2].plot(st, [e["J_dB"][2] for e in ev], "-o", color=C[k], ms=5, mec=BG, lw=1.8, label=LAB[k] + "：J（1 kHz）")
    if k in JTRUE: axes[2].axhline(JTRUE[k][2], color=C[k], lw=1.2, ls=":", label=LAB[k] + "：真の幾何での J（1 kHz）")
for ax in axes[:1]: ax.set_yscale("log")
axes[0].set_ylabel("凸部輪郭の誤差 RMS (mm)"); axes[0].set_title("(a) 幾何誤差の推移（単調に減少：U 字の過学習ではない）", loc="left"); axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
axes[1].set_ylabel("補完 NMSE (dB)，3 周波数平均"); axes[1].set_title("(b) 補完精度の推移", loc="left"); axes[1].legend(frameon=False, fontsize=9)
axes[2].set_ylabel("データ目的関数 J (dB)"); axes[2].set_ylim(-52, -14); axes[2].set_title("(c) 目的関数 J（1 kHz）：真の幾何の水準（点線）を早期に下回る", loc="left"); axes[2].legend(frameon=False, fontsize=7.5, loc="upper right")
fig.suptitle("自由形状の残差の偏りはどこから来るか：雑音・事前分布・求解器・網の容量を変えても消えない → 目的関数と観測の情報量の問題（L 字 + 凸部，配置 0，M = 10）", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(HERE/"fig_x2_curve.png", dpi=160); print("saved", list(runs))

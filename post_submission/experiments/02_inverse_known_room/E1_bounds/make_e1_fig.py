# E1 figure: (a) completion NMSE per variant (upper/lower bounds), (b,c) objective landscapes vs centre / radius offset.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
HERE = Path(__file__).resolve().parent; R = json.loads((HERE/"e1_results.json").read_text())
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C1, C3, CT = "#eb6834", "#2a78d6", "#1baf7a"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), facecolor=BG, gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
for ax in axes: ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax = axes[0]; names = [r["variant"] for r in R["tables"]["1f"]]; y = np.arange(len(names))[::-1]
for fs, c, dy, lab in (("1f", C1, 0.15, "1 kHz のみ"), ("3f", C3, -0.15, "500 / 700 / 1000 Hz")):
    rows = R["tables"][fs]; med = [r["completion_median_dB"] for r in rows]; lo = [min(r["completion_dB"]) for r in rows]; hi = [max(r["completion_dB"]) for r in rows]
    ax.errorbar(med, y + dy, xerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)], fmt="o", color=c, ms=8, mec=BG, mew=1.2, capsize=3, lw=1.2, label=lab)
    for m_, y_ in zip(med, y + dy): ax.annotate(f"{m_:.1f}", (m_, y_), xytext=(6, -3), textcoords="offset points", fontsize=9, color=c)
ax.set_yticks(y); ax.set_yticklabels(["真の柱（上限）" if n == "oracle" else "柱なし（下限）" if n == "empty" else ("中心 +%s cm" % int(float(n[3:])*100) if n.startswith("dx") else "半径 %+d cm" % int(round(float(n[2:])*100))) for n in names])
ax.set_xlabel("補完 NMSE (dB)　中央値と範囲（5 配置）　← 良い"); ax.set_title("(a) 幾何を固定したときの補完精度（M = 10）", loc="left"); ax.legend(frameon=False, loc="lower left")
for k, (ax, key, xl) in enumerate(((axes[1], "dx", "柱の中心のずれ dx (m)"), (axes[2], "dr", "柱の半径のずれ dr (m)"))):
    for fs, c, lab in (("1f", C1, "1 kHz"), ("3f", C3, "3 周波数")):
        s = R["scan"][fs][key]; d = [r["d"] for r in s]
        ax.plot(d, [r["fit_dB"] for r in s], "-", color=c, lw=2, label=f"{lab}：当てはめ残差")
        ax.plot(d, [r["loo_dB"] for r in s], "--", color=c, lw=2, label=f"{lab}：leave-one-out 予測誤差")
        ax.plot(d, [r["completion_dB"] for r in s], ":", color=c, lw=1.6, label=f"{lab}：補完 NMSE（参考，真値が必要）")
    ax.axvline(0, color=CT, lw=1.5); ax.set_xlabel(xl); ax.set_ylabel("目的関数 (dB)"); ax.set_title(f"({'bc'[k]}) データ目的関数の地形（配置 0）", loc="left")
axes[1].legend(frameon=False, fontsize=8.5, loc="upper center")
fig.suptitle("E1：既知の矩形室 + 未知の円柱。推定前の上下界と，観測から幾何が識別できるか", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE/"fig_e1.png", dpi=160); print("saved")

# E2 figure: final centre error and completion NMSE vs initial offset, per strategy (merges e2_results*.json).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, glob, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
HERE = Path(__file__).resolve().parent
cases = []
for f in sorted(glob.glob(str(HERE/"e2_results*.json"))):
    cs = json.loads(Path(f).read_text())["cases"]
    if f.endswith("e2_results.json") and (HERE/"e2_results_hop.json").exists(): cs = [c for c in cs if c["strategy"] != "hop"]   # polished hop supersedes
    cases += cs
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
ST = {"1f": ("#eb6834", "o", "1 kHz のみ（局所）"), "3f": ("#2a78d6", "s", "3 周波数同時（局所）"), "hop": ("#1baf7a", "D", "周波数ホッピング 500→700→1000 Hz（1 kHz 段を再始動）"), "grid": ("#e34948", "*", "500 Hz 格子探索（10 cm）→ 上位 8 候補をホッピング → 3 周波数残差で選択（初期値不要）")}
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor=BG)
for ax in axes: ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True)
rng = np.random.default_rng(0); offs = sorted({c["offset"] for c in cases})
for c in cases:
    col, m, _ = ST[c["strategy"]]; j = {"1f": -1.5, "3f": -0.5, "hop": 0.5, "grid": 1.5}[c["strategy"]]*0.012
    x = c["offset"] + j + rng.uniform(-0.004, 0.004)
    axes[0].plot(x, max(c["centre_err_mm"], 0.5), m, color=col, ms=11 if m == "*" else 8, mec=BG, mew=1, alpha=0.9)
    axes[1].plot(x, c["completion_dB"], m, color=col, ms=11 if m == "*" else 8, mec=BG, mew=1, alpha=0.9)
up = np.median([c["upper_dB"] for c in cases]); lo = np.median([c["lower_dB"] for c in cases])
axes[1].axhline(up, color=INK2, lw=1.2, ls="--"); axes[1].text(offs[0] - 0.04, up + 0.5, f"上限：真の柱 {up:.1f} dB", fontsize=9.5, color=INK2)
axes[1].axhline(lo, color=INK2, lw=1.2, ls=":"); axes[1].text(offs[0] - 0.04, lo + 0.5, f"下限：柱なし {lo:.1f} dB", fontsize=9.5, color=INK2)
axes[0].set_yscale("log"); axes[0].axhline(10, color=INK2, lw=0.8, ls=":"); axes[0].text(offs[0] - 0.04, 11, "1 cm", fontsize=9, color=INK2)
axes[0].set_xlabel("初期値のずれ（中心，m）"); axes[0].set_ylabel("推定した中心の誤差 (mm)"); axes[0].set_title("(a) 柱の中心の推定誤差", loc="left")
axes[1].set_xlabel("初期値のずれ（中心，m）"); axes[1].set_ylabel("補完 NMSE (dB)，3 周波数平均"); axes[1].set_title("(b) 推定した幾何での音場補完", loc="left")
for ax in axes: ax.set_xticks(offs); ax.set_xticklabels([f"{o*100:.0f} cm" for o in offs]); ax.set_xlim(offs[0] - 0.06, offs[-1] + 0.06)
fig.legend(handles=[Line2D([], [], color=c, marker=m, ls="", ms=10, label=l) for c, m, l in ST.values()], loc="lower center", ncol=2, frameon=False, fontsize=10)
fig.suptitle("E2：既知の矩形室 + 未知の円柱 (cx, cy, r)。M = 10，SNR 30 dB，Nelder–Mead，目的関数 = 当てはめ残差。点 = 配置（乱数）", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(rect=(0, 0.11, 1, 0.93)); fig.savefig(HERE/"fig_e2.png", dpi=160); print("saved", len(cases), "cases")

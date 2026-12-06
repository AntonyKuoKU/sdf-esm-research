# E3 figure: completion NMSE and geometry error vs microphone count (median and range over seeds).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
HERE = Path(__file__).resolve().parent; R = json.loads((HERE/"e3_results.json").read_text()); rows = R["rows"]
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_EST, C_UP, C_LO, C_R = "#e34948", "#1baf7a", "#6b6b6b", "#2a78d6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
Ms = sorted({r["M"] for r in rows})
def stat(key, M, fn=lambda r, k: r[k]):
    v = np.array([fn(r, key) for r in rows if r["M"] == M]); return np.median(v), v.min(), v.max()
fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), facecolor=BG)
for ax in axes: ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xscale("log", base=2); ax.set_xticks(Ms); ax.set_xticklabels([str(m) for m in Ms]); ax.set_xlabel("マイク数 M")
for i, (freq_label, fn) in enumerate((("3 周波数平均", lambda r, k: r[k + "_mean_dB"]), ("1 kHz", lambda r, k: r[k if k != "completion" else "completion"][2] if k != "completion" else r["completion"][2]))):
    ax = axes[i]
    for key, c, lab in (("upper", C_UP, "上限：真の柱"), ("completion", C_EST, "推定した柱（hop，初期ずれ 10 cm）"), ("lower", C_LO, "下限：柱なし")):
        if i == 0: s = [stat(key, M, fn) for M in Ms]
        else: s = [stat(key, M, lambda r, k: (r["completion"] if k == "completion" else r[k])[2]) for M in Ms]
        med = [a for a, _, _ in s]; lo = [b for _, b, _ in s]; hi = [c_ for _, _, c_ in s]
        ax.plot(Ms, med, "-o", color=c, lw=2.2, ms=7, mec=BG, mew=1, label=lab); ax.fill_between(Ms, lo, hi, color=c, alpha=0.15, lw=0)
        for m, v in zip(Ms, med): ax.annotate(f"{v:.1f}", (m, v), xytext=(0, 7 if key != "lower" else -14), textcoords="offset points", ha="center", fontsize=9, color=c)
    ax.set_ylabel(f"補完 NMSE (dB)，{freq_label}"); ax.set_title(f"({'ab'[i]}) 音場補完 vs マイク数（{freq_label}）", loc="left")
axes[0].legend(frameon=False, loc="center right", fontsize=10)
ax = axes[2]; ax.set_yscale("log")
s = [stat("centre_err_mm", M) for M in Ms]; ax.plot(Ms, [a for a, _, _ in s], "-o", color=C_EST, lw=2.2, ms=7, mec=BG, label="中心の誤差"); ax.fill_between(Ms, [b for _, b, _ in s], [c for _, _, c in s], color=C_EST, alpha=0.15, lw=0)
s = [stat("radius_err_mm", M, lambda r, k: abs(r[k])) for M in Ms]; ax.plot(Ms, [a for a, _, _ in s], "-s", color=C_R, lw=2.2, ms=7, mec=BG, label="半径の誤差（絶対値）"); ax.fill_between(Ms, [b for _, b, _ in s], [c for _, _, c in s], color=C_R, alpha=0.15, lw=0)
ax.axhline(10, color=INK2, lw=0.8, ls=":"); ax.text(Ms[0], 11.5, "1 cm", fontsize=9, color=INK2)
ax.set_ylabel("推定誤差 (mm)，中央値と範囲"); ax.set_title("(c) 柱の形状推定 vs マイク数", loc="left"); ax.legend(frameon=False, loc="upper right", fontsize=10)
n = len({r["seed"] for r in rows})
fig.suptitle(f"E3：既知の矩形室 + 未知の円柱。マイク数を変えたときの音場補完と形状推定（周波数ホッピング，SNR 30 dB，{n} 配置の中央値と範囲）", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(HERE/"fig_e3.png", dpi=160); print("saved", len(rows), "rows")

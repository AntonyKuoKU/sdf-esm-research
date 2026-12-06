# Figure for 5.1: Cramer-Rao bounds of wall positions / wall admittances (clean rectangle, 4 walls + 4 complex beta),
# complex-field vs phase-less (|p|) observation, vs frequency and number of microphones; joint multi-frequency bounds
# vs the errors actually reached by run_ident_rect.py.   Reads crb.json, ident_rect_obj0.json -> fig_crb.png
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); from rooms_real import BETA_SET
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
C = 343.0; d = json.loads((HERE/"crb.json").read_text()); F = np.array(d["freqs"], float); MS = d["Ms"]; S = d["seeds"]
ident = json.loads((EXP/"06_identification"/"5-1_rect_walls"/"ident_rect_obj0.json").read_text())["runs"]
def rms_med(per, M, mode, sl):
    v = []
    for s in range(S):
        a = np.array(per[f"{M}_{s}"][mode])[sl]; v.append(np.sqrt(np.mean(a**2)))
    return float(np.median(v))
colM = {5: "#b9b5ad", 10: "#2a78d6", 20: "#e34948", 40: "#1baf7a"}
fig, axs = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG); plt.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.07, hspace=0.42, wspace=0.25)
for ax in axs.ravel(): ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8, which="both"); ax.set_axisbelow(True)
# (a) walls vs frequency, (b) Re beta vs frequency
for ax, sl, scale, ylab, ttl in ((axs[0, 0], slice(0, 4), 1e3, "壁位置の CRB 標準偏差（4 壁 rms，mm）", "(a) 壁位置：1 周波数あたりの下限"),
                                 (axs[0, 1], slice(4, 12, 2), 1.0, "Re β の CRB 標準偏差（4 壁 rms）", "(b) 壁ごとの反射率 Re β：1 周波数あたりの下限")):
    for M in MS:
        for mode, ls in (("complex", "-"), ("magnitude", "--")):
            y = scale*np.array([rms_med(d["per_f"][str(int(f))], M, mode, sl) for f in F])
            if np.all(~np.isfinite(y)): continue
            ax.plot(F, y, ls, color=colM[M], lw=1.8, marker="o" if mode == "complex" else "s", ms=4)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("周波数 (Hz)"); ax.set_ylabel(ylab); ax.set_title(ttl, loc="left", fontsize=11)
    ax.set_xticks(F); ax.set_xticklabels([f"{int(f)}" for f in F], rotation=30); ax.minorticks_off()
ax = axs[0, 0]; lam = C/F
ax.plot(F, 1e3*lam/30, ":", color="#555", lw=1.2); ax.text(F[-1], 1e3*lam[-1]/30*1.15, "λ/30", fontsize=9, color="#555", ha="right")
ax.plot(F, 1e3*lam/10, ":", color="#999", lw=1.2); ax.text(F[-1], 1e3*lam[-1]/10*1.15, "λ/10", fontsize=9, color="#999", ha="right")
ax.axhline(4.3, color="#e34948", lw=0.9, ls="-."); ax.text(F[0], 4.3*1.15, "壁の起伏 rms 4.3 mm（平ら壁モデルの限界）", fontsize=8.5, color="#e34948")
ax.set_ylim(0.5, 600); ax.text(0.02, 0.03, "複素（実線）M = 5，|p|（破線）M 5・10 は未知数 > 観測数で特異（線なし）", transform=ax.transAxes, fontsize=8.5, color="#666")
h = [Line2D([], [], color=colM[M], lw=1.8, label=f"M = {M}") for M in MS] + [Line2D([], [], color="k", ls="-", marker="o", ms=4, label="複素音場（位相あり）"), Line2D([], [], color="k", ls="--", marker="s", ms=4, label="|p| のみ（脱位相）")]
ax.legend(handles=h, fontsize=8.5, frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 0.78))
ax = axs[0, 1]; be = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]]); dev = float(np.sqrt(np.mean((be[:, 0] - be[:, 0].mean())**2)))
ax.axhline(dev, color="#555", lw=1.2, ls=":"); ax.text(F[0], dev*1.12, f"各壁の Re β と平均値の差 rms {dev:.3f}（平均値だけ知る場合）", fontsize=8.5, color="#555")
ax.axhspan(be[:, 0].min(), be[:, 0].max(), color="#1baf7a", alpha=0.10, lw=0); ax.text(F[-1], be[:, 0].max()*0.75, "真の Re β の範囲 0.01〜0.10", fontsize=8.5, color="#1baf7a", ha="right")
# (c),(d) joint bounds vs achieved
sets = [("low", "低域\n100〜300 Hz"), ("ident", "同定で使った 5 周波数\n200〜1000 Hz"), ("high", "高域\n700〜1500 Hz"), ("all", "全 8 周波数\n100〜1500 Hz")]
ach_w = float(np.median([np.sqrt(np.mean(np.array(r["wall_err_mm"])**2)) for r in ident])); ach_b = float(np.median([np.sqrt(np.mean((np.array(r["betas"])[:, 0] - np.array(r["beta_true"])[:, 0])**2)) for r in ident]))
ach_w_all = [np.sqrt(np.mean(np.array(r["wall_err_mm"])**2)) for r in ident]; ach_b_all = [np.sqrt(np.mean((np.array(r["betas"])[:, 0] - np.array(r["beta_true"])[:, 0])**2)) for r in ident]
for ax, sl, scale, ylab, ttl, ach, ach_all in ((axs[1, 0], slice(0, 4), 1e3, "壁位置の CRB 標準偏差（4 壁 rms，mm）", "(c) 壁位置：複数周波数を合わせた下限 vs 実際の推定誤差（M = 10）", ach_w, ach_w_all),
                                                (axs[1, 1], slice(4, 12, 2), 1.0, "Re β の CRB 標準偏差（4 壁 rms）", "(d) Re β：複数周波数を合わせた下限 vs 実際の推定誤差（M = 10）", ach_b, ach_b_all)):
    x = np.arange(len(sets)); w = 0.36
    yc = [scale*rms_med(d["joint"][k]["per"], 10, "complex", sl) for k, _ in sets]; ym = [scale*rms_med(d["joint"][k]["per"], 10, "magnitude", sl) for k, _ in sets]
    ax.bar(x - w/2, yc, w, color="#2a78d6", label="複素音場（位相あり）"); ax.bar(x + w/2, ym, w, color="#2a78d6", alpha=0.45, hatch="//", label="|p| のみ（脱位相）")
    for xi, (a, b_) in enumerate(zip(yc, ym)):
        ax.text(xi - w/2, a*1.08, f"{a:.2g}", ha="center", fontsize=8.5); ax.text(xi + w/2, b_*1.08, f"{b_:.2g}", ha="center", fontsize=8.5)
    ax.plot([1 - 0.5, 1 + 0.5], [ach, ach], color="#e34948", lw=2); ax.plot([1]*len(ach_all), ach_all, "x", color="#e34948", ms=7)
    ax.text(1, ach*1.25, f"実測 {ach:.2g}（3 種子；複素フィット）", ha="center", fontsize=9, color="#e34948")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([l for _, l in sets], fontsize=9.5); ax.set_ylabel(ylab); ax.set_title(ttl, loc="left", fontsize=11)
    yl = ax.get_ylim(); ax.set_ylim(yl[0], yl[1]*4); ax.legend(fontsize=8.5, frameon=False, loc="upper center", ncol=2)
axs[1, 0].axhline(4.3, color="#e34948", lw=0.9, ls="-."); axs[1, 0].text(3.45, 4.3*1.12, "壁の起伏 rms 4.3 mm（平ら壁モデルの限界）", fontsize=8.5, color="#e34948", ha="right")
fig.suptitle("同定の情報量の限界（Cramér-Rao 下限）：矩形 4 壁 + 壁ごとの複素 β，SNR 30 dB，音源強度は周波数ごとに未知\n"
             "高周波ほど下限は小さく（情報は足りている），|p| だけでも下限は 1.5〜3 倍しか緩まない；実測は 5 周波数の下限より 3〜5 倍大きい", x=0.07, ha="left", fontsize=12.5)
fig.savefig(HERE/"fig_crb.png", dpi=150, facecolor=BG); print("saved")

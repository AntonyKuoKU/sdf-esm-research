# Re-analysis for chapter 4: reconstruction NMSE vs wall-position error in wavelengths (eps/lambda), all rooms/objs/freqs.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
from rooms_real import REAL
HERE = Path(__file__).resolve().parent
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
C = 343.0
# rms wobble per room (the "flat" model's wall error): outline with wobble minus outline without, same sampling
wob = {}
for rk, mk in REAL.items():
    a = mk()["outline"]; z = mk(amp=0.0)["outline"]; wob[rk] = float(np.sqrt(np.mean(np.sum((a - z)**2, 1))))
print("wobble rms (mm):", {k: round(1e3*v, 2) for k, v in wob.items()})
pts = []   # (eps_over_lambda, nmse, nmse_exact, nmse_nogeo, room, model, f)
for rk in ("rect", "lroom", "ellipse"):
    rows = json.loads((HERE/f"tolerance_{rk}.json").read_text())["rows"]
    for key, v in rows.items():
        for f, fr in v["freqs"].items():
            lam = C/float(f)
            for m, eps in (("flat", wob[rk]), ("shift1", 0.01), ("shift3", 0.03), ("shift10", 0.10), ("shift30", 0.30)):
                if m in fr: pts.append((eps/lam, fr[m]["10"]["median_dB"], fr["exact"]["10"]["median_dB"], fr["nogeo"]["10"]["median_dB"], rk, m, float(f)))
x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts]); ye = np.array([p[2] for p in pts]); yn = np.array([p[3] for p in pts])
col = {"rect": "#2a78d6", "lroom": "#e34948", "ellipse": "#1baf7a"}; mk = {"flat": "s", "shift1": "o", "shift3": "o", "shift10": "o", "shift30": "o"}
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), facecolor=BG); plt.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.13, wspace=0.22)
for ax, yy, ttl in ((axs[0], y, "(a) 再構成 NMSE（M = 10）"), (axs[1], y - ye, "(b) 「すべて正しい」からの損失")):
    ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for p, v in zip(pts, yy): ax.plot(p[0], v, mk[p[5]], color=col[p[4]], ms=5, alpha=0.8, mec="none")
    ax.set_xscale("log"); ax.set_xlabel("壁位置誤差 / 波長　ε / λ"); ax.set_title(ttl, loc="left", fontsize=11)
    for g in (1/100, 1/30, 1/10): ax.axvline(g, color="#999", lw=0.8, ls=":")
# fit on the mid range (loss vs log10(eps/lambda)) using points not saturated at either end
sel = (x > 3e-3) & (x < 0.15); A = np.vstack([np.ones(sel.sum()), np.log10(x[sel])]).T; a0, a1 = np.linalg.lstsq(A, y[sel], rcond=None)[0]
xx = np.logspace(-3.0, -0.75, 50); axs[0].plot(xx, a0 + a1*np.log10(xx), "k--", lw=1.2, label=f"当てはめ：{a0:.0f} + {a1:.0f}·log10(ε/λ) dB")
axs[0].axhspan(np.percentile(yn, 10), np.percentile(yn, 90), color="#e34948", alpha=0.15, lw=0); axs[0].text(1.6, np.median(yn) + 1.2, "幾何なしの基準", color="#e34948", fontsize=9, ha="right")
axs[0].axhspan(np.percentile(ye, 10), np.percentile(ye, 90), color="k", alpha=0.10, lw=0); axs[0].text(0.5, np.median(ye) + 1.0, "すべて正しい", color="k", fontsize=9, ha="center")
axs[0].set_ylabel("NMSE (dB)"); axs[1].set_ylabel("損失 (dB)")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=col[k], label=l) for k, l in (("rect", "矩形"), ("lroom", "L 形"), ("ellipse", "楕円"))]
h += [Line2D([], [], marker="o", ls="", color="#777", label="壁位置を ±1/3/10/30 cm ずらす"), Line2D([], [], marker="s", ls="", color="#777", label="起伏 ±1 cm を無視（rms 4〜5 mm）")]
h += axs[0].get_legend_handles_labels()[0]
axs[0].legend(handles=h, fontsize=8.5, frameon=False, loc="lower right")
for ax in axs:
    yl = ax.get_ylim()
    for g, lab in ((1/100, "λ/100"), (1/30, "λ/30"), (1/10, "λ/10")): ax.text(g*1.05, yl[0] + 0.02*(yl[1] - yl[0]), lab, fontsize=8.5, color="#666")
fig.suptitle("壁位置の誤差を波長で測ると，部屋・周波数・物体の有無によらず 1 本の曲線に乗る（3 部屋 × 物体あり/なし × 8 周波数，SNR 30 dB）", x=0.06, ha="left", fontsize=12.5)
fig.savefig(HERE/"fig_eps_lambda.png", dpi=150, facecolor=BG); print("saved; fit", round(a0, 1), round(a1, 1), "n", int(sel.sum()))

# Chapter 4 addition: the eps/lambda rule with the phase-less metric (NMSE of |p|) next to the complex-field NMSE,
# both from the same runs (tolerance_mag_{room}.json, LOO protocol, M = 10).  -> fig_eps_lambda_mag.png
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
from rooms_real import REAL
HERE = Path(__file__).resolve().parent
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
C = 343.0
wob = {}
for rk, mk in REAL.items():
    a = mk()["outline"]; z = mk(amp=0.0)["outline"]; wob[rk] = float(np.sqrt(np.mean(np.sum((a - z)**2, 1))))
pts = []   # (eps/lambda, nmse, nmse_mag, exact, exact_mag, nogeo, nogeo_mag, room, model, f)
for rk in ("rect", "lroom", "ellipse"):
    rows = json.loads((HERE/f"tolerance_mag_{rk}.json").read_text())["rows"]
    for key, v in rows.items():
        for f, fr in v["freqs"].items():
            lam = C/float(f)
            if not all(m in fr for m in ("exact", "nogeo")): continue
            for m, eps in (("flat", wob[rk]), ("shift1", 0.01), ("shift3", 0.03), ("shift10", 0.10), ("shift30", 0.30)):
                if m in fr: pts.append((eps/lam, fr[m]["10"]["median_dB"], fr[m]["10"]["median_mag_dB"], fr["exact"]["10"]["median_dB"], fr["exact"]["10"]["median_mag_dB"], fr["nogeo"]["10"]["median_dB"], fr["nogeo"]["10"]["median_mag_dB"], rk, m, float(f)))
x = np.array([p[0] for p in pts]); col = {"rect": "#2a78d6", "lroom": "#e34948", "ellipse": "#1baf7a"}; mk = {"flat": "s", "shift1": "o", "shift3": "o", "shift10": "o", "shift30": "o"}
fig, axs = plt.subplots(1, 2, figsize=(14, 5.8), facecolor=BG); plt.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.13, wspace=0.22)
fits = {}
for ax, iy, ie, inn, ttl in ((axs[0], 1, 3, 5, "(a) 複素音場の NMSE（位相あり；第 4 章の指標）"), (axs[1], 2, 4, 6, "(b) |p| の NMSE（脱位相）")):
    y = np.array([p[iy] for p in pts]); ye = np.array([p[ie] for p in pts]); yn = np.array([p[inn] for p in pts])
    ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for p, v in zip(pts, y): ax.plot(p[0], v, mk[p[8]], color=col[p[7]], ms=5, alpha=0.8, mec="none")
    ax.set_xscale("log"); ax.set_xlabel("壁位置誤差 / 波長　ε / λ"); ax.set_title(ttl, loc="left", fontsize=11); ax.set_ylabel("NMSE (dB)")
    for g in (1/100, 1/30, 1/10): ax.axvline(g, color="#999", lw=0.8, ls=":")
    sel = (x > 3e-3) & (x < 0.15); A = np.vstack([np.ones(sel.sum()), np.log10(x[sel])]).T; a0, a1 = np.linalg.lstsq(A, y[sel], rcond=None)[0]; fits[ttl[1]] = (a0, a1, int(sel.sum()))
    xx = np.logspace(-3.0, -0.75, 50); ax.plot(xx, a0 + a1*np.log10(xx), "k--", lw=1.2, label=f"当てはめ：{a0:.0f} + {a1:.0f}·log10(ε/λ) dB")
    ax.axhspan(np.percentile(yn, 10), np.percentile(yn, 90), color="#e34948", alpha=0.15, lw=0); ax.text(1.6, np.median(yn) + 1.2, "幾何なしの基準", color="#e34948", fontsize=9, ha="right")
    ax.axhspan(np.percentile(ye, 10), np.percentile(ye, 90), color="k", alpha=0.10, lw=0); ax.text(0.5, np.median(ye) + 1.0, "すべて正しい", color="k", fontsize=9, ha="center")
    # where the fitted line crosses -13 dB (the complex lambda/30 level) and the no-geometry level
    e13 = 10**((-13 - a0)/a1); en = 10**((np.median(yn) - a0)/a1)
    ax.text(0.02, 0.95, f"−13 dB に達する ε/λ = 1/{1/e13:.0f}；幾何なしと並ぶ ε/λ = 1/{1/en:.0f}", transform=ax.transAxes, fontsize=9, color="#333")
    print(ttl, "fit", round(a0, 1), round(a1, 1), "n", int(sel.sum()), "eps/lam at -13 dB 1/%.0f" % (1/e13), "at nogeo 1/%.0f" % (1/en), "exact med", round(float(np.median(ye)), 1), "nogeo med", round(float(np.median(yn)), 1))
    h = [Line2D([], [], marker="o", ls="", color=col[k], label=l) for k, l in (("rect", "矩形"), ("lroom", "L 形"), ("ellipse", "楕円"))]
    h += [Line2D([], [], marker="o", ls="", color="#777", label="壁位置を ±1/3/10/30 cm ずらす"), Line2D([], [], marker="s", ls="", color="#777", label="起伏 ±1 cm を無視（rms 4〜5 mm）")]
    h += ax.get_legend_handles_labels()[0]; ax.legend(handles=h, fontsize=8.5, frameon=False, loc="lower right")
yl = [ax.get_ylim() for ax in axs]; lo = min(v[0] for v in yl); hi = max(v[1] for v in yl)
for ax in axs:
    ax.set_ylim(lo, hi)
    for g, lab in ((1/100, "λ/100"), (1/30, "λ/30"), (1/10, "λ/10")): ax.text(g*1.05, lo + 0.82*(hi - lo), lab, fontsize=8.5, color="#666")
fig.suptitle("壁位置誤差 ε/λ と再構成誤差：位相を使う指標（左）と位相を捨てた指標（右），同じ 3 部屋 × 物体あり/なし × 8 周波数，M = 10，SNR 30 dB", x=0.06, ha="left", fontsize=12.5)
fig.savefig(HERE/"fig_eps_lambda_mag.png", dpi=150, facecolor=BG); print("saved", fits)

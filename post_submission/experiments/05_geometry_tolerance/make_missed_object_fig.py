# Figure: how big must a missed object be before ignoring it hurts? (rect, one disc of radius r, model without it)
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
rows = json.loads((HERE/"missed_object.json").read_text())["rows"]; C = 343.0; M0 = "10"
keys = sorted([k for k in rows if rows[k]["r"] > 0], key=lambda k: rows[k]["r"]); cm = plt.get_cmap("viridis")
fig, axs = plt.subplots(1, 3, figsize=(18, 5.4), facecolor=BG); plt.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.24, wspace=0.25)
for ax in axs: ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
# (a) NMSE vs f per radius, model without the object (solid) and with it (black, median over radii)
ex = {}
for i, k in enumerate(keys):
    fr = rows[k]["freqs"]; fs = sorted(fr, key=float); r = rows[k]["r"]
    y = [fr[f]["noobj"][M0]["median_dB"] if "noobj" in fr[f] else np.nan for f in fs]
    axs[0].plot([float(f) for f in fs], y, "-o", ms=3.5, color=cm(i/max(1, len(keys) - 1)), label=f"半径 {100*r:.0f} cm を見落とす")
    for f in fs:
        if "exact" in fr[f]: ex.setdefault(f, []).append(fr[f]["exact"][M0]["median_dB"])
fs0 = sorted(ex, key=float); axs[0].plot([float(f) for f in fs0], [np.median(ex[f]) for f in fs0], "k-", lw=1.8, label="物体も正しい（上限）")
axs[0].set_xscale("log"); axs[0].set_xticks([100, 200, 300, 500, 700, 1000, 1500]); axs[0].set_xticklabels(["100", "200", "300", "500", "700", "1k", "1.5k"]); axs[0].minorticks_off()
axs[0].set_xlabel("Hz"); axs[0].set_ylabel("NMSE (dB)"); axs[0].legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4); axs[0].set_title("(a) 見落とした物体の大きさと再構成誤差（M = 10）", loc="left", fontsize=11)
# (b) loss vs r/lambda, all f
xs, ys, cs = [], [], []
for i, k in enumerate(keys):
    fr = rows[k]["freqs"]
    for f in fr:
        if "noobj" in fr[f] and "exact" in fr[f]:
            xs.append(rows[k]["r"]*float(f)/C); ys.append(fr[f]["noobj"][M0]["median_dB"] - fr[f]["exact"][M0]["median_dB"]); cs.append(cm(i/max(1, len(keys) - 1)))
axs[1].scatter(xs, ys, c=cs, s=28); axs[1].set_xscale("log"); axs[1].set_xlabel("物体の半径 / 波長　r / λ"); axs[1].set_ylabel("「物体も正しい」からの損失 (dB)")
for g, lab in ((1/30, "λ/30"), (1/10, "λ/10"), (1/3, "λ/3")): axs[1].axvline(g, color="#999", lw=0.8, ls=":"); axs[1].text(g*1.05, 1, lab, fontsize=8.5, color="#666")
axs[1].axhline(3, color="#e34948", lw=0.8, ls="--"); axs[1].text(min(xs), 3.6, "3 dB", color="#e34948", fontsize=8.5)
axs[1].set_title("(b) 損失は r/λ で決まるか", loc="left", fontsize=11)
# (c) highest frequency at which the loss stays <= 3 dB, per radius
rr, ftop = [], []
for k in keys:
    fr = rows[k]["freqs"]; top = 0
    for f in sorted(fr, key=float):
        if "noobj" in fr[f] and "exact" in fr[f] and fr[f]["noobj"][M0]["median_dB"] - fr[f]["exact"][M0]["median_dB"] <= 3: top = float(f)
        else: break
    rr.append(100*rows[k]["r"]); ftop.append(top)
axs[2].bar([f"{r:.0f} cm" for r in rr], ftop, color="#2a78d6"); axs[2].set_ylabel("Hz"); axs[2].set_xlabel("見落とした物体の半径")
axs[2].set_title("(c) 見落としても損失 3 dB 以内で済む上限周波数", loc="left", fontsize=11)
fig.suptitle("室内の物体をモデルから落とすとどうなるか：矩形（起伏・壁ごとの反射率は正しい），円柱 1 本だけを見落とす，マイク 10 本，SNR 30 dB", x=0.05, ha="left", fontsize=12.5)
fig.savefig(HERE/"fig_missed_object.png", dpi=150, facecolor=BG); print("saved", dict(zip(rr, ftop)))

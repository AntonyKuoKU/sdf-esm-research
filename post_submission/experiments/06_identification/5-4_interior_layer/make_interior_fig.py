# Figure: does an interior layer of equivalent sources (walls from the model, objects absorbed by the layer) help when the
# objects are not in the model?  Compares tape / tape+interior / objects-ignored / objects-ignored+interior with the
# bounds (flat walls + true objects, all correct) and the geometry-free baseline.  Data: tolerance_loo_*.json + tolerance_int_*.json.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
F = [100, 200, 300, 500, 700, 1000, 1250, 1500]
def load(rk, key):
    rows = json.loads((EXP/"05_geometry_tolerance"/f"tolerance_loo_{rk}.json").read_text())["rows"][key]["freqs"]
    p = HERE/f"tolerance_int_{key}.json"
    if p.exists():
        for f, fv in json.loads(p.read_text())["rows"][key]["freqs"].items(): rows[f].update(fv)
    return rows
def med(rows, m, M="10"): return [rows[f"{f}"][m][M]["median_dB"] if m in rows[f"{f}"] and M in rows[f"{f}"][m] else np.nan for f in F]
LINES = (("exact", "すべて正しい（上限）", "k", "-"), ("flat", "平らな壁＋真の物体・β", "#777", "--"), ("noobj", "物体を無視", "#1baf7a", "-"), ("noobj_int", "物体を無視 ＋ 内部層", "#1baf7a", ":"),
         ("tape", "巻尺", "#e3a008", "-"), ("tape_int", "巻尺 ＋ 内部層", "#e3a008", ":"), ("nogeo", "幾何なし（基準）", "#e34948", "-"))
panels = [("rect_obj1", "rect", "(a) 矩形，物体あり"), ("lroom_obj1", "lroom", "(b) L 形，物体あり"), ("rect_obj0", "rect", "(c) 矩形，物体なし（対照：内部層が害にならないか）")]
fig, axs = plt.subplots(1, 4, figsize=(21, 5.4), facecolor=BG); plt.subplots_adjust(left=0.04, right=0.99, top=0.84, bottom=0.14, wspace=0.25)
for ax in axs: ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for ax, (key, rk, ttl) in zip(axs[:3], panels):
    rows = load(rk, key)
    for m, lab, c, ls in LINES:
        if key.endswith("obj0") and m.startswith("noobj"): continue
        y = med(rows, m)
        if np.all(np.isnan(y)): continue
        ax.plot(F, y, ls, color=c, marker="o", ms=3.5, lw=2 if ls == ":" else 1.3, label=lab)
    ax.set_xscale("log"); ax.set_xticks([100, 200, 300, 500, 700, 1000, 1500]); ax.set_xticklabels(["100", "200", "300", "500", "700", "1k", "1.5k"]); ax.minorticks_off(); ax.set_xlabel("Hz"); ax.set_ylabel("NMSE (dB)")
    ax.set_title(ttl + "：M = 10", loc="left", fontsize=10.5)
axs[0].legend(fontsize=8, frameon=False)
# (d) gain of the interior layer vs M at 300 Hz and 1 kHz, rect with objects
ax = axs[3]; rows = load("rect", "rect_obj1"); Ms = ["5", "10", "20", "40"]
for f0, ls in (("300", "-"), ("1000", "--")):
    for base, c, lab in (("tape", "#e3a008", "巻尺"), ("noobj", "#1baf7a", "物体を無視")):
        g = [rows[f0][base + "_int"][M]["median_dB"] - rows[f0][base][M]["median_dB"] if base + "_int" in rows[f0] else np.nan for M in Ms]
        ax.plot([int(M) for M in Ms], g, ls, color=c, marker="o", ms=4, label=f"{lab}，{f0} Hz")
ax.axhline(0, color="#777", lw=0.8); ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 40]); ax.set_xticklabels(["5", "10", "20", "40"]); ax.minorticks_off(); ax.set_xlabel("マイク数 M"); ax.set_ylabel("内部層による改善 (dB，負 = 良い)")
ax.set_title("(d) 内部層の効果 vs マイク数（矩形・物体あり）", loc="left", fontsize=10.5); ax.legend(fontsize=8, frameon=False)
fig.suptitle("物体をモデルに入れずに音場を推定する：壁は等価音源（外層），物体は室内に撒いた等価音源（内部層，間隔 λ/4）に吸わせる．SNR 30 dB，境界重みと内部層の正則化は leave-one-out", x=0.04, ha="left", fontsize=12)
fig.savefig(HERE/"fig_interior_layer.png", dpi=150, facecolor=BG); print("saved")

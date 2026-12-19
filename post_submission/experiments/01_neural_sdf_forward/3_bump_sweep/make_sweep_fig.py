# Bump-height sweep: how much a wall bump of height a matters, and how well pure / hybrid neural SDFs recover it.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import find  # results of other experiments
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, RED, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
A = [0.02, 0.05, 0.10, 0.20]; LAM = 0.343
variants = [("true", "厳密な多角形 SDF", AQUA, "o"), ("csg-only", "CSG 骨格（凸部を無視）", INK2, "x"), ("pure-igr", "純 neural（IGR）", ORANGE, "s"), ("hybrid-band_pe5", "混合（最終構成）", RED, "D")]
data = {}
for a in A:
    f = find(f"hybrid_lroom_bump_x2.8_a{a}_W0.4.json", HERE)   # a = 0.1 is stored in 2_hybrid_param
    if not f.exists(): raise FileNotFoundError(f)
    J = json.loads(f.read_text()); rows = {}
    for k, lab, c, m in variants:
        r = J["rows"].get(k) or J["rows"].get(k + "_pe5") or J["rows"].get(k.replace("_pe5", ""))
        if r is None: continue
        rows[k] = r["checkpoints"][-1] if "checkpoints" in r else r
    data[a] = rows
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="#fcfcfb")
for ax in axes: ax.set_facecolor("#fcfcfb"); ax.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xscale("log"); ax.set_xticks([2, 5, 10, 20]); ax.set_xticklabels(["2", "5", "10", "20"]); ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.set_xlabel("凸部の高さ a (cm)   [半幅 40 cm 固定，1 kHz，λ = 34 cm]")
for i, (key, lab) in enumerate((("bvp_refl_dB", "BVP 反射場 NMSE (dB)"), ("est_median_dB", "推定モード 全音場 NMSE 中央値 (dB)"))):
    ax = axes[i]
    for k, vl, c, m in variants:
        xs = [a*100 for a in data if k in data[a]]; ys = [data[a][k][key] for a in data if k in data[a]]
        if xs: ax.plot(xs, ys, "-", color=c, lw=1.8, marker=m, ms=7, mfc=c if m != "x" else None, mec="#fcfcfb" if m != "x" else c, mew=1.2 if m != "x" else 2, label=vl)
        for x_, y_ in zip(xs, ys): ax.annotate(f"{y_:.1f}", (x_, y_), xytext=(0, 6 if k != "csg-only" else -12), textcoords="offset points", ha="center", fontsize=7.5, color=c)
    ax.set_ylabel(lab); ax.set_title(f"({'ab'[i]}) 音場誤差 vs 凸部の高さ", loc="left", fontsize=11)
    ax2 = ax.secondary_xaxis("top", functions=(lambda x: x/100/LAM, lambda r: r*LAM*100)); ax2.set_xlabel("a / λ", fontsize=9); ax2.set_xticks([0.05, 0.1, 0.2, 0.5]); ax2.set_xticklabels(["0.05", "0.1", "0.2", "0.5"]); ax2.xaxis.set_minor_formatter(plt.NullFormatter()); ax2.tick_params(labelsize=8)
axes[0].legend(fontsize=8.5, frameon=False, loc="center right")
ax = axes[2]; ax.set_yscale("log")
for k, vl, c, m in variants[2:]:
    xs = [a*100 for a in data if k in data[a]]; ys = [data[a][k]["zones"]["bump"]["zero_rms_mm"] for a in data if k in data[a]]
    if xs: ax.plot(xs, ys, "-", color=c, lw=1.8, marker=m, ms=7, mfc=c, mec="#fcfcfb", mew=1.2, label=vl + "：凸部")
    ys2 = [data[a][k]["offset_rms_mm"] for a in data if k in data[a]]
    if xs: ax.plot(xs, ys2, "--", color=c, lw=1.4, marker=m, ms=5, mfc="#fcfcfb", mec=c, mew=1.2, label=vl + "：オフセット面")
xs = [a*100 for a in data if "csg-only" in data[a]]; ys = [data[a]["csg-only"]["zones"]["bump"]["zero_rms_mm"] for a in data if "csg-only" in data[a]]
if xs: ax.plot(xs, ys, ":", color=INK2, lw=1.4, marker="x", ms=7, mew=2, label="骨格：凸部（= 凸部そのものの大きさ）")
ax.set_ylabel("壁面 / オフセット面のずれ RMS (mm)"); ax.set_title("(c) 幾何誤差 vs 凸部の高さ", loc="left", fontsize=11); ax.legend(fontsize=7.5, frameon=False, loc="upper left")
fig.suptitle("凸部の大きさの掃引（第 3 段階の雛形）：L 形の下の壁の滑らかな凸部，同じソルバと幾何層", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE/"fig_bump_sweep.png", dpi=160); print("saved", {a: sorted(r) for a, r in data.items()})

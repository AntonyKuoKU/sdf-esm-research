# Amplification curve: neural-SDF geometry error (zero-set RMS of the collocation points, mm) -> field NMSE.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
for f in ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
HERE = Path(__file__).resolve().parent; R = json.loads((HERE/"stage1_results.json").read_text())
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
rooms = [r for r in ("lroom", "pillar") if r in R]
fig, axes = plt.subplots(2, len(rooms), figsize=(6.2*len(rooms), 8.6), facecolor="#fcfcfb", squeeze=False)
mode_col = {"sdf": BLUE, "igr": ORANGE}; wmark = {256: "o", 128: "s", 64: "^", 32: "v"}
for j, room in enumerate(rooms):
    base = R[room]["analytic"]
    for i, (key, lab) in enumerate((("bvp_refl_dB", "BVP 反射場 NMSE (dB)"), ("est_median_dB", "推定モード 全音場 NMSE 中央値 (dB，M=10，5 seeds)"))):
        ax = axes[i, j]; ax.set_facecolor("#fcfcfb"); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_xscale("log")
        ax.axhline(base[key], color=AQUA, lw=2, zorder=2); ax.annotate(f"解析 SDF {base[key]:.1f}", (1.05, base[key]), xytext=(0, 4), textcoords="offset points", fontsize=8.5, color=AQUA, transform=ax.get_yaxis_transform(), annotation_clip=False, ha="right")
        for k, run in R[room].items():
            if k == "analytic": continue
            mode, w = k.split("_w"); w = int(w)
            rows = [r for r in run["rows"] if "error" not in r]
            for oc in (False, True):
                rr = [r for r in rows if bool(r.get("oracle_corners", False)) == oc]
                if not rr: continue
                x = [max(r["zero_rms_mm"], 1e-2) for r in rr]; y = [r[key] for r in rr]
                ax.plot(x, y, "-", color=mode_col[mode], lw=1, alpha=0.5 if not oc else 0.3, zorder=3)
                ax.plot(x, y, wmark[w], color=mode_col[mode], ms=7, mfc=mode_col[mode] if not oc else "#fcfcfb", mec=mode_col[mode], mew=1.5, zorder=4)
                if not oc: ax.annotate(f"w{w}", (x[-1], y[-1]), xytext=(5, -3), textcoords="offset points", fontsize=7.5, color=mode_col[mode])
        xs_, ys_ = [], []
        for k, run in R[room].items():
            if k == "analytic": continue
            for r in run["rows"]:
                if "error" not in r and not r.get("oracle_corners") and r["zero_rms_mm"] < 20: xs_.append(np.log10(r["zero_rms_mm"])); ys_.append(r[key])
        if len(xs_) > 3:
            a_, b_ = np.polyfit(xs_, ys_, 1); xx = np.logspace(np.log10(0.15), np.log10(20), 20)
            ax.plot(xx, a_*np.log10(xx) + b_, "--", color=INK2, lw=1, zorder=2)
            ax.text(0.02, 0.96, f"破線：傾き {a_:.1f} dB / 誤差 10 倍（< 20 mm の点）", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK2)
        ax.axvline(10, color=INK2, lw=0.8, ls=":"); ax.text(10.5, ax.get_ylim()[1] - 1, "EXP9：1 cm の変位 ≈ −12.7 dB", fontsize=7.5, color=INK2, va="top")
        ax.set_xlabel("配置点の零等値面からのずれ RMS (mm)（neural SDF の壁面誤差）"); ax.set_ylabel(lab)
        ax.set_title(f"({'ab'[i]}{j+1}) {'L 形の部屋' if room=='lroom' else '柱のある部屋'}", loc="left", fontsize=11)
h = [Line2D([], [], color=BLUE, marker="o", ls="", label="メッシュ教師あり回帰 (sdf)"), Line2D([], [], color=ORANGE, marker="o", ls="", label="点群のみ，IGR 式 (igr)"),
     Line2D([], [], color=INK2, marker="o", ls="", mfc="#fcfcfb", label="白抜き = 壁面は neural，楔基底は真の角"), Line2D([], [], color=AQUA, lw=2, label="解析 SDF（基準）")]
h += [Line2D([], [], color=INK2, marker=m, ls="", label=f"幅 {w}") for w, m in wmark.items()]
fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("第 1 段階：neural SDF の壁面誤差 → 音場誤差\n同じソルバと幾何層；各線 = 1 回の学習の checkpoint 100…8000", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0.06, 1, 0.93)); fig.savefig(HERE/"fig_stage1_amplification.png", dpi=170); print("saved")

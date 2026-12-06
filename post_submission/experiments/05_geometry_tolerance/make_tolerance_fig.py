# Figure for chapter 4: reconstruction NMSE vs frequency per coarse model (M = 10), with/without objects, 3 rooms;
# plus the highest frequency at which each coarse model still beats the no-geometry baseline, and the M dependence.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager, gridspec
HERE = Path(__file__).resolve().parent
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
rows = {}
for rk in ("rect", "lroom", "ellipse"):
    p = HERE/f"tolerance{TAG}_{rk}.json"
    if p.exists(): rows.update(json.loads(p.read_text())["rows"])
MODELS = [("exact", "すべて正しい（上限）", "#0b0b0b", "-"), ("flat", "起伏を無視（平らな壁）", "#1baf7a", "-"), ("noobj", "物体を無視", "#1baf7a", "--"),
          ("rigid", "β = 0（剛壁）", "#8e5bd1", "-"), ("betamean", "β 一様（平均）", "#8e5bd1", "--"),
          ("shift1", "壁位置 ±1 cm", "#2a78d6", "-"), ("shift3", "±3 cm", "#2a78d6", "--"), ("shift10", "±10 cm", "#2a78d6", ":"), ("shift30", "±30 cm", "#2a78d6", "-."),
          ("tape", "巻尺（平ら・物体なし・剛）", "#e3a008", "-"), ("tape3", "巻尺 ＋ 3 cm", "#e3a008", "--"), ("nogeo", "幾何なし（基準）", "#e34948", "-")]
ROOMS = [("rect", "矩形"), ("lroom", "L 形"), ("ellipse", "楕円")]
fig = plt.figure(figsize=(18, 15), facecolor=BG); gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.25, left=0.05, right=0.99, top=0.9, bottom=0.08)
M0 = "10"
def med(fr, m, M): return fr[m][M]["median_dB"] if m in fr and M in fr[m] else np.nan
for j, (rk, rl) in enumerate(ROOMS):
    for i, objs in enumerate((1, 0)):
        key = f"{rk}_obj{objs}"; ax = fig.add_subplot(gs[i, j]); ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(f"({'abcdef'[i*3+j]}) {rl}，物体{'あり' if objs else 'なし'}：M = {M0} の再構成 NMSE", loc="left", fontsize=10.5)
        if key not in rows: continue
        fr = rows[key]["freqs"]; fs = sorted(fr, key=float); x = [float(f) for f in fs]
        for m, lab, c, ls in MODELS:
            if m == "noobj" and not objs: continue
            y = [med(fr[f], m, M0) for f in fs]
            if np.all(np.isnan(y)): continue
            ax.plot(x, y, ls, color=c, marker="o", ms=3.5, lw=1.5 if m in ("exact", "nogeo") else 1.2, label=lab)
        ax.set_xscale("log"); ax.set_xticks([100, 200, 300, 500, 700, 1000, 1500]); ax.set_xticklabels(["100", "200", "300", "500", "700", "1k", "1.5k"]); ax.minorticks_off(); ax.set_xlabel("Hz"); ax.set_ylabel("NMSE (dB)")
        if i == 0 and j == 0: fig.legend(*ax.get_legend_handles_labels(), fontsize=9.5, frameon=False, ncol=6, loc="upper left", bbox_to_anchor=(0.05, 0.955))
# (g) highest frequency at which the model beats the baseline by >= 3 dB, per model, objects on
ax = fig.add_subplot(gs[2, 0]); ax.set_facecolor(BG); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ms = [m for m in MODELS if m[0] not in ("nogeo", "exact")]; xx = np.arange(len(ms)); w = 0.27
for j, (rk, rl) in enumerate(ROOMS):
    key = f"{rk}_obj1"; vals = []
    for m, *_ in ms:
        if key not in rows: vals.append(np.nan); continue
        fr = rows[key]["freqs"]; fs = sorted(fr, key=float); top = 0
        for f in fs:
            v, bsl = med(fr[f], m, M0), med(fr[f], "nogeo", M0)
            if not np.isnan(v) and v <= bsl - 3: top = float(f)
        vals.append(top)
    ax.bar(xx + (j - 1)*w, vals, w, color=["#2a78d6", "#e34948", "#1baf7a"][j], label=rl)
ax.set_xticks(xx); ax.set_xticklabels([m[1] for m in ms], rotation=30, ha="right", fontsize=8.5); ax.set_ylabel("Hz"); ax.legend(fontsize=9, frameon=False)
ax.set_title(f"(g) 幾何なしの基準に 3 dB 以上勝てる最高周波数（M = {M0}，物体あり）", loc="left", fontsize=10.5)
# (h),(i) M dependence at 300 and 1000 Hz, rect with objects
for j, f0 in enumerate(("300", "1000")):
    ax = fig.add_subplot(gs[2, 1 + j]); ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    key = "rect_obj1"
    if key in rows and f0 in rows[key]["freqs"]:
        fr = rows[key]["freqs"][f0]
        for m, lab, c, ls in MODELS:
            if m not in fr: continue
            Ms = sorted(fr[m], key=lambda s: int(s) if s.isdigit() else 0); Ms = [M for M in Ms if M.isdigit()]
            ax.plot([int(M) for M in Ms], [fr[m][M]["median_dB"] for M in Ms], ls, color=c, marker="o", ms=3.5, lw=1.2, label=lab)
    ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 40]); ax.set_xticklabels(["5", "10", "20", "40"]); ax.minorticks_off(); ax.set_xlabel("マイク数 M"); ax.set_ylabel("NMSE (dB)")
    ax.set_title(f"({'hi'[j]}) 矩形・物体あり，{f0} Hz：マイク数の効果", loc="left", fontsize=10.5)
fig.suptitle("音場再構成に幾何はどの程度粗くて十分か：現実的な部屋（起伏 ±1 cm・物体・壁ごとの β）に対する粗いモデルの再構成誤差，SNR 30 dB" + ("，境界重みは leave-one-out で選択" if TAG else ""), x=0.05, y=0.985, ha="left", fontsize=13)
fig.savefig(HERE/f"fig_tolerance{TAG}.png", dpi=150, facecolor=BG); print("saved")

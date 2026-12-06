# Figure: grid-initialised joint identification.  Top: low-frequency misfit maps used for the initialisation (seed 0),
# bottom: final errors and closed loop, compared with the run started 20-25 cm off (ident_rect_objs.json).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE))
from rooms_real import make_rect
from scene import obj_outline
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
d = json.loads((HERE/"ident_rect_objs_grid.json").read_text()); runs = d["runs"]; freqs = d["args"]["freqs"]; T = make_rect(objs=True)
old = json.loads((EXP/"06_identification"/"5-2_rect_with_objects"/"ident_rect_objs.json").read_text())["runs"] if (EXP/"06_identification"/"5-2_rect_with_objects"/"ident_rect_objs.json").exists() else []
fig, axs = plt.subplots(2, 4, figsize=(20, 10), facecolor=BG); plt.subplots_adjust(left=0.04, right=0.99, top=0.88, bottom=0.07, wspace=0.32, hspace=0.42)
def draw_truth(ax):
    ax.plot(*np.vstack([T["outline"], T["outline"][:1]]).T, color="k", lw=1.2)
    for h in T["holes"]: ax.plot(*np.vstack([h, h[:1]]).T, color="k", lw=1.5)
    ax.plot(*T["src"], "r*", ms=9, mec="k"); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
# (a)(b) misfit maps of seed 0
r0 = runs[0]
for j, (key, lab) in enumerate((("disc", "円柱（1 個目）"), ("box", "箱（円柱を固定して 2 個目）"))):
    ax = axs[0][j]; g = r0["grid"][key]; xs, ys, Jm = np.array(g["xs"]), np.array(g["ys"]), np.array(g["J"], float)
    im = ax.pcolormesh(xs, ys, Jm, cmap="viridis_r", shading="nearest"); draw_truth(ax)
    iy, ix = np.unravel_index(np.nanargmin(Jm), Jm.shape); ax.plot(xs[ix], ys[iy], "wo", ms=9, mec="k", label="最小 = 開始値")
    ax.set_title(f"({'ab'[j]}) 200＋300 Hz の残差 J を物体中心の格子で評価：{lab}", loc="left", fontsize=10); plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="J (dB)")
    if j == 0: ax.legend(fontsize=8.5, frameon=False, loc="lower left")
# (c) final errors: grid-init vs 25-cm-off start
ax = axs[0][2]; ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
names = ["壁 max", "円柱中心", "円柱半径", "箱中心", "箱半幅", "箱半高"]; x = np.arange(len(names))
def errs(r): h = r["hist"][-1]; return [max(np.abs(r["wall_err_mm"])), h["disc_c_mm"], abs(h["disc_r_mm"]), h["rbox_c_mm"], abs(h["rbox_hw_mm"][0]), abs(h["rbox_hw_mm"][1])]
for j, (rs, lab, c) in enumerate(((old, "開始値 20〜25 cm ずれ", "#999"), (runs, "格子探索で初期化", "#2a78d6"))):
    if not rs: continue
    E = np.array([errs(r) for r in rs]); ax.bar(x + (j - 0.5)*0.38, np.median(E, 0), 0.38, color=c, label=lab)
    for k in range(len(names)): ax.plot(np.full(len(rs), x[k] + (j - 0.5)*0.38), E[:, k], "k.", ms=4)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9); ax.set_yscale("log"); ax.set_ylabel("|誤差| (mm)"); ax.axhline(10, color="#777", ls=":", lw=0.8); ax.legend(fontsize=8.5, frameon=False)
ax.set_title("(c) 最終誤差：初期化の違い", loc="left", fontsize=10.5)
# (d) closed loop
ax = axs[0][3]; ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for name, lab, c, ls in (("true", "真の部屋（上限）", "k", "-"), ("flat_trueobj", "平らな壁＋真の物体", "#777", "--"), ("est", "推定（格子初期化）", "#2a78d6", "-"), ("tape", "巻尺", "#e3a008", "-")):
    Y = np.array([r["recon_dB"][name] for r in runs if r["recon_dB"].get(name)]); ax.plot(freqs, np.median(Y, 0), ls, color=c, marker="o", ms=4, lw=1.5, label=lab)
if old: Y = np.array([r["recon_dB"]["est"] for r in old]); ax.plot(freqs, np.median(Y, 0), "-", color="#999", marker="o", ms=4, lw=1.5, label="推定（25 cm ずれ開始）")
ax.set_xscale("log"); ax.set_xticks(freqs); ax.set_xticklabels([f"{f:.0f}" for f in freqs]); ax.minorticks_off(); ax.set_xlabel("Hz"); ax.set_ylabel("再構成 NMSE (dB)"); ax.legend(fontsize=8.5, frameon=False)
ax.set_title("(d) 閉ループ再構成（M = 10，中央値）", loc="left", fontsize=10.5)
# (e-g) sketches per seed
for j, r in enumerate(runs[:3]):
    ax = axs[1][j]; draw_truth(ax)
    for lab, th, dd, rb, c, ls in (("開始値（格子）", r["theta0"], r["disc0"], r["rbox0"], "#999", ":"), ("推定", r["theta"], r["disc"], r["rbox"], "#2a78d6", "-")):
        x0, y0, x1, y1 = th; ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=c, ls=ls, lw=1.2, label=lab)
        for k, p in (("disc", dd), ("rbox", rb)): o = obj_outline(k, p); ax.plot(*np.vstack([o, o[:1]]).T, color=c, ls=ls, lw=1.2)
    ax.set_xlim(-0.4, 5.4); ax.set_ylim(-0.4, 4.4); h = r["hist"][-1]
    ax.set_title(f"({'efg'[j]}) seed {r['seed']}：壁 max {max(np.abs(r['wall_err_mm'])):.0f} mm，円柱 {h['disc_c_mm']:.0f} mm，箱 {h['rbox_c_mm']:.0f} mm", loc="left", fontsize=10)
    if j == 0: ax.legend(fontsize=8.5, frameon=False, loc="lower left")
ax = axs[1][3]; ax.axis("off")
ax.text(0, 0.95, "初期化の手順\n1. 壁は巻尺（±2〜3 cm），β 一様 0.03，物体なし\n2. 円柱（r 25 cm 仮定）の中心を 40 cm 格子で動かし，\n　200＋300 Hz の残差 J が最小の点を開始値に\n3. 円柱を固定し，箱（30×30 cm 仮定）で同じことを\n4. そこから 3 段階の勾配最適化（前回と同じ）\n\n格子評価 1 点 ≈ 0.3 s，2 物体で 1〜2 分\n灰色 = 前回（物体の開始値 20〜25 cm ずれ）", va="top", fontsize=10, transform=ax.transAxes)
fig.suptitle("第 5 章 物体込みの同定，低周波の格子探索で初期化（マイク 10 本，SNR 30 dB，200〜1000 Hz）", x=0.04, ha="left", fontsize=12.5)
fig.savefig(HERE/"fig_ident_rect_objs_grid.png", dpi=150, facecolor=BG); print("saved")

# Figure for the empty-room gallery upper bound: 10 shape thumbnails (outline, source, ES loop of the automatic
# rule at 500 Hz, corner angles, delta) + BVP / estimation vs frequency per shape + the four discretisations at 500 Hz.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager, gridspec
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
from geometry_sdf_proj import SDFGeometryProj
from autodelta import auto_discretisation
from rooms_gallery import GALLERY, ORDER
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
tag = sys.argv[1] if len(sys.argv) > 1 else ""
R = json.loads((HERE/f"gallery_upper{tag}.json").read_text()); rows = R["rows"]; freqs = [f"{f:.0f}" for f in R["args"]["freqs"]]
GROUP = {"circle": 0, "ellipse": 0, "rounded_rect": 0, "rect": 1, "triangle": 1, "hexagon": 1, "lroom": 2, "cross": 2, "star5_r0.5": 2, "star5_r0.6": 2}
GC = {0: "#1baf7a", 1: "#2a78d6", 2: "#e34948"}; GN = {0: "滑らか", 1: "凸多角形", 2: "再入角あり"}
LS = {"circle": "-", "ellipse": "--", "rounded_rect": ":", "rect": "-", "triangle": "--", "hexagon": ":", "lroom": "-", "cross": "--", "star5_r0.5": ":", "star5_r0.6": "-."}
order = [k for k in ORDER if k in rows]

def best(r):
    """the discretisation we report as the upper bound: fine spacing (0.4 delta) with wedge bases if present"""
    for k in ("fine+wedge", "fine", "auto+wedge", "auto"):
        if k in r and "bvp_refl_dB" in r[k]: return r[k]

fig = plt.figure(figsize=(17, 17), facecolor=BG)
gs = gridspec.GridSpec(4, 5, figure=fig, height_ratios=[0.9, 0.9, 1.1, 0.9], hspace=0.5, wspace=0.18, left=0.04, right=0.99, top=0.95, bottom=0.05)
for i, k in enumerate(order):
    ax = fig.add_subplot(gs[i//5, i % 5]); ax.set_facecolor(BG); ax.set_aspect("equal"); ax.axis("off")
    Rm = GALLERY[k](); out = Rm["outline"]; geo = SDFGeometryProj(Rm["sdf"](), Rm["bbox"])
    lam = 343.0/500.0; g = auto_discretisation(geo, lam)
    ax.fill(out[:, 0], out[:, 1], color="#f1f0ec", zorder=1); ax.plot(np.r_[out[:, 0], out[0, 0]], np.r_[out[:, 1], out[0, 1]], color=INK, lw=1.2, zorder=3)
    ax.scatter(g["Z"][:, 0], g["Z"][:, 1], s=3, color=GC[GROUP[k]], zorder=4, label="等価音源（自動規則，500 Hz）")
    ax.plot(*Rm["src"], marker="*", ms=11, color="#eb6834", mec=INK, mew=0.5, zorder=5)
    ang = sorted({round(a) for _, a in Rm["corners"]}); r5 = rows[k]["freqs"].get("500", {})
    b5 = best(r5) if r5 else None
    ttl = f"({chr(97+i)}) {rows[k]['label']}"
    sub = (f"δ {r5['auto']['delta_cm'][0]:.1f} cm，間隔 0.4δ，音源 {b5['B']}" + (f"，楔 {b5['n_wedge']}" if b5.get("n_wedge") else "") + f"\nBVP {b5['bvp_refl_dB']:.0f} / 推定 {b5['est_median_dB']:.0f} dB（500 Hz）") if b5 else ""
    ax.set_title(ttl, loc="left", fontsize=10.5, color=GC[GROUP[k]])
    x0, y0, x1, y1 = Rm["bbox"]; ax.text(x0, y0 - 0.12*(y1 - y0), sub, fontsize=8.5, va="top", ha="left", color=INK2)
    ax.set_xlim(x0 - 0.2, x1 + 0.2); ax.set_ylim(y0 - 0.32*(y1 - y0), y1 + 0.2)

x = np.arange(len(freqs))
axb = fig.add_subplot(gs[2, 0:3]); axe = fig.add_subplot(gs[2, 3:5]); axc = fig.add_subplot(gs[3, :])
for ax in (axb, axe, axc): ax.set_facecolor(BG); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for k in order:
    fr = rows[k]["freqs"]; yb = [best(fr[f])["bvp_refl_dB"] if f in fr else np.nan for f in freqs]; ye = [best(fr[f])["est_median_dB"] if f in fr else np.nan for f in freqs]
    axb.plot(x, yb, LS[k], color=GC[GROUP[k]], marker="o", ms=4, lw=1.4, label=rows[k]["label"])
    axe.plot(x, ye, LS[k], color=GC[GROUP[k]], marker="o", ms=4, lw=1.4, label=rows[k]["label"])
for ax, ttl in ((axb, "(k) BVP（マイクなし，真の形状，δ 自動・間隔 0.4δ ＋ 再入角の楔基底）"), (axe, "(l) 推定モード（M = 10，SNR 30 dB，3 seed 中央値）")):
    ax.set_xticks(x); ax.set_xticklabels([f + " Hz" for f in freqs]); ax.set_ylabel("NMSE (dB)"); ax.set_title(ttl, loc="left", fontsize=10.5)
axb.legend(fontsize=8.5, frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.12))
# (m) four discretisations at 500 Hz, BVP
keys = [("room", "部屋規則（δ=min(0.1λ,10 cm)，間隔 0.8δ）"), ("room+wedge", "部屋規則 ＋ 再入角の楔基底"), ("auto", "自動規則（内接半径から δ，間隔 0.8δ）"), ("auto+wedge", "自動規則 ＋ 楔基底"), ("fine", "間隔 0.4δ"), ("fine+wedge", "間隔 0.4δ ＋ 楔基底")]; w = 0.14
for j, (kk, lab) in enumerate(keys):
    vals = [rows[k]["freqs"]["500"].get(kk, {}).get("bvp_refl_dB", np.nan) if "500" in rows[k]["freqs"] else np.nan for k in order]
    axc.bar(np.arange(len(order)) + (j - 2.5)*w, vals, w, color=["#c9c7c1", "#9a9892", "#8fb6e8", "#2a78d6", "#7fd4b4", "#1baf7a"][j], label=lab)
axc.set_xticks(np.arange(len(order))); axc.set_xticklabels([rows[k]["label"] for k in order], fontsize=9.5)
axc.set_ylabel("BVP NMSE (dB)"); axc.set_title("(m) 500 Hz，BVP：離散化 6 通り（再入角は楔基底なしで −11〜−26 dB；間隔 0.4δ は凸多角形・星形で 5〜14 dB 改善，滑らかな形状では不変）", loc="left", fontsize=10.5); axc.legend(fontsize=9, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.1), ncol=3)
for xi in range(len(order)): axc.axvline(xi + 0.5, color=GRID, lw=0.8)
fig.suptitle("空の部屋 10 形状（面積 ≈ 20 m²）：真の SDF から ESM を組んだときの上限", x=0.04, y=0.995, ha="left", fontsize=13)
fig.savefig(HERE/f"fig_gallery_upper{tag}.png", dpi=150, facecolor=BG); print("saved")

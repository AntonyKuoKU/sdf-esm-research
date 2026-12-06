# E4 figure: (a) completion per variant (median/range), (b) fitted outlines vs truth for one configuration, (c) outline error.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
HERE = Path(__file__).resolve().parent; R = json.loads((HERE/"e4_results.json").read_text()); rows = R["rows"]; T = R["truth"]
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_UP, C_LO, C_D, C_L, C_BD = "#1baf7a", "#6b6b6b", "#eb6834", "#e34948", "#eda100"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), facecolor=BG, gridspec_kw=dict(width_ratios=[1.15, 1, 0.9]))
for ax in axes: ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax = axes[0]; ax.grid(True, axis="x", color=GRID)
items = [("真の三葉形（上限）", C_UP, [r["upper_mean_dB"] for r in rows], [r["upper"][2] for r in rows]),
         ("三葉モデル (5 パラメータ) の推定", C_L, [r["fits"]["lobe3"]["completion_mean_dB"] for r in rows], [r["fits"]["lobe3"]["completion"][2] for r in rows]),
         ("円柱モデル (3 パラメータ) の推定", C_D, [r["fits"]["disc"]["completion_mean_dB"] for r in rows], [r["fits"]["disc"]["completion"][2] for r in rows]),
         ("最良の円（真の中心，r = r0）", C_BD, [r["bestdisc_mean_dB"] for r in rows], [r["bestdisc"][2] for r in rows]),
         ("柱なし（下限）", C_LO, [r["lower_mean_dB"] for r in rows], None)]
y = np.arange(len(items))[::-1]
for yi, (lab, c, v3, v1) in zip(y, items):
    ax.errorbar(np.median(v3), yi + 0.12, xerr=[[np.median(v3) - min(v3)], [max(v3) - np.median(v3)]], fmt="o", color=c, ms=9, mec=BG, capsize=3)
    ax.annotate(f"{np.median(v3):.1f}", (np.median(v3), yi + 0.12), xytext=(6, 4), textcoords="offset points", fontsize=9.5, color=c)
    if v1 is not None:
        ax.errorbar(np.median(v1), yi - 0.14, xerr=[[np.median(v1) - min(v1)], [max(v1) - np.median(v1)]], fmt="s", color=c, ms=7, mec=BG, capsize=3, alpha=0.7)
        ax.annotate(f"{np.median(v1):.1f}", (np.median(v1), yi - 0.14), xytext=(6, -10), textcoords="offset points", fontsize=9, color=c, alpha=0.9)
ax.set_yticks(y); ax.set_yticklabels([i[0] for i in items]); ax.set_xlabel("補完 NMSE (dB)　● 3 周波数平均　■ 1 kHz　← 良い")
ax.set_title(f"(a) モデルの自由度と補完精度（M = {rows[0]['M']}，{len(rows)} 配置）", loc="left")
ax = axes[1]; ax.set_aspect("equal"); r0 = rows[0]
th = np.linspace(0, 2*np.pi, 720); rt = T["r0"] + T["a3"]*np.cos(3*(th - T["phi"])); ax.plot(T["c"][0] + rt*np.cos(th), T["c"][1] + rt*np.sin(th), color=C_UP, lw=3, label="真の三葉形")
xd = r0["fits"]["disc"]["x"]; ax.plot(xd[0] + xd[2]*np.cos(th), xd[1] + xd[2]*np.sin(th), "--", color=C_D, lw=2, label=f"円柱の推定（r = {xd[2]*100:.1f} cm）")
xl = r0["fits"]["lobe3"]["x"]; rl = xl[2] + xl[3]*np.cos(3*(th - xl[4])); ax.plot(xl[0] + rl*np.cos(th), xl[1] + rl*np.sin(th), "-", color=C_L, lw=2, label=f"三葉の推定（r0 {xl[2]*100:.1f}, a3 {xl[3]*100:.1f} cm, φ {np.degrees(xl[4]):.0f}°）")
ax.plot(*T["c"], "+", color=INK, ms=12, mew=2); ax.set_xlim(T["c"][0] - 0.6, T["c"][0] + 0.6); ax.set_ylim(T["c"][1] - 0.6, T["c"][1] + 0.6); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.set_title("(b) 推定した輪郭（配置 0）", loc="left"); ax.legend(frameon=False, fontsize=9, loc="upper left")
ax = axes[2]; ax.set_yscale("log")
for i, (model, c, lab) in enumerate((("disc", C_D, "円柱モデル"), ("lobe3", C_L, "三葉モデル"))):
    rms = [r["fits"][model]["shape_rms_mm"] for r in rows]; mx = [r["fits"][model]["shape_max_mm"] for r in rows]
    ax.bar(i - 0.18, np.median(rms), 0.34, color=c, label=f"{lab}：RMS"); ax.bar(i + 0.18, np.median(mx), 0.34, color=c, alpha=0.45, label=f"{lab}：最大")
    ax.annotate(f"{np.median(rms):.1f}", (i - 0.18, np.median(rms)), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9.5)
    ax.annotate(f"{np.median(mx):.1f}", (i + 0.18, np.median(mx)), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9.5)
ax.axhline(T["a3"]*1e3, color=INK2, lw=0.8, ls=":"); ax.text(1.45, T["a3"]*1e3*1.1, "葉の振幅 a3 = 40 mm", fontsize=9, color=INK2, ha="right")
ax.set_xticks([0, 1]); ax.set_xticklabels(["円柱モデル", "三葉モデル"]); ax.set_ylabel("推定輪郭と真の輪郭の距離 (mm)，中央値"); ax.set_title("(c) 形状誤差", loc="left"); ax.legend(frameon=False, fontsize=9, loc="upper right")
fig.suptitle("E4：形状の不一致。真値は三葉形の柱（r0 45 cm，葉の振幅 4 cm = 0.12 λ）。円柱モデルで当てはめるとどこで頭打ちになるか，自由度を足すと戻るか", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(HERE/"fig_e4.png", dpi=160); print("saved", len(rows), "rows")

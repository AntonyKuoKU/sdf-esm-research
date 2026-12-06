# E5 figure: (a) completion per configuration vs bounds, (b) estimated bump profiles vs truth, (c) parameter errors.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, glob, numpy as np, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent
from rooms_hybrid import bump_profile
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
files = [f for f in sorted(glob.glob(str(HERE/"e5_results_a*.json"))) if "_grid" not in f and "_offsetinit" not in f]
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_UP, C_LO, C_E = "#1baf7a", "#6b6b6b", "#e34948"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(len(files), 3, figsize=(17, 5.2*len(files)), facecolor=BG, squeeze=False, gridspec_kw=dict(width_ratios=[1, 1.3, 0.9]))
for k, f in enumerate(files):
    R = json.loads(Path(f).read_text()); rows = R["rows"]; T = R["true"]; a_cm = T[1]*100
    for ax in axes[k]: ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True)
    ax = axes[k, 0]; x = np.arange(len(rows))
    ax.plot(x, [r["upper_mean_dB"] for r in rows], "o", color=C_UP, ms=9, mec=BG, label="上限：真の凸部")
    ax.plot(x, [r["completion_mean_dB"] for r in rows], "D", color=C_E, ms=9, mec=BG, label="推定した凸部")
    ax.plot(x, [r["lower_mean_dB"] for r in rows], "s", color=C_LO, ms=8, mec=BG, label="下限：凸部なし（L 字のみ）")
    for xi, r in zip(x, rows): ax.annotate(f"{r['completion_mean_dB']:.1f}", (xi, r["completion_mean_dB"]), xytext=(7, -3), textcoords="offset points", fontsize=9, color=C_E)
    ax.set_xticks(x); ax.set_xticklabels([f"配置 {r['seed']}" for r in rows]); ax.set_ylabel("補完 NMSE (dB)，3 周波数平均"); ax.set_title(f"(a) 凸部高さ {a_cm:.0f} cm：補完精度（M = {R['args']['M']}）", loc="left"); ax.legend(frameon=False, fontsize=9.5, loc="center right")
    ax = axes[k, 1]; xs = np.linspace(2.0, 3.6, 600)
    ax.plot(xs, bump_profile((xs - T[0])/T[2], T[1])*100, color=C_UP, lw=3.5, label="真の凸部")
    for r in rows: ax.plot(xs, bump_profile((xs - r["x"][0])/r["x"][2], r["x"][1])*100, "--", color=C_E, lw=1.5, alpha=0.8, label="推定" if r["seed"] == 0 else None)
    r0 = rows[0]; ax.plot(xs, bump_profile((xs - r0["x0"][0])/r0["x0"][2], r0["x0"][1])*100, ":", color=INK2, lw=1.5, label="初期値（配置 0，格子探索の最良点）")
    ax.set_xlabel("壁に沿った位置 x (m)"); ax.set_ylabel("壁からの高さ (cm)"); ax.set_title("(b) 推定した凸部の形（5 配置）", loc="left"); ax.legend(frameon=False, fontsize=9.5)
    ax = axes[k, 2]; labels = ["位置 x0", "高さ a", "半幅 W", "輪郭 RMS"]; vals = [[abs(r["x0_err_mm"]) for r in rows], [abs(r["a_err_mm"]) for r in rows], [abs(r["W_err_mm"]) for r in rows], [r["profile_rms_mm"] for r in rows]]
    ax.set_yscale("log")
    for i, v in enumerate(vals): ax.plot(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), np.maximum(v, 0.05), "o", color=C_E, ms=7, alpha=0.8, mec=BG); ax.hlines(np.median(v), i - 0.3, i + 0.3, color=C_E, lw=2.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels); ax.set_ylabel("絶対誤差 (mm)，点 = 配置，線 = 中央値"); ax.set_title("(c) パラメータ誤差", loc="left")
fig.suptitle("E5：壁の細部を未知数に。既知の L 字骨格 + 未知の凸部 (x0, a, W) をマイク観測から推定\n周波数ホッピング，M = 10，SNR 30 dB。初期値：位置 ±30 cm・高さ 5 cm・半幅 30 cm（配置 0 は壁に沿った 1 次元格子探索で初期化）", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.91)); fig.savefig(HERE/"fig_e5.png", dpi=160); print("saved", files)

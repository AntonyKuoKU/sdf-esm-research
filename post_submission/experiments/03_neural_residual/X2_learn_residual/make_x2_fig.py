# X2 figure: neural residual learned from microphones vs the 3-parameter estimate (E5) and the truth.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import json, glob, numpy as np, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent
from rooms_hybrid import bump_profile
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_T, C_E5, C_NN, C_NL = "#1baf7a", "#eb6834", "#e34948", "#2a78d6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
X2 = {int(Path(f).stem.split("seed")[1]): json.loads(Path(f).read_text()) for f in glob.glob(str(HERE/"x2_seed[0-9].json"))}
NL = json.loads((HERE/"x2_seed0_noiseless.json").read_text()) if (HERE/"x2_seed0_noiseless.json").exists() else None
E5 = {r["seed"]: r for r in json.loads((EXP/"02_inverse_known_room"/"E5_wall_detail"/"e5_results_a0.1.json").read_text())["rows"]}
TRUE = (2.8, 0.10, 0.40); seeds = sorted(X2)
fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), facecolor=BG, gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
for ax in axes: ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax = axes[0]; xs = np.linspace(1.6, 4.0, 600); ax.plot(xs, bump_profile((xs - TRUE[0])/TRUE[2], TRUE[1])*100, color=C_T, lw=3.5, label="真の凸部")
for s in seeds:
    P = np.array(X2[s]["profile_xy"]); ax.plot(P[:, 0], P[:, 1]*100, "-", color=C_NN, lw=1.6, alpha=0.85, label="神経残差（マイク観測から学習，3 配置）" if s == seeds[0] else None)
    e = E5[s]["x"]; ax.plot(xs, bump_profile((xs - e[0])/e[2], e[1])*100, "--", color=C_E5, lw=1.4, alpha=0.9, label="3 パラメータ推定（E5）" if s == seeds[0] else None)
if NL: P = np.array(NL["profile_xy"]); ax.plot(P[:, 0], P[:, 1]*100, "-", color=C_NL, lw=1.8, label="神経残差，雑音なし（配置 0）")
ax.set_xlabel("壁に沿った位置 x (m)"); ax.set_ylabel("壁からの高さ (cm)"); ax.set_title("(a) 推定した底壁の形状", loc="left"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
ax = axes[1]; names = ["壁面誤差 RMS", "凸部輪郭 RMS", "凸部輪郭 最大"]
for i, (key_nn, key_e5) in enumerate((("zero_rms_mm", None), ("profile_rms_mm", "profile_rms_mm"), ("profile_max_mm", "profile_max_mm"))):
    v_nn = [X2[s]["evals"][-1][key_nn] for s in seeds]
    ax.plot(np.full(len(v_nn), i) - 0.12 + np.linspace(-0.05, 0.05, len(v_nn)), v_nn, "o", color=C_NN, ms=8, mec=BG); ax.hlines(np.median(v_nn), i - 0.3, i + 0.0, color=C_NN, lw=2.5)
    if key_e5:
        v5 = [E5[s][key_e5] for s in seeds]; ax.plot(np.full(len(v5), i) + 0.18 + np.linspace(-0.05, 0.05, len(v5)), v5, "s", color=C_E5, ms=7, mec=BG); ax.hlines(np.median(v5), i + 0.05, i + 0.32, color=C_E5, lw=2.5)
    if NL: ax.plot(i - 0.12, NL["evals"][-1][key_nn], "D", color=C_NL, ms=8, mec=BG)
ax.set_yscale("log"); ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_ylabel("誤差 (mm)")
ax.set_title("(b) 幾何誤差：● 神経残差　■ 3 パラメータ　◆ 雑音なし", loc="left")
ax = axes[2]
for s in seeds:
    ev = X2[s]["evals"]; ax.plot(range(len(ev)), [e["completion_mean_dB"] for e in ev], "-o", color=C_NN, ms=7, mec=BG, lw=1.6, alpha=0.85, label="神経残差" if s == seeds[0] else None)
    ax.hlines(E5[s]["upper_mean_dB"], -0.2, len(ev) - 0.8, color=C_T, lw=1.2, ls="--", label="上限（真の凸部）" if s == seeds[0] else None)
    ax.hlines(E5[s]["completion_mean_dB"], -0.2, len(ev) - 0.8, color=C_E5, lw=1.2, ls=":", label="3 パラメータ推定" if s == seeds[0] else None)
if NL: ev = NL["evals"]; ax.plot(range(len(ev)), [e["completion_mean_dB"] for e in ev], "-D", color=C_NL, ms=7, mec=BG, lw=1.6, label="神経残差，雑音なし")
ax.set_xticks(range(4)); ax.set_xticklabels(["初期\n(L 字のみ)", "500 Hz\n150 歩", "+700 Hz\n150 歩", "+1 kHz\n200 歩"]); ax.set_ylabel("補完 NMSE (dB)，3 周波数平均"); ax.set_title("(c) 学習の段階ごとの補完精度", loc="left"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
fig.suptitle("X2：壁面の神経残差をマイク観測のみから学習（微分可能な順問題，随伴勾配）。既知の L 字骨格 + 未知の凸部，M = 10，SNR 30 dB，周波数を段階的に追加", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(HERE/"fig_x2.png", dpi=160); print("saved", seeds, "noiseless" if NL else "")

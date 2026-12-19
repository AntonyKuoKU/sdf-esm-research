# Figure: joint identification of walls + admittances + two objects on the realistic rectangle.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager, patches
HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE))
from rooms_real import make_rect
from scene import obj_outline
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
WALLS = ["下 (y₀)", "右 (x₁)", "上 (y₁)", "左 (x₀)"]; COL = ["#2a78d6", "#e34948", "#1baf7a", "#e3a008"]
d = json.loads((HERE/"ident_rect_objs.json").read_text()); runs = d["runs"]; freqs = d["args"]["freqs"]; T = make_rect(objs=True)
fig = plt.figure(figsize=(20, 10), facecolor=BG); gs = fig.add_gridspec(2, 4, left=0.045, right=0.99, top=0.88, bottom=0.07, wspace=0.28, hspace=0.42)
axs = [[fig.add_subplot(gs[i, j]) for j in range(4)] for i in range(2)]
for row in axs:
    for ax in row: ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
# (a) convergence: walls (max over 4) and object centres
ax = axs[0][0]
for r in runs:
    H = r["hist"]; it = [h["it"] for h in H]
    ax.plot(it, [max(h["wall_err_mm"]) for h in H], color="#2a78d6", lw=1.2, label="壁（4 辺の最大）" if r["seed"] == 0 else None)
    ax.plot(it, [h["disc_c_mm"] for h in H], color="#e34948", lw=1.2, label="円柱の中心" if r["seed"] == 0 else None)
    ax.plot(it, [h["rbox_c_mm"] for h in H], color="#1baf7a", lw=1.2, label="箱の中心" if r["seed"] == 0 else None)
n3 = d["args"]["iters"]//3
for x in (n3, 2*n3): ax.axvline(x, color="#999", lw=0.8, ls=":")
for xx, lab in ((0.02, "物体中心のみ\n200・300 Hz"), (0.36, "物体＋β\n全周波数"), (0.70, "全部同時")): ax.text(xx, 0.03, lab, fontsize=8.5, color="#555", transform=ax.transAxes, va="bottom")
ax.set_yscale("log"); ax.axhline(10, color="#777", ls=":", lw=0.8); ax.set_xlabel("反復"); ax.set_ylabel("誤差 (mm)"); ax.legend(fontsize=8.5, frameon=False)
ax.set_title("(a) 収束（seed 3 本，3 段階）", loc="left", fontsize=10.5)
# (b) final errors per quantity
ax = axs[0][1]; names = WALLS + ["円柱中心", "円柱半径", "箱中心", "箱幅", "箱高"]; x = np.arange(len(names)); w = 0.8/len(runs)
for j, r in enumerate(runs):
    h = r["hist"][-1]; vals = list(np.abs(r["wall_err_mm"])) + [h["disc_c_mm"], abs(h["disc_r_mm"]), h["rbox_c_mm"], abs(h["rbox_hw_mm"][0]), abs(h["rbox_hw_mm"][1])]
    v0 = list(np.abs(1e3*(np.array(r["theta0"]) - np.array([0, 0, 5, 4])))) + [1e3*np.linalg.norm(np.array(r["disc0"][:2]) - np.array(r["disc_true"][:2])), 1e3*abs(r["disc0"][2] - r["disc_true"][2]), 1e3*np.linalg.norm(np.array(r["rbox0"][:2]) - np.array(r["rbox_true"][:2])), 1e3*abs(r["rbox0"][2] - r["rbox_true"][2]), 1e3*abs(r["rbox0"][3] - r["rbox_true"][3])]
    ax.bar(x + (j - (len(runs) - 1)/2)*w, np.maximum(vals, 0.05), w, color="#2a78d6", alpha=0.5 + 0.5*j/max(1, len(runs) - 1), label=f"seed {r['seed']}")
    ax.plot(x + (j - (len(runs) - 1)/2)*w, v0, "kv", ms=4, label="開始値" if j == 0 else None)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9); ax.set_yscale("log"); ax.set_ylabel("|誤差| (mm)"); ax.axhline(10, color="#777", ls=":", lw=0.8); ax.legend(fontsize=8.5, frameon=False)
ax.set_title("(b) 最終誤差（▼ = 開始値）", loc="left", fontsize=10.5)
# (c) beta plane
ax = axs[0][2]; bt = np.array(runs[0]["beta_true"])
for wv in range(4):
    ax.plot(bt[wv, 0], bt[wv, 1], "*", color=COL[wv], ms=14, mec="k", label="真値（色 = 壁）" if wv == 0 else None)
    for r in runs: be = np.array(r["betas"]); ax.plot(be[wv, 0], be[wv, 1], "o", color=COL[wv], ms=6, alpha=0.7)
ax.plot([], [], "o", color="#777", label="推定（seed 別）"); ax.plot(0.03, 0.0, "k+", ms=10, label="開始値 0.03"); ax.set_xlabel("Re β"); ax.set_ylabel("Im β"); ax.legend(fontsize=8.5, frameon=False)
ax.set_title("(c) 壁ごとのアドミタンス", loc="left", fontsize=10.5)
# (d) closed loop
ax = axs[0][3]
for name, lab, c, ls in (("true", "真の部屋（上限）", "k", "-"), ("flat_trueobj", "平らな壁＋真の物体（到達可能な上限）", "#777", "--"), ("est", "推定した部屋", "#2a78d6", "-"), ("start", "開始値", "#2a78d6", ":"), ("tape", "巻尺（物体なし・剛壁）", "#e3a008", "-")):
    Y = np.array([r["recon_dB"][name] for r in runs]); ax.plot(freqs, np.median(Y, 0), ls, color=c, marker="o", ms=4, lw=1.5, label=lab)
ax.set_xscale("log"); ax.set_xticks(freqs); ax.set_xticklabels([f"{f:.0f}" for f in freqs]); ax.minorticks_off(); ax.set_xlabel("Hz"); ax.set_ylabel("再構成 NMSE (dB)"); ax.legend(fontsize=8.5, frameon=False)
ax.set_title("(d) 閉ループ：推定した幾何で再構成（M = 10，中央値）", loc="left", fontsize=10.5)
# (e-g) room sketches per seed: truth vs start vs estimate
for j, r in enumerate(runs[:3]):
    ax = axs[1][j]; ax.set_aspect("equal"); ax.grid(False)
    ax.plot(*np.vstack([T["outline"], T["outline"][:1]]).T, color="k", lw=1.2, label="真値")
    for h in T["holes"]: ax.plot(*np.vstack([h, h[:1]]).T, color="k", lw=1.2)
    for lab, th, dd, rb, c, ls in (("開始値", r["theta0"], r["disc0"], r["rbox0"], "#999", ":"), ("推定", r["theta"], r["disc"], r["rbox"], "#2a78d6", "-")):
        x0, y0, x1, y1 = th; ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=c, ls=ls, lw=1.2, label=lab)
        for k, p in (("disc", dd), ("rbox", rb)):
            o = obj_outline(k, p); ax.plot(*np.vstack([o, o[:1]]).T, color=c, ls=ls, lw=1.2)
    ax.plot(*T["src"], "r*", ms=9, mec="k"); ax.set_xlim(-0.4, 5.4); ax.set_ylim(-0.4, 4.4); ax.set_xticks([]); ax.set_yticks([])
    h = r["hist"][-1]; ax.set_title(f"({'efg'[j]}) seed {r['seed']}：壁 max {max(np.abs(r['wall_err_mm'])):.0f} mm，円柱 {h['disc_c_mm']:.0f} mm，箱 {h['rbox_c_mm']:.0f} mm", loc="left", fontsize=10)
    if j == 0: ax.legend(fontsize=8.5, frameon=False, loc="lower left")
ax = axs[1][3]; ax.axis("off")
ax.text(0, 0.95, "設定\n真値：現実的な矩形（起伏 ±1 cm，壁ごとの β，\n　円柱 r 30 cm ＋ 角丸の箱 35×25 cm）\n未知数：壁 4 ＋ 複素アドミタンス 4 ＋ 円柱 (中心, 半径)\n　＋ 箱 (中心, 半幅, 半高) ＝ 19 実数\n既知：物体の種類と個数，音源位置\n開始値：巻尺 ±2〜3 cm，β 一様 0.03，\n　物体の中心 20〜25 cm ずれ，寸法 5 cm ずれ\nマイク 10 本，SNR 30 dB，200〜1000 Hz 5 周波数\n段階 1：物体の中心のみ，200・300 Hz\n段階 2：物体 ＋ β，全周波数\n段階 3：全部同時．Adam 150 反復", va="top", fontsize=10, transform=ax.transAxes)
fig.suptitle("第 5 章 物体込みの同定：壁 ＋ 壁ごとのアドミタンス ＋ 2 個の物体を同時に推定（物体の種類・個数は既知，位置は 20〜25 cm ずれから）", x=0.045, ha="left", fontsize=12.5)
fig.savefig(HERE/"fig_ident_rect_objs.png", dpi=150, facecolor=BG); print("saved")

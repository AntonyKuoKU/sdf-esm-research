# Figure for the first chapter-5 identification: clean rectangle + 4 admittances fitted to the realistic rectangle.
# Rows: without objects / with (unmodelled) objects.  (a) convergence of wall errors, (b) final wall errors per seed,
# (c) estimated vs true admittances, (d) closed-loop reconstruction NMSE per frequency (estimated room vs start vs tape vs true).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
WALLS = ["下 (y₀)", "右 (x₁)", "上 (y₁)", "左 (x₀)"]; COL = ["#2a78d6", "#e34948", "#1baf7a", "#e3a008"]
rows = [(0, "物体なし"), (1, "物体あり（モデルには入れない）")]
fig, axs = plt.subplots(2, 4, figsize=(20, 9.5), facecolor=BG); plt.subplots_adjust(left=0.045, right=0.99, top=0.88, bottom=0.08, wspace=0.28, hspace=0.45)
for i, (o, lab) in enumerate(rows):
    p = HERE/f"ident_rect_obj{o}.json"
    for ax in axs[i]: ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    if not p.exists(): continue
    d = json.loads(p.read_text()); runs = d["runs"]; freqs = d["args"]["freqs"]
    ax = axs[i, 0]
    for r in runs:
        E = np.array([h["wall_err_mm"] for h in r["hist"]])
        for w in range(4): ax.plot(E[:, w], color=COL[w], lw=1, alpha=0.8, label=WALLS[w] if r["seed"] == 0 else None)
    ax.set_yscale("log"); ax.set_xlabel("反復"); ax.set_ylabel("壁位置の誤差 |Δ| (mm)"); ax.axhline(10, color="#777", ls=":", lw=0.8); ax.text(0, 11, "1 kHz の λ/30 ≈ 11 mm", fontsize=8.5, color="#555")
    ax.set_title(f"({'ae'[i]}) {lab}：収束（seed 3 本）", loc="left", fontsize=10.5); ax.legend(fontsize=8.5, frameon=False, ncol=2)
    ax = axs[i, 1]; x = np.arange(4); w = 0.8/len(runs)
    for j, r in enumerate(runs):
        ax.bar(x + (j - (len(runs) - 1)/2)*w, np.abs(r["wall_err_mm"]), w, color="#2a78d6", alpha=0.5 + 0.5*j/max(1, len(runs) - 1), label=f"seed {r['seed']}")
        ax.plot(x + (j - (len(runs) - 1)/2)*w, np.abs(1e3*(np.array(r["theta0"]) - np.array([0, 0, 5, 4]))), "kv", ms=4, label="開始値" if j == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels(WALLS); ax.set_ylabel("|誤差| (mm)"); ax.set_yscale("log"); ax.axhline(10, color="#777", ls=":", lw=0.8)
    ax.set_title(f"({'bf'[i]}) 最終の壁位置誤差（▼ = 開始値）", loc="left", fontsize=10.5); ax.legend(fontsize=8.5, frameon=False)
    ax = axs[i, 2]; bt = np.array(runs[0]["beta_true"])
    for wv in range(4):
        ax.plot(bt[wv, 0], bt[wv, 1], "*", color=COL[wv], ms=14, mec="k", label="真値（色 = 壁）" if wv == 0 else None)
        for r in runs: be = np.array(r["betas"]); ax.plot(be[wv, 0], be[wv, 1], "o", color=COL[wv], ms=6, alpha=0.7)
    ax.plot([], [], "o", color="#777", label="推定（seed 別）"); ax.plot(0.03, 0.0, "k+", ms=10, label="開始値 0.03")
    ax.set_xlabel("Re β"); ax.set_ylabel("Im β"); ax.set_title(f"({'cg'[i]}) 壁ごとのアドミタンス：真値 (★) と推定 (●)", loc="left", fontsize=10.5); ax.legend(fontsize=8.5, frameon=False)
    ax = axs[i, 3]
    for name, lab2, c, ls in (("true", "真の部屋（上限）", "k", "-"), ("est", "推定した部屋", "#2a78d6", "-"), ("start", "開始値（巻尺 ±3 cm，β 一様）", "#2a78d6", ":"), ("tape", "巻尺（真の寸法・剛壁）", "#e3a008", "-")):
        Y = np.array([r["recon_dB"][name] for r in runs]); ax.plot(freqs, np.median(Y, 0), ls, color=c, marker="o", ms=4, lw=1.5, label=lab2)
    ax.set_xscale("log"); ax.set_xticks(freqs); ax.set_xticklabels([f"{f:.0f}" for f in freqs]); ax.minorticks_off(); ax.set_xlabel("Hz"); ax.set_ylabel("再構成 NMSE (dB)")
    ax.set_title(f"({'dh'[i]}) 閉ループ：推定した幾何で再構成（M = 10，中央値）", loc="left", fontsize=10.5); ax.legend(fontsize=8.5, frameon=False)
fig.suptitle("第 5 章 最初の同定：現実的な矩形（起伏 ±1 cm，壁ごとの β）に，起伏のない矩形 4 辺 ＋ 壁ごとの複素アドミタンス 4 個を伴随勾配で当てはめる（マイク 10 本，200〜1000 Hz の 5 周波数，SNR 30 dB）", x=0.045, ha="left", fontsize=12.5)
fig.savefig(HERE/"fig_ident_rect.png", dpi=150, facecolor=BG); print("saved")

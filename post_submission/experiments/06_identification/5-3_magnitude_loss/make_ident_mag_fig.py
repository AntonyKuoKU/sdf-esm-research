# Figure for 5-3: phase-less identification.  (a-c) residual landscape along x1 (complex vs |p| loss) at 300 Hz, 1 kHz, 5 freqs;
# (d) convergence of the wall rms error for complex / |p| loss from 3 cm and 10 cm start errors; (e) final wall and beta errors;
# (f) closed-loop reconstruction with the estimated rooms.  Reads landscape.json, ident_rect_obj0{,_mag3,_mag10,_cpx10}.json -> fig_ident_mag.png
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import find  # results of other experiments
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
TH = np.array([0, 0, 5, 4]); C = 343.0
fig, axs = plt.subplots(3, 3, figsize=(18, 15), facecolor=BG); plt.subplots_adjust(left=0.05, right=0.99, top=0.91, bottom=0.05, wspace=0.34, hspace=0.42)
for ax in axs.ravel(): ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
# ---- landscape, M = 10 (row 0) and M = 40 (row 1)
for row, fn, Mlab, abc in ((0, "landscape.json", "M = 10", "abc"), (1, "landscape_M40.json", "M = 40", "def")):
    if not (HERE/fn).exists(): continue
    L = json.loads((HERE/fn).read_text()); F = L["freqs"]
    keys = [k for k in L["complex"]]; dxs = np.array([float(k) for k in keys]); o = np.argsort(dxs); dxs = dxs[o]
    Jc = np.array([L["complex"][k] for k in keys])[o]; Jm = np.array([L["mag"][k] for k in keys])[o]
    for j, (sel, ttl) in enumerate((([F.index(300)], "300 Hz（λ/30 = 38 mm）"), ([F.index(1000)], "1 kHz（λ/30 = 11 mm）"), (list(range(len(F))), "5 周波数の和 200〜1000 Hz"))):
        ax = axs[row, j]; yc = 10*np.log10(np.sum(Jc[:, sel], 1)); ym = 10*np.log10(np.sum(Jm[:, sel], 1))
        ax.plot(dxs, yc, "-", color="#2a78d6", lw=1.8, label="複素音場の残差（位相あり）"); ax.plot(dxs, ym, "--", color="#e34948", lw=1.8, label="|p| の残差（脱位相）")
        ax.axvline(0, color="#777", lw=0.8, ls=":"); ax.set_xlabel("右壁 x₁ のずれ (cm)"); ax.set_ylabel("残差 J (dB)"); ax.set_title(f"({abc[j]}) 残差地形 {Mlab}：{ttl}", loc="left", fontsize=10.5)
        if j > 0:
            lam = C/1000; ax.axvspan(-100*lam/2, 100*lam/2, color="#999", alpha=0.12, lw=0); ax.text(100*lam/2 + 0.5, ax.get_ylim()[1] - 1.5, "±λ/2 (1 kHz)", fontsize=8.5, color="#666")
        if row == 0 and j == 0: ax.legend(fontsize=9, frameon=False, loc="lower right")
# ---- identification runs
runs = {}
for tag, lab, col, ls in (("", "複素 M10，開始 ±3 cm（5-1）", "#2a78d6", "-"), ("_cpx10", "複素 M10，開始 ±10 cm", "#2a78d6", "--"), ("_cpx10_M40", "複素 M40，開始 ±10 cm", "#7fb3e6", "--"),
                          ("_mag3", "|p| M10，開始 ±3 cm", "#e34948", "-"), ("_mag10", "|p| M10，開始 ±10 cm", "#e34948", "--"), ("_mag3_M40", "|p| M40，開始 ±3 cm", "#f0a3a2", "-"), ("_mag10_M40", "|p| M40，開始 ±10 cm", "#f0a3a2", "--")):
    p = find(f"ident_rect_obj0{tag}.json", HERE)   # the +-3 cm reference run is stored in 5-1
    if p.exists(): runs[tag] = (lab, col, ls, json.loads(p.read_text())["runs"])
ax = axs[2, 0]
for tag, (lab, col, ls, rs) in runs.items():
    for r in rs:
        E = np.sqrt(np.mean(np.array([h["wall_err_mm"] for h in r["hist"]])**2, 1)); ax.plot(E, ls, color=col, lw=1.2, alpha=0.8, label=lab if r["seed"] == 0 else None)
ax.set_yscale("log"); ax.set_xlabel("反復"); ax.set_ylabel("壁位置の誤差 rms (mm)"); ax.axhline(11, color="#777", ls=":", lw=0.8); ax.text(0, 12, "1 kHz の λ/30 ≈ 11 mm", fontsize=8.5, color="#555")
ax.axhline(4.3, color="#999", ls="-.", lw=0.8); ax.text(0, 4.6, "起伏 rms 4.3 mm", fontsize=8.5, color="#555"); ax.set_title("(g) 収束：壁 4 面の rms 誤差（seed 3 本）", loc="left", fontsize=10.5); ax.legend(fontsize=7, frameon=False, ncol=2, loc="center right")
ax = axs[2, 1]; x = np.arange(len(runs)); labs = []
for i, (tag, (lab, col, ls, rs)) in enumerate(runs.items()):
    we = [np.sqrt(np.mean(np.array(r["wall_err_mm"])**2)) for r in rs]; be = [np.sqrt(np.mean(np.array(r["beta_err"])**2)) for r in rs]
    ax.bar(i - 0.2, np.median(we), 0.38, color=col, alpha=0.9 if ls == "-" else 0.45, hatch="" if ls == "-" else "//"); ax.plot([i - 0.2]*len(we), we, "kx", ms=6)
    ax.text(i - 0.2, np.median(we)*1.15, f"{np.median(we):.1f} mm", ha="center", fontsize=8.5)
    ax2 = ax.twinx() if i == 0 else ax2; ax2.bar(i + 0.2, np.median(be), 0.38, color="#1baf7a", alpha=0.9 if ls == "-" else 0.45, hatch="" if ls == "-" else "//"); ax2.plot([i + 0.2]*len(be), be, "kx", ms=6)
    ax2.text(i + 0.2, np.median(be)*1.15, f"{np.median(be):.3f}", ha="center", fontsize=8.5, color="#1baf7a"); labs.append(lab.replace("，", "\n"))
ax.set_yscale("log"); ax2.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([l.replace("，開始 ", "\n").replace("（5-1）", "").replace("\n開始", "\n") for l in labs], fontsize=8); ax.set_ylabel("壁位置の最終誤差 rms (mm)，青"); ax2.set_ylabel("|β 誤差| rms（4 壁），緑", color="#1baf7a"); ax2.spines["top"].set_visible(False)
ax.axhline(11, color="#777", ls=":", lw=0.8); ax.set_title("(h) 最終誤差（棒 = 中央値，× = 各 seed）", loc="left", fontsize=10.5)
ax = axs[2, 2]
for tag, (lab, col, ls, rs) in runs.items():
    fr = [200, 300, 500, 700, 1000]; est = np.median([r["recon_dB"]["est"] for r in rs], 0); ax.plot(fr, est, ls, color=col, marker="o", ms=4, lw=1.5, label=lab)
if runs:
    rs = list(runs.values())[0][3]; fr = [200, 300, 500, 700, 1000]
    ax.plot(fr, np.median([r["recon_dB"]["true"] for r in rs], 0), "-", color="k", lw=1.2, label="真の部屋"); ax.plot(fr, np.median([r["recon_dB"]["tape"] for r in rs], 0), ":", color="#777", lw=1.5, label="巻尺（平ら・剛・無物体）")
ax.set_xscale("log"); ax.set_xticks(fr); ax.set_xticklabels([str(f) for f in fr]); ax.minorticks_off(); ax.set_xlabel("周波数 (Hz)"); ax.set_ylabel("閉ループ再構成 NMSE (dB)")
ax.set_title("(i) 推定した部屋で再構成（複素データ，leave-one-out）", loc="left", fontsize=10.5); ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower left")
fig.suptitle("5-3 脱位相の同定：|p| だけの損失は残差地形を滑らかにするか，遠い開始値から壁と β に収束するか（現実的な矩形・物体なし・M = 10 / 40・SNR 30 dB）", x=0.05, ha="left", fontsize=12.5)
fig.savefig(HERE/"fig_ident_mag.png", dpi=150, facecolor=BG); print("saved", list(runs))

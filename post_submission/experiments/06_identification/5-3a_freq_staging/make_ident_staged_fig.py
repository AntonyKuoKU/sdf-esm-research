# Figure for 5-3 (a): coarse-to-fine frequency staging from a +-10 cm start (M = 10, complex loss).
# (a) wall rms error vs iteration: staged vs one-shot all-band vs 5-1 references; (b) error after each stage vs lambda/30 of the band top
# and the CRB of the low band; (c) closed-loop reconstruction.  Reads ident_staged_st3.json, ident_staged_flat6.json,
# ident_rect_obj0{,_cpx10}.json, crb.json -> fig_ident_staged.png
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
C = 343.0
S = json.loads((HERE/"ident_staged_st3.json").read_text()); F6 = json.loads((HERE/"ident_staged_flat6.json").read_text())
R3 = json.loads((EXP/"06_identification"/"5-1_rect_walls"/"ident_rect_obj0.json").read_text())["runs"]; R10 = json.loads((EXP/"06_identification"/"5-3_magnitude_loss"/"ident_rect_obj0_cpx10.json").read_text())["runs"]
crb = json.loads((EXP/"06_identification"/"5-5_crb"/"crb.json").read_text())["per_f"]
rms = lambda h: np.sqrt(np.mean(np.array([x["wall_err_mm"] for x in h])**2, 1))
fig, axs = plt.subplots(1, 3, figsize=(18, 5.6), facecolor=BG); plt.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.14, wspace=0.3)
for ax in axs: ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
# ---- (a)
ax = axs[0]; n_per = S["args"]["iters_per"]; bands = S["stages"]
for s in range(1, len(bands)): ax.axvline(s*n_per, color="#999", ls=":", lw=0.9)
for s, bnd in enumerate(bands):
    lab = ("" if s == 0 else "+") + f"{int(min(bnd))}〜{int(max(bnd))} Hz"; ax.text((s + 0.5)*n_per, 1.6e3, lab, ha="center", fontsize=9.5, color="#2a78d6")
for r in S["runs"]: ax.plot(rms(r["hist"]), "-", color="#2a78d6", lw=1.6, alpha=0.85, label="段階化（低域から順に追加）" if r["seed"] == 0 else None)
for r in F6["runs"]: ax.plot(rms(r["hist"]), "--", color="#e34948", lw=1.4, alpha=0.85, label="同じ 6 周波数を一度に" if r["seed"] == 0 else None)
for r in R10: ax.plot(rms(r["hist"]), "--", color="#999", lw=1.1, alpha=0.9, label="200〜1000 Hz を一度に（5-1，開始 ±10 cm）" if r["seed"] == 0 else None)
for r in R3: ax.plot(rms(r["hist"]), "-", color="#bbb", lw=1.1, alpha=0.9, label="200〜1000 Hz を一度に（5-1，開始 ±3 cm）" if r["seed"] == 0 else None)
ax.axhline(C/1000/30*1e3, color="#555", ls=":", lw=0.9); ax.text(len(bands)*n_per, C/1000/30*1e3*1.12, "1 kHz の λ/30", fontsize=8.5, color="#555", ha="right")
ax.set_yscale("log"); ax.set_ylim(0.8, 2.5e3); ax.set_xlabel("反復（段階ごとに Adam を再開）"); ax.set_ylabel("壁位置の誤差 rms (mm)")
ax.set_title("(a) 開始 ±10 cm（M = 10）からの収束：段階化 vs 一度に", loc="left", fontsize=11); ax.legend(fontsize=8.5, frameon=False, loc="upper right", bbox_to_anchor=(0.995, 0.74))
# ---- (b)
ax = axs[1]; xs = np.arange(len(bands)); labs = []
for s, bnd in enumerate(bands):
    fmax = max(bnd); labs.append(("" if s == 0 else "+") + f"{int(min(bnd))}〜{int(fmax)} Hz")
    ax.hlines(C/fmax/30*1e3, s - 0.3, s + 0.3, color="#555", ls=":", lw=1.2)
    vals = [r["stages"][s]["wall_rms_mm"] for r in S["runs"] if len(r["stages"]) > s]
    ax.plot(np.full(len(vals), s) + np.linspace(-0.08, 0.08, len(vals)), vals, "o", color="#2a78d6", ms=7, alpha=0.8)
    ax.plot([s - 0.2, s + 0.2], [np.median(vals)]*2, "-", color="#2a78d6", lw=2)
ax.text(len(bands) - 0.7, C/max(bands[-1])/30*1e3*0.72, "帯域上端の λ/30", fontsize=8.5, color="#555")
# CRB of the low band (M = 10, complex), rms over walls and seeds, per frequency and 1/sigma^2-additive combination
b_lo = []
for f in bands[0]:
    v = np.array([crb[str(int(f))][f"10_{sd}"]["complex"][:4] for sd in range(3)]); b_lo.append(1e3*np.sqrt(np.mean(v**2)))
comb = 1/np.sqrt(np.sum(1/np.array(b_lo)**2)); ax.axhspan(comb, max(b_lo), xmin=0.02, xmax=0.32, color="#2a78d6", alpha=0.12, lw=0)
ax.text(0.5, 36, f"CRB（M 10，複素）\n{int(min(bands[0]))} Hz 単独 {max(b_lo):.0f} mm\n{int(min(bands[0]))}+{int(max(bands[0]))} Hz ≈ {comb:.0f} mm", fontsize=8.5, color="#2a78d6", va="top")
ax.set_xticks(xs); ax.set_xticklabels(labs); ax.set_yscale("log"); ax.set_ylabel("段階終了時の壁位置の誤差 rms (mm)"); ax.set_xlim(-0.5, len(bands) - 0.5)
ax.set_title("(b) 各段階の終わりの誤差（点 = seed，横線 = 中央値）", loc="left", fontsize=11)
# ---- (c)
ax = axs[2]; F = S["freqs"]
for key, lab, col, ls, mk in (("true", "真の部屋", "#333", "-", "o"), ("est", "推定した部屋（段階化）", "#2a78d6", "-", "s"), ("tape", "巻尺モデル（真の寸法，剛壁）", "#888", "--", "^"), ("start", "開始値の部屋（±10 cm）", "#e34948", ":", "x")):
    v = np.median([r["recon_dB"][key] for r in S["runs"]], 0); ax.plot(F, v, ls, color=col, marker=mk, lw=1.6, ms=6, label=lab)
v = np.nanmedian(np.array([r["recon_dB"]["est"] for r in F6["runs"]], float), 0); ax.plot(F, v, "--", color="#e34948", marker="s", lw=1.2, ms=5, alpha=0.8, label="推定した部屋（一度に，発散）")
ax.set_xscale("log"); ax.set_xticks(F); ax.set_xticklabels([str(int(f)) for f in F]); ax.set_xlabel("周波数 (Hz)"); ax.set_ylabel("再構成 NMSE (dB)，中央値")
ax.set_ylim(-45, 18); ax.set_title("(c) 閉ループ再構成（leave-one-out，M = 10）", loc="left", fontsize=11); ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2, columnspacing=0.8)
fig.suptitle("5-3 (a)：周波数の粗→細の段階化による同定（現実的な矩形，物体なし，SNR 30 dB，複素残差，seed 3）", fontsize=12.5, y=0.97)
fig.savefig(HERE/"fig_ident_staged.png", dpi=150); print("saved", HERE/"fig_ident_staged.png")

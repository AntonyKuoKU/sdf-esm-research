# Figures for 5-4 (a): wall bump identified with the gated residual SDF.
#   fig_ident_bump_profiles{SUF}.png : bottom-wall profile, truth vs estimate after each frequency stage (one panel per bump height)
#   fig_ident_bump_summary{SUF}.png  : (a) estimated vs true height per stage, (b) profile RMS in the bump region vs height,
#                                 (c) closed-loop reconstruction NMSE vs f: residual model / rect model / bump ignored (true walls) / true geometry
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS", "sans-serif"]; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
HEIGHTS = [5, 10, 20, 30]; RT = sys.argv[1] if len(sys.argv) > 1 else "res"; SUF = "" if RT == "res" else "_" + RT
res = {a: json.loads((HERE/f"ident_bump_{RT}_a{a}.json").read_text()) for a in HEIGHTS if (HERE/f"ident_bump_{RT}_a{a}.json").exists()}
rect = {a: json.loads((HERE/f"ident_bump_rect_a{a}.json").read_text()) for a in HEIGHTS if (HERE/f"ident_bump_rect_a{a}.json").exists()}
RT2 = sys.argv[2] if len(sys.argv) > 2 else None; LAB2 = sys.argv[3] if len(sys.argv) > 3 else "細かい基底"
res2 = {a: json.loads((HERE/f"ident_bump_{RT2}_a{a}.json").read_text()) for a in HEIGHTS if RT2 and (HERE/f"ident_bump_{RT2}_a{a}.json").exists()}
COL = ["#2a6f8f", "#4f9a94", "#d08a2e", "#a1352d", "#5b2d8a"]; SLAB = lambda st: f"〜{int(max(st['freqs']))} Hz"

fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharex=True)
for ax, a in zip(axes.ravel(), HEIGHTS):
    if a not in res: ax.set_visible(False); continue
    r = res[a]; xs = np.array(r["xs"]); ax.plot(xs, 100*np.array(r["y_true"]), "k", lw=2.0, label="真値（凸部 ＋ 起伏 ±1 cm）")
    for st, c in zip(r["stages"], COL[-len(r["stages"]):]):
        ax.plot(xs, 100*np.array(st["y_est"]), color=c, lw=1.3, label=f"推定 {SLAB(st)}" + ("（残差なし）" if not st["residual_on"] else ""))
    if a in rect: ax.plot(xs, 100*np.array(rect[a]["stages"][-1]["y_est"]), "--", color="0.5", lw=1.2, label="矩形モデル（凸部を無視）〜1000 Hz")
    if a in res2: ax.plot(xs, 100*np.array(res2[a]["stages"][-1]["y_est"]), "-.", color="#5b2d8a", lw=1.4, label=f"推定 〜1000 Hz，{LAB2}")
    ax.axhline(0, color="0.8", lw=0.6); ax.grid(alpha=0.25); ax.set_title(f"凸部の高さ {a} cm（半幅 50 cm）"); ax.set_ylabel("下壁の室内側変位 [cm]")
    ax.set_xlim(1.2, 4.0)
    if a in (HEIGHTS[0], HEIGHTS[-1]): ax.legend(fontsize=8, loc="upper left")
for ax in axes[1]: ax.set_xlabel("x [m]")
fig.suptitle("5-4 (a)：壁の凸部の同定（φ = φ_矩形(θ) ＋ g·ψ，ガウス基底 108 個，M = 10，SNR 30 dB，周波数段階化）", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(HERE/f"fig_ident_bump_profiles{SUF}.png", dpi=130); print(f"saved fig_ident_bump_profiles{SUF}.png")

fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
ax = axes[0]; A = np.array([a for a in HEIGHTS if a in res])
NS = max(len(r["stages"]) for r in res.values())
for si, c in enumerate(COL[-NS:]):
    if not res[A[0]]["stages"][si]["residual_on"]: continue
    h = [res[a]["stages"][si]["height_est_cm"] for a in A if si < len(res[a]["stages"])]
    ax.plot(A[:len(h)], h, "o-", color=c, label=f"推定 {SLAB(res[A[0]]['stages'][si])}")
if res2: ax.plot([a for a in HEIGHTS if a in res2], [res2[a]["stages"][-1]["height_est_cm"] for a in HEIGHTS if a in res2], "D", color="#5b2d8a", ms=7, label=f"〜1000 Hz，{LAB2}")
ax.plot([0, 32], [0, 32], "k:", lw=1); ax.set_xlabel("真の高さ [cm]"); ax.set_ylabel("推定した高さ [cm]"); ax.set_title("(a) 凸部の高さ"); ax.grid(alpha=0.25); ax.legend(fontsize=8.5)
ax = axes[1]
for si, c in enumerate(COL[-NS:]):
    if not res[A[0]]["stages"][si]["residual_on"]: continue
    v = [res[a]["stages"][si]["bump_rms_mm"] for a in A if si < len(res[a]["stages"])]
    ax.plot(A[:len(v)], v, "o-", color=c, label=f"残差モデル {SLAB(res[A[0]]['stages'][si])}")
if rect: ax.plot([a for a in A if a in rect], [rect[a]["stages"][-1]["bump_rms_mm"] for a in A if a in rect], "s--", color="0.5", label="矩形モデル 〜1000 Hz")
if res2: ax.plot([a for a in HEIGHTS if a in res2], [res2[a]["stages"][-1]["bump_rms_mm"] for a in HEIGHTS if a in res2], "D", color="#5b2d8a", ms=7, label=f"〜1000 Hz，{LAB2}")
ax.set_yscale("log"); ax.set_xlabel("真の高さ [cm]"); ax.set_ylabel("凸部領域の輪郭 RMS 誤差 [mm]"); ax.set_title("(b) 輪郭誤差"); ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=8.5)
ax = axes[2]
for a, ls in ((10, "-"), (30, "--")):
    if a not in res: continue
    r = res[a]; f = r["eval_freqs"]
    ax.plot(f, r["recon_dB"]["est"], ls, color=COL[0], marker="o", label=f"残差モデル推定（{a} cm）")
    ax.plot(f, r["recon_dB"]["nobump"], ls, color=COL[1], marker="s", label=f"真の壁・β，凸部を無視（{a} cm）")
    if a in rect: ax.plot(f, rect[a]["recon_dB"]["est"], ls, color="0.5", marker="^", label=f"矩形モデル推定（{a} cm）")
    ax.plot(f, r["recon_dB"]["true"], ls, color="k", lw=1, label=f"真の幾何（{a} cm）")
ax.set_xscale("log"); ax.set_xticks([100, 200, 300, 500, 700, 1000]); ax.set_xticklabels(["100", "200", "300", "500", "700", "1000"])
ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("再構成 NMSE [dB]"); ax.set_title("(c) 閉ループ：未観測点の再構成"); ax.grid(alpha=0.25); ax.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout(); fig.savefig(HERE/f"fig_ident_bump_summary{SUF}.png", dpi=130); print(f"saved fig_ident_bump_summary{SUF}.png")

print("\na cm | model | f_max | walls rms mm | height est cm | bump rms mm | flat rms mm | recon est dB @100..1000 | nobump | true")
for a in HEIGHTS:
    for name, d in (("res", res), ("rect", rect)):
        if a not in d: continue
        r = d[a]
        for st in r["stages"]:
            print(f"{a:3d} | {name:4s} | {int(max(st['freqs'])):5d} | {st['wall_rms_mm']:6.1f} | {st['height_est_cm']:6.1f} | {st['bump_rms_mm']:6.1f} | {st['flat_rms_mm']:6.1f} |", end="")
            if st is r["stages"][-1]: print(" " + " ".join(f"{v:6.1f}" for v in r["recon_dB"]["est"]) + " | " + " ".join(f"{v:6.1f}" for v in r["recon_dB"]["nobump"]) + " | " + " ".join(f"{v:6.1f}" for v in r["recon_dB"]["true"]))
            else: print()

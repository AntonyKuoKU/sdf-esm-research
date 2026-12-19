# figure for 5-3 (d): likelihood landscapes (landscape_lik.json) + likelihood staging (ident_lik_low.json vs ident_staged_st3.json)
# -> fig_landscape_lik.png
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ("Hiragino Sans", "Hiragino Maru Gothic Pro", "Noto Sans CJK JP", "IPAexGothic"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; R = json.loads((HERE/"landscape_lik.json").read_text())
dx = np.array(R["dx_cm"]); rb = np.array(R["rb"])
BL = {"100_300": "100〜300 Hz", "300_500": "300〜500 Hz", "500_700": "500〜700 Hz", "1k_400": "800〜1200 Hz"}
COL = {"100_300": "tab:blue", "300_500": "tab:green", "500_700": "tab:orange", "1k_400": "tab:red"}
def ser(part, M, key, xs, fmt, db=False):
    v = np.array([R[part][fmt(x)][f"M{M}"][key] for x in xs], float)
    if db: v = 10*np.log10(v)
    return v - v.min()
fx = lambda x: f"{x:.0f}"; fb = lambda x: f"{x:.2f}"
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
# (a) coherent marginal likelihood, wall axis, M 10
a = ax[0, 0]
for bk, lab in BL.items(): a.plot(dx, ser("wall", 10, f"low_{bk}", dx, fx), color=COL[bk], lw=2 if bk == "100_300" else 1.2, label=lab)
a.plot(dx, ser("wall", 10, "ls_100_300", dx, fx, db=True), "k:", label="従来：当てはめ型の残差（100〜300 Hz）[dB]")
a.set_xlabel("右壁 x₁ のずれ [cm]"); a.set_ylabel("最小値からの差 [nat]（点線は dB）"); a.set_title("(a) 低周波モデル：周辺化した複素尤度，M = 10"); a.grid(alpha=.3); a.legend(fontsize=8); a.set_ylim(-5, 320)
# (b) dephased band-energy likelihood, wall axis, M 10 and 40
a = ax[0, 1]
for bk, lab in BL.items():
    a.plot(dx, ser("wall", 10, f"highk_band_{bk}", dx, fx), color=COL[bk], lw=2 if bk == "100_300" else 1.2, label=f"{lab}，M = 10")
    a.plot(dx, ser("wall", 40, f"highk_band_{bk}", dx, fx), color=COL[bk], lw=1, ls="--", label=f"{lab}，M = 40")
a.set_xlabel("右壁 x₁ のずれ [cm]"); a.set_ylabel("最小値からの差 [nat]"); a.set_title("(b) 高周波モデル：脱位相の帯域エネルギー尤度（音源既知）"); a.grid(alpha=.3); a.legend(fontsize=7, ncol=2); a.set_ylim(-2, 60)
# (c) per-frequency variance (|p| likelihood) at 1 kHz band vs band variance, M 10 (zoom)
a = ax[0, 2]
a.plot(dx, ser("wall", 10, "highk_perfreq_1k_400", dx, fx), color="tab:red", lw=1, label="周波数ごとの分散（|p| の尤度），800〜1200 Hz")
a.plot(dx, ser("wall", 10, "highk_band_1k_400", dx, fx), color="tab:red", lw=2, ls="--", label="帯域平均の分散（脱位相），800〜1200 Hz")
a.plot(dx, ser("wall", 10, "low_1k_400", dx, fx), color="k", lw=1, label="周辺化した複素尤度，800〜1200 Hz")
a.set_xlabel("右壁 x₁ のずれ [cm]"); a.set_ylabel("最小値からの差 [nat]"); a.set_title("(c) 1 kHz 帯域での 3 つの尤度，M = 10"); a.grid(alpha=.3); a.legend(fontsize=8); a.set_ylim(-5, 320)
# (d) beta axis
a = ax[1, 0]
for bk in ("100_300", "1k_400"):
    a.plot(rb, ser("beta", 10, f"low_{bk}", rb, fb), color=COL[bk], lw=2, label=f"周辺化した複素尤度，{BL[bk]}")
    a.plot(rb, ser("beta", 10, f"highk_band_{bk}", rb, fb), color=COL[bk], lw=1.2, ls="--", label=f"脱位相の帯域エネルギー尤度（音源既知），{BL[bk]}")
a.plot(rb, ser("beta", 10, "ls_100_300", rb, fb, db=True), "k:", label="従来：当てはめ型の残差（100〜300 Hz）[dB]")
a.axvline(0.10, color="gray", lw=.8); a.set_xlabel("壁 2 の Re β（真値 0.10）"); a.set_ylabel("最小値からの差 [nat]（点線は dB）"); a.set_title("(d) β の地形，M = 10"); a.grid(alpha=.3); a.legend(fontsize=7); a.set_ylim(-2, 60)
# (e) staging with the likelihood vs least squares: wall rms vs iteration
a = ax[1, 1]
L = json.loads((HERE/"ident_lik_low.json").read_text()); S = json.loads((EXP/"06_identification"/"5-3a_freq_staging"/"ident_staged_st3.json").read_text())
for r in S["runs"]:
    h = r["hist"]; a.plot(range(len(h)), [np.sqrt(np.mean(np.square(x["wall_err_mm"]))) for x in h], color="gray", lw=1, label="従来：当てはめ型の残差で段階化（5-3 (a)）" if r["seed"] == 0 else None)
for r in L["runs"]:
    h = r["hist"]; a.plot(range(len(h)), [np.sqrt(np.mean(np.square(x["wall_err_mm"]))) for x in h], color="tab:blue", lw=1.5, label="周辺化した尤度で段階化" if r["seed"] == 0 else None)
for b_ in (100, 200): a.axvline(b_, color="k", lw=.5, ls=":")
a.set_yscale("log"); a.set_ylim(1, 150); a.set_xlabel("反復（段階 0: 100,200 Hz → 1: +300,500 → 2: +700,1000）"); a.set_ylabel("壁の rms 誤差 [mm]"); a.set_title("(e) 壁 ±10 cm からの段階化：尤度 vs 従来，seed 3"); a.grid(alpha=.3, which="both"); a.legend(fontsize=8)
# (f) per-stage wall rms bars
a = ax[1, 2]; w = 0.35
ls_ = np.array([[s["wall_rms_mm"] for s in r["stages"]] for r in S["runs"]]); lk = np.array([[s["wall_rms_mm"] for s in r["stages"]] for r in L["runs"]])
x = np.arange(3)
a.bar(x - w/2, ls_.mean(0), w, yerr=[ls_.mean(0) - ls_.min(0), ls_.max(0) - ls_.mean(0)], color="gray", capsize=3, label="従来（当てはめ型の残差）")
a.bar(x + w/2, lk.mean(0), w, yerr=[lk.mean(0) - lk.min(0), lk.max(0) - lk.mean(0)], color="tab:blue", capsize=3, label="周辺化した尤度")
a.set_xticks(x); a.set_xticklabels(["段階 0\n100,200 Hz", "段階 1\n+300,500 Hz", "段階 2\n+700,1000 Hz"]); a.set_ylabel("段階終了時の壁 rms 誤差 [mm]（平均と範囲）"); a.set_title("(f) 段階ごとの壁誤差"); a.grid(alpha=.3, axis="y"); a.legend(fontsize=8)
fig.suptitle("5-3 (d) 尤度による同定：地形（真の矩形・物体なし，seed 0，SNR 30 dB）と段階化の結果", fontsize=12)
fig.tight_layout(); fig.savefig(HERE/"fig_landscape_lik.png", dpi=150); print("saved")

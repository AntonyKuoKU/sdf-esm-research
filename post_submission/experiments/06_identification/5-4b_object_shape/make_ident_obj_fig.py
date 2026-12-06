# Figures for 5-4 (b): object of unknown shape identified with the disc skeleton + Fourier radial residual.
#   fig_ident_obj_shapes{SUF}.png  : object outline, truth vs estimate after each frequency stage, one panel per model (disc / K=2 / K=4 / K=8 / parametric box)
#   fig_ident_obj_summary{SUF}.png : (a) radial RMS of the boundary vs f_max of the stage, per model; (b) closed-loop reconstruction NMSE vs f
# argv[1] = tag suffix of the run set (e.g. "" for M=10, "_M40"); argv[2] = optional second set suffix overlaid in (a) (label argv[3]).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS", "sans-serif"]; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
SUF = sys.argv[1] if len(sys.argv) > 1 else ""; SUF2 = sys.argv[2] if len(sys.argv) > 2 else None; LAB2 = sys.argv[3] if len(sys.argv) > 3 else "M = 40"
MODELS = [("disc", "円（残差なし，K = 0）"), ("K2", "K = 2"), ("K4", "K = 4"), ("K8", "K = 8"), ("K8k2p", "K = 8，k ≥ 2・事前 1/k（推奨）"), ("rbox", "角丸箱（形を教えた参照）")]
load = lambda tag, suf: json.loads((HERE/f"ident_obj_{tag}{suf}.json").read_text()) if (HERE/f"ident_obj_{tag}{suf}.json").exists() else None
res = {t: load(t, SUF) for t, _ in MODELS}; res2 = {t: load(t, SUF2) for t, _ in MODELS} if SUF2 else {}
COL = ["#2a6f8f", "#4f9a94", "#d08a2e", "#a1352d", "#5b2d8a"]; SLAB = lambda st: f"〜{int(max(st['freqs']))} Hz"
def closed(L): L = np.asarray(L); return np.vstack([L, L[:1]])

avail = [(t, l) for t, l in MODELS if res[t] is not None]
fig, axes = plt.subplots(1, len(avail), figsize=(3.6*len(avail), 4.2), squeeze=False); axes = axes[0]
for ax, (t, lab) in zip(axes, avail):
    r = res[t]; al = np.array(r["alpha"]); c = np.array(r["obj_true"][:2]); rt = np.array(r["rho_true"])
    ax.plot(c[0] + rt*np.cos(al), c[1] + rt*np.sin(al), "k", lw=2.2, label="真値（角丸箱 0.70×0.50 m）")
    o0 = r["obj0"]; th = np.linspace(0, 2*np.pi, 200); ax.plot(o0[0] + o0[2]*np.cos(th), o0[1] + o0[2]*np.sin(th), ":", color="0.45", lw=1.2, label="開始（円 r 0.30，中心 20 cm ずれ）")
    for st, col in zip(r["stages"], COL[-len(r["stages"]):]):
        if t not in ("disc", "rbox") and not st["residual_on"]: continue
        for L in st["loops"]: ax.plot(*closed(L).T, color=col, lw=1.3, label=f"推定 {SLAB(st)}")
    ax.plot(*np.array(r["mics"]).T, "x", color="0.6", ms=4, mew=0.8); ax.set_aspect("equal"); ax.set_xlim(c[0] - 0.75, c[0] + 0.75); ax.set_ylim(c[1] - 0.7, c[1] + 0.7)
    ax.grid(alpha=0.25); ax.set_title(f"{lab}\n境界 RMS {r['radial_rms_mm']:.0f} mm，壁 {r['wall_rms_mm']:.0f} mm", fontsize=10); ax.set_xlabel("x [m]")
axes[0].set_ylabel("y [m]"); h, l = axes[-1].get_legend_handles_labels()
seen = {}; [seen.setdefault(ll, hh) for hh, ll in zip(h, l)]
fig.legend(seen.values(), seen.keys(), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=min(7, len(seen)), fontsize=9, frameon=False)
fig.suptitle("形を教えない物体の同定（M = %d，SNR 30 dB，壁 ±10 cm ・ 中心 20 cm ずれから）" % res[avail[0][0]]["args"]["M"], fontsize=12)
fig.tight_layout(rect=(0, 0.13, 1, 0.95)); fig.savefig(HERE/f"fig_ident_obj_shapes{SUF}.png", dpi=160); print("saved shapes")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.2))
MC = {"disc": "0.45", "K2": "#4f9a94", "K4": "#2a6f8f", "K8": "#5b2d8a", "K8k2p": "#d08a2e", "rbox": "#a1352d"}
for t, lab in avail:
    r = res[t]; sts = [st for st in r["stages"] if t in ("disc", "rbox") or st["residual_on"]]
    a1.plot([max(st["freqs"]) for st in sts], [st["radial_rms_mm"] for st in sts], "o-", color=MC[t], label=lab)
    if res2.get(t): sts2 = [st for st in res2[t]["stages"] if t in ("disc", "rbox") or st["residual_on"]]; a1.plot([max(st["freqs"]) for st in sts2], [st["radial_rms_mm"] for st in sts2], "s--", color=MC[t], alpha=0.8, label=f"{lab}，{LAB2}")
a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xticks([200, 300, 500, 1000]); a1.set_xticklabels(["200", "300", "500", "1000"]); a1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a1.set_xlabel("使った最高周波数 f_max [Hz]"); a1.set_ylabel("物体境界の径方向 RMS 誤差 [mm]")
a1.grid(alpha=0.3, which="both"); a1.set_title("(a) 形の誤差 vs 使った帯域"); a1.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
r0 = res[avail[0][0]]; f = r0["eval_freqs"]
for t, lab in avail: a2.plot(f, res[t]["recon_dB"]["est"], "o-", color=MC[t], label=f"推定：{lab}")
a2.plot(f, r0["recon_dB"]["noobj"], "s--", color="0.3", label="物体を無視（壁・β は真値）"); a2.plot(f, r0["recon_dB"]["start"], "^:", color="0.6", label="開始値のまま")
a2.plot(f, r0["recon_dB"]["true"], "k-", lw=2, label="真の幾何")
a2.set_xscale("log"); a2.set_xticks(f); a2.set_xticklabels([str(int(x)) for x in f]); a2.set_xlabel("周波数 [Hz]"); a2.set_ylabel("未観測点の再構成 NMSE [dB]"); a2.grid(alpha=0.3, which="both")
a2.set_title("(b) 閉ループ：同定した幾何で音場を推定"); a2.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(HERE/f"fig_ident_obj_summary{SUF}.png", dpi=160); print("saved summary")
for t, lab in avail:
    r = res[t]; print(f"{t:5s} walls {r['wall_rms_mm']:5.1f} mm | centre {r['centre_err_mm']:4.0f} mm | radial rms {r['radial_rms_mm']:5.1f} max {r['radial_max_mm']:5.1f} mm | area {r['area_err_pct']:+5.1f} % | beta {np.round(r['beta_err'],3)} | recon est {np.round(r['recon_dB']['est'],1)} | noobj {np.round(r['recon_dB']['noobj'],1)} | true {np.round(r['recon_dB']['true'],1)} | {r['t_s']/60:.0f} min")

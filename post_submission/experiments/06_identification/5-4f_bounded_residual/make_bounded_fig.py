# Figure and table for 5-4 (f): bounded residual output (a_max tanh / a_max sigmoid) vs the unbounded output, with / without the 5 mm step cap.
# ident_feat_<run>.json -> fig_bounded.png.  Four profile panels (bottom wall, true vs identified, one line per setting) and one summary
# panel (RMS error of the identified feature for every run).  A run without a JSON file (diverged / killed) is marked as such.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
COL = {"lin": "#2b6cb0", "tanh": "#c0392b", "sig": "#2e8b57"}
ONAME = {"lin": "上限なし（線形）", "tanh": "上限 × tanh", "sig": "上限 × sigmoid"}
def load(run):
    for f in (HERE/f"ident_feat_{run}.json", HERE.parent/"5-4e_dent_multiwall"/f"ident_feat_{run}.json"):
        if f.exists(): return json.loads(f.read_text())
    return None
# (case title, [(run file tag, output, cap on?)])
CASES = [
 ("凸部 20 cm，M = 10", "a20", [("lin_cap_a20", "lin", 1), ("lin_nocap_a20", "lin", 0), ("tanh_nocap_a20", "tanh", 0), ("sig_nocap_a20", "sig", 0)]),
 ("凸部 30 cm，M = 10", "a30", [("lin_cap_a30", "lin", 1), ("lin_nocap_a30", "lin", 0), ("tanh_cap_a30", "tanh", 1), ("tanh_nocap_a30", "tanh", 0), ("sig_cap_a30", "sig", 1), ("sig_nocap_a30", "sig", 0)]),
 ("凸部 30 cm，M = 40", "a30M40", [("lin_cap_a30_M40", "lin", 1), ("lin_nocap_a30_M40", "lin", 0), ("tanh_cap_a30_M40", "tanh", 1), ("tanh_nocap_a30_M40", "tanh", 0), ("sig_cap_a30_M40", "sig", 1)]),
 ("凹み 10 cm，M = 10", "dent10", [("dent10", "lin", 1), ("tanh_nocap_dent10", "tanh", 0), ("sig_nocap_dent10", "sig", 0)]),
]
fig = plt.figure(figsize=(19, 9.6)); gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.95])
fig.suptitle("残差の出力に上限を付けた場合の同定（下の壁の凹凸，位置も形状も与えない）：実線 = 1 反復あたりの変位制限（5 mm）あり，破線 = なし", fontsize=13)
axs = [fig.add_subplot(gs[i//2, i % 2]) for i in range(4)]; axS = fig.add_subplot(gs[:, 2])
rows = []; xt = []; xl = []; x = 0
for ax, (title, key, runs) in zip(axs, CASES):
    first = True; x0 = x
    for run, out, cap in runs:
        r = load(run); lab = f"{ONAME[out]}，制限{'あり' if cap else 'なし'}"
        if r is None:
            rows.append((title, lab, None)); axS.plot(x, 400, "x", color=COL[out], ms=11, mew=2.5); axS.text(x, 300, "発散", ha="center", va="top", fontsize=8.5, color=COL[out]); x += 1
            ax.plot([], [], "--" if not cap else "-", color=COL[out], label=lab + "：発散"); continue
        P = r["final"]["profiles"]; s = np.asarray(P["s"][0]); f = r["final"]["feats"][0]
        if first: ax.plot(s, 100*np.asarray(P["d_true"][0]), "k-", lw=2.2, label="真値"); first = False
        ax.plot(s, 100*np.asarray(P["d_est"][0]), "-" if cap else "--", color=COL[out], lw=1.5, label=lab)
        axS.plot(x, f["rms_mm"], "o", color=COL[out], ms=10, mfc=COL[out] if cap else "white", mew=2); x += 1
        F = r["eval_freqs"]; i1 = F.index(1000.0)
        rows.append((title, lab, dict(peak=f["peak_est_cm"], rms=f["rms_mm"], outline=r["final"]["outline_rms_mm"], flat=r["final"]["flat_rms_mm"], est=r["recon_dB"]["est"][i1], nob=r["recon_dB"]["nobump"][i1], tru=r["recon_dB"]["true"][i1],
                                      st=[q["feats"][0]["peak_est_cm"] for q in r["stages"]], psi=r["stages"][-1].get("psi_absmax_cm", np.nan), t=r["t_s"]/60)))
    ax.axhline(0, color="0.6", lw=0.7); ax.set_title(f"真値：{title}", fontsize=11); ax.set_xlabel("下の壁に沿った位置 [m]"); ax.set_ylabel("室内側への変位 [cm]"); ax.grid(alpha=0.25)
    ax.legend(fontsize=8.6, loc="upper left" if key != "dent10" else "lower left")
    xt.append(0.5*(x0 + x - 1)); xl.append(title.replace("，", "\n")); axS.axvline(x - 0.5 + 0.5, color="0.85", lw=0.8); x += 1
axS.set_yscale("log"); axS.set_ylim(2, 500); axS.set_xticks(xt); axS.set_xticklabels(xl, fontsize=9.5); axS.set_ylabel("凹凸部分の輪郭の RMS 誤差 [mm]"); axS.grid(alpha=0.25, which="both", axis="y")
axS.set_yticks([2, 5, 10, 20, 50, 100, 200]); axS.set_yticklabels(["2", "5", "10", "20", "50", "100", "200"])
axS.set_title("各条件の同定誤差（下ほど良い）", fontsize=11)
h = [Line2D([], [], marker="o", ls="", color=COL[k], ms=9, label=ONAME[k]) for k in ("lin", "tanh", "sig")] + [Line2D([], [], marker="o", ls="", color="0.3", ms=9, label="変位制限あり"), Line2D([], [], marker="o", ls="", color="0.3", mfc="white", mew=2, ms=9, label="変位制限なし"), Line2D([], [], marker="x", ls="", color="0.3", mew=2.5, ms=10, label="発散")]
axS.legend(handles=h, fontsize=9, loc="upper left")
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(HERE/"fig_bounded.png", dpi=120); print("saved fig_bounded.png")
print("\ncase | setting | peak cm | feature rms mm | outline / flat rms mm | NMSE 1 kHz est (ignore feature / true geom) | max|psi| cm | stages peak cm | min")
for title, lab, d in rows:
    if d is None: print(f"{title} | {lab} | DIVERGED (no result file)"); continue
    print(f"{title} | {lab} | {d['peak']:+.1f} | {d['rms']:.1f} | {d['outline']:.1f} / {d['flat']:.1f} | {d['est']:.1f} ({d['nob']:.1f} / {d['tru']:.1f}) | {d['psi']:.1f} | " + " -> ".join(f"{v:+.1f}" for v in d["st"]) + f" | {d['t']:.0f}")

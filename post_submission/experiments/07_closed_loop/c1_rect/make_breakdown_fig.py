# Figure for chapter 6 C4: error breakdown of the C1 closed loop (breakdown_rect_M{5,10,20,40}.json -> fig_breakdown_rect.png)
# For each M: reconstruction NMSE with the identified geometry, with ONE component kept identified and the other two set to the truth
# (walls / beta / objects), and with everything true.  Right: the power sum of the single-component costs vs the measured total.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; MS = [5, 10, 20, 40]
R = {M: json.loads((HERE/f"breakdown_rect_M{M}.json").read_text()) for M in MS if (HERE/f"breakdown_rect_M{M}.json").exists()}
if not R: raise SystemExit("no results yet")
F = R[next(iter(R))]["eval_freqs"]; FL = [f"{f:.0f}" if f < 1000 else f"{f/1000:g}k" for f in F]
LINES = (("est", "同定した幾何（壁・β・物体すべて推定）", "o-", "#2b6cb0"), ("only_walls_est", "壁だけ推定（β・物体は真値）", "s--", "#2f8f6f"), ("only_objs_est", "物体だけ推定（壁・β は真値）", "^--", "#b23a3a"),
         ("only_beta_est", "β だけ推定（壁・物体は真値）", "d--", "#c78a1e"), ("true", "すべて真値", "k-", "k"))
fig, axes = plt.subplots(2, 3, figsize=(17, 9.5)); axes = axes.ravel()
fig.suptitle("第 6 章 C4：C1 閉ループの誤差の内訳——同定した壁・β・物体を 1 つだけ残し，他を真値に差し替えて再構成", fontsize=12)
lin = lambda d: 10**(np.asarray(d)/10)
for ax, M in zip(axes, sorted(R)):
    r = R[M]["recon_dB"]
    for key, lab, st, col in LINES: ax.plot(F, r[key], st, label=lab, ms=5, **({} if col == "k" else dict(color=col)))
    tot_pred = 10*np.log10(np.maximum(lin(r["only_walls_est"]) + lin(r["only_objs_est"]) + lin(r["only_beta_est"]) - 2*lin(r["true"]), 1e-12))
    ax.plot(F, tot_pred, ":", color="0.4", lw=1.5, label="単独の寄与の電力和（予測）")
    ax.set_xscale("log"); ax.set_xticks(F); ax.set_xticklabels(FL, fontsize=9); ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("再構成 NMSE [dB]"); ax.grid(alpha=0.25, which="both"); ax.set_ylim(-56, 2)
    o = R[M]["objects"]; ax.set_title(f"M = {M}（外周 rms {R[M]['outline_rms_mm']:.1f} mm，物体 {o[0]['radial_rms_mm']:.0f} / {o[1]['radial_rms_mm']:.0f} mm，max|Δβ| {max(R[M]['beta_err']):.3f}）", fontsize=10)
    if M == sorted(R)[0]: ax.legend(fontsize=7.5, loc="lower left")
# (e) NMSE at 1 kHz vs M, (f) mean over 300-1500 Hz vs M: every variant, absolute dB
for ax, (ttl, pick) in zip(axes[4:], (("(e) 1 kHz", lambda v: v[F.index(1000.0)]), ("(f) 300〜1500 Hz 平均", lambda v: float(np.mean([x for x, f in zip(v, F) if f >= 300]))))):
    Ms = sorted(R)
    for key, lab, st, col in LINES: ax.plot(Ms, [pick(R[M]["recon_dB"][key]) for M in Ms], st, label=lab.split("（")[0], ms=5, **({} if col == "k" else dict(color=col)))
    ax.set_xscale("log"); ax.set_xticks(Ms); ax.set_xticklabels([str(M) for M in Ms]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlabel("マイク数 M"); ax.set_ylabel("再構成 NMSE [dB]"); ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=8); ax.set_title(f"{ttl} の NMSE vs M：どの成分が効いているか", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(HERE/"fig_breakdown_rect.png", dpi=130); print("saved fig_breakdown_rect.png")
i1 = F.index(1000.0); sel = [i for i, f in enumerate(F) if f >= 300]; Ms = sorted(R)
print("\nM | loss vs true at 1 kHz [dB]: all est | walls only | objs only | beta only | power-sum pred || mean 300-1500: all | walls | objs | beta")
for M in Ms:
    r = R[M]["recon_dB"]; t = np.asarray(r["true"]); g = lambda k: np.asarray(r[k]) - t
    ps = 10*np.log10(np.maximum(lin(r["only_walls_est"]) + lin(r["only_objs_est"]) + lin(r["only_beta_est"]) - 2*lin(r["true"]), 1e-12)) - t
    print(f"{M:2d} | {g('est')[i1]:5.1f} | {g('only_walls_est')[i1]:5.1f} | {g('only_objs_est')[i1]:5.1f} | {g('only_beta_est')[i1]:5.1f} | {ps[i1]:5.1f} || {g('est')[sel].mean():5.1f} | {g('only_walls_est')[sel].mean():5.1f} | {g('only_objs_est')[sel].mean():5.1f} | {g('only_beta_est')[sel].mean():5.1f}")

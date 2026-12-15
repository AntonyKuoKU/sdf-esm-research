# Figure for chapter 6 C1: closed loop on the realistic rectangle (closed_loop_lroom_M{5,10,20,40}.json -> fig_closed_loop_lroom.png)
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in HERE.parents if (p / "lib").is_dir())
import sys; sys.path.insert(0, str(ROOT/"lib"))
from rooms_real import make_lroom
MS = [5, 10, 20, 40]; COL = {5: "#b23a3a", 10: "#2b6cb0", 20: "#2f8f6f", 40: "#7a4ea8"}
R = {M: json.loads((HERE/f"closed_loop_lroom_M{M}.json").read_text()) for M in MS if (HERE/f"closed_loop_lroom_M{M}.json").exists()}
if not R: raise SystemExit("no results yet")
F = R[next(iter(R))]["eval_freqs"]; C = 343.0
T = make_lroom(objs=True); outline_true = np.asarray(T["outline"])
from scene import obj_outline
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle("第 6 章 C2：閉ループ（L 形 4×6−2×3 m ＋ 物体 2，壁の起伏 ±1 cm）——L 骨格 ＋ 神経残差（凹角は楔基底）で同定した幾何での再構成", fontsize=12)
# (a) closed loop vs f for every M, with the chapter-4 prediction 13 + 17 log10(eps/lambda), eps = outline rms of the identified geometry
ax = axes[0, 0]; Fa = np.asarray(F, float)
tr = np.array([R[M]["recon_dB"]["true"] for M in R]); ax.fill_between(F, tr.min(0), tr.max(0), color="0.75", alpha=0.45, lw=0, label="真の幾何（M = 5〜40 の範囲，再構成の下限）")
PRED = {}
for M, r in R.items():
    eps = r["outline_rms_mm"]*1e-3; PRED[M] = 13 + 17*np.log10(eps*Fa/C)
    ax.plot(F, r["recon_dB"]["est"], "o-", color=COL[M], label=f"同定した幾何，M = {M}（外周 rms {r['outline_rms_mm']:.1f} mm）")
    ax.plot(F, PRED[M], "--", color=COL[M], lw=1.0, alpha=0.8, label=f"第 4 章の予測 13 + 17 log10(ε/λ)，ε = {r['outline_rms_mm']:.1f} mm")
ax.set_xscale("log"); ax.set_xticks(F); ax.set_xticklabels([f"{f:.0f}" for f in F]); ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("再構成 NMSE [dB]"); ax.grid(alpha=0.25, which="both")
ax.set_title("(a) 閉ループ：同定した幾何での再構成（実線）と第 4 章の法則からの予測（破線）"); ax.legend(fontsize=7, ncol=2, loc="upper left"); ax.set_ylim(-58, 12)
# (b) references for M = 10 (or the first available)
M0 = 10 if 10 in R else next(iter(R)); r = R[M0]; ax = axes[0, 1]
for key, lab, st in (("start", "開始の幾何（6 壁 ±10 cm，物体 20 cm ずれ）", "s--"), ("rect", "外形 4×6 の矩形と教えた（物体は開始位置）", "^--"), ("est", "同定した幾何", "o-"), ("true", "真の幾何", "k-")):
    ax.plot(F, r["recon_dB"][key], st, label=lab)
for s in r["stages"]:
    ax.plot(F, s["recon_dB"], "-", color="0.6", lw=0.8, alpha=0.7, label=("段階ごとの同定幾何" if s["stage"] == 0 else None))
ax.set_xscale("log"); ax.set_xticks(F); ax.set_xticklabels([f"{f:.0f}" for f in F]); ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("再構成 NMSE [dB]"); ax.grid(alpha=0.25, which="both")
ax.set_title(f"(b) 参照との比較（M = {M0}）"); ax.set_ylim(-60, 4); ax.legend(fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.36))
# (c) geometry: true vs identified outlines
ax = axes[1, 0]; ax.plot(*np.vstack([outline_true, outline_true[:1]]).T, "k-", lw=2, label="真値（L 形，壁の起伏 ±1 cm，円 r 0.30，角丸箱 0.35×0.25）")
for k, p in T["objs"]: o = obj_outline(k, p); ax.plot(*np.vstack([o, o[:1]]).T, "k-", lw=2)
for M, r in R.items():
    o = np.asarray(r["outline_est"]); ax.plot(*np.vstack([o, o[:1]]).T, "-", color=COL[M], lw=1.1, label=f"同定 M = {M}（壁 {r['outline_rms_mm']:.0f} mm，物体 {r['objects'][0]['radial_rms_mm']:.0f} / {r['objects'][1]['radial_rms_mm']:.0f} mm）")
    for L in r["obj_loops_est"]:
        for lp in L: lp = np.asarray(lp); ax.plot(*np.vstack([lp, lp[:1]]).T, "-", color=COL[M], lw=1.1)
    if M == M0:
        mics = np.asarray(r["mics"]); ax.plot(mics[:, 0], mics[:, 1], "x", color=COL[M], ms=6, label=f"マイク（M = {M}）")
th0 = R[M0]["theta0"]; V0 = np.array([[th0[0], th0[1]], [th0[2], th0[1]], [th0[2], th0[5]], [th0[4], th0[5]], [th0[4], th0[3]], [th0[0], th0[3]], [th0[0], th0[1]]]); ax.plot(V0[:, 0], V0[:, 1], "--", color="0.5", lw=0.9, label=f"開始（M = {M0}）")
for o in R[M0]["objs0"]: al = np.linspace(0, 2*np.pi, 60); ax.plot(o[0] + o[2]*np.cos(al), o[1] + o[2]*np.sin(al), "--", color="0.5", lw=0.9)
ax.set_aspect("equal"); ax.set_xlim(-0.3, 4.3); ax.set_ylim(-0.3, 6.3); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(alpha=0.25); ax.set_title("(c) 同定した幾何"); ax.legend(fontsize=7, loc="upper left")
# (d) identification error vs M
ax = axes[1, 1]; Ms = sorted(R)
ax.plot(Ms, [R[M]["wall_rms_mm"] for M in Ms], "o-", color="#2b6cb0", label="壁の位置（6 座標 rms，骨格 θ）")
ax.plot(Ms, [R[M]["corner_err_mm"] for M in Ms], "o--", color="#2b6cb0", mfc="none", label="凹角の位置誤差")
ax.plot(Ms, [R[M]["outline_rms_mm"] for M in Ms], "s-", color="#2f8f6f", label="外周の輪郭 rms（真の起伏に対して）")
ax.plot(Ms, [R[M]["objects"][0]["radial_rms_mm"] for M in Ms], "^-", color="#b23a3a", label="物体 1（円）径方向 rms")
ax.plot(Ms, [R[M]["objects"][1]["radial_rms_mm"] for M in Ms], "v-", color="#7a4ea8", label="物体 2（角丸箱）径方向 rms")
ax.plot(Ms, [1e3*max(R[M]["beta_err"]) for M in Ms], "d:", color="0.4", label="max |β 誤差| × 1000")
for lam_frac, lab in ((30, "λ/30 @ 1 kHz"), (100, "λ/100 @ 1 kHz")): ax.axhline(1e3*C/1000/lam_frac, color="0.6", lw=0.8, ls="--"); ax.text(6.5, 1e3*C/1000/lam_frac, lab, fontsize=7, va="bottom", ha="left", color="0.4")
ax.set_xscale("log"); ax.set_xticks(Ms); ax.set_xticklabels([str(M) for M in Ms]); ax.set_yscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g")); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_yticks([3, 5, 10, 20, 30, 50, 100]); ax.set_xlabel("マイク数 M"); ax.set_ylabel("誤差 [mm]"); ax.grid(alpha=0.25, which="both")
ax.set_title("(d) 同定誤差 vs M"); ax.legend(fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(HERE/"fig_closed_loop_lroom.png", dpi=130); print("saved fig_closed_loop_lroom.png")
print("\nM | wall rms (corner) | outline rms | beta max | obj1 centre / radial | obj2 centre / radial | recon est (" + " ".join(f"{f:.0f}" for f in F) + ") | true | start | rect | t")
for M in Ms:
    r = R[M]; o1, o2 = r["objects"]
    print(f"{M:2d} | {r['wall_rms_mm']:5.1f} ({r['corner_err_mm']:4.1f}) | {r['outline_rms_mm']:5.1f} | {max(r['beta_err']):.3f} | {o1['centre_err_mm']:3.0f} / {o1['radial_rms_mm']:5.1f} | {o2['centre_err_mm']:3.0f} / {o2['radial_rms_mm']:5.1f} | "
          + " ".join(f"{v:6.1f}" for v in r["recon_dB"]["est"]) + " | " + " ".join(f"{v:6.1f}" for v in r["recon_dB"]["true"]) + " | " + " ".join(f"{v:6.1f}" for v in r["recon_dB"]["start"])
          + " | " + " ".join(f"{v:6.1f}" for v in r["recon_dB"]["rect"]) + f" | {r['t_s']/60:.0f} min")
    d = np.asarray(r["recon_dB"]["est"]) - PRED[M]
    print("   ch.4 prediction (eps = outline rms): " + " ".join(f"{v:6.1f}" for v in PRED[M]) + "   est - pred: " + " ".join(f"{v:+5.1f}" for v in d) + f"   mean {d.mean():+.1f} meanabs {np.abs(d).mean():.1f} max {np.abs(d).max():.1f}  fmax {C/(30*r['outline_rms_mm']*1e-3):.0f} Hz")
    print("   wall err mm " + " ".join(f"{v:+.1f}" for v in r["wall_err_mm"]) + "  beta err " + " ".join(f"{v:.3f}" for v in r["beta_err"]))
    print("   stage recon mean dB: " + " ".join(f"{np.mean(s_['recon_dB']):.1f}" for s_ in r["stages"]) + "  stage corner mm: " + " ".join(f"{s_.get('corner_err_mm', float('nan')):.0f}" for s_ in r["stages"]))
    print("   stages (wall rms / outline rms / obj radial): " + "; ".join(f"{s['wall_rms_mm']:.1f}/{s['outline_rms_mm']:.1f}/{s['objects'][0]['radial_rms_mm']:.0f},{s['objects'][1]['radial_rms_mm']:.0f}" for s in r["stages"]))

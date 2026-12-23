# How does the wall-position error of the 2-D identification (5-3 (d)) depend on the size and on the shape of the wobble of the TRUE walls?
# 5-3d_likelihood/ident_lik_flat_M*_w1.json (no wobble), ident_lik_wob_a{2.5,5,20}_s0_M*.json and ident_lik_lowt{,_M40}.json (shape 0),
# ident_lik_wob_a10_s{1,2}_M*.json (shapes 1, 2), 5-5_crb/crb.json -> fig_wobble_amp.png, stdout
import sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
H = Path(__file__).resolve().parent; D = H/"5-3d_likelihood"; sys.path.insert(0, str(H/"../../lib")); from rooms_real import make_rect
C = json.loads((H/"5-5_crb/crb.json").read_text())["joint"]["lik"]["per"]; bw = lambda M, s: 1e3*float(np.sqrt(np.mean(np.array(C[f"{M}_{s}"]["complex"][:4])**2)))
def wobble(shape, amp):   # per wall (x0, y0, x1, y1): mean displacement, deviation about the mean, RMS about the nominal wall [mm]
    if amp == 0: return np.zeros(4), 0.0, 0.0
    T = make_rect(seed=shape, amp=amp, objs=False); o = np.asarray(T["outline"]); w = np.asarray(T["wall_id"]); d = [1e3*v for v in (o[w == 3, 0], o[w == 0, 1], o[w == 1, 0] - 5, o[w == 2, 1] - 4)]
    return np.array([v.mean() for v in d]), float(np.sqrt(np.mean([v.var() for v in d]))), float(np.sqrt(np.mean([np.mean(v**2) for v in d])))
CONDS = [(0, 0.0, "flat_M{M}_w1"), (0, 2.5, "wob_a2.5_s0_M{M}"), (0, 5.0, "wob_a5_s0_M{M}"), (0, 10.0, "lowt{m}"), (0, 20.0, "wob_a20_s0_M{M}"), (1, 10.0, "wob_a10_s1_M{M}"), (2, 10.0, "wob_a10_s2_M{M}")]
R = {}
for shape, a, pat in CONDS:
    mean, dev, rms = wobble(shape, 1e-3*a); print(f"形状 {shape + 1}，±{a:g} mm：壁ごとの平均変位 {mean.round(2)} mm，公称位置まわりの RMS {rms:.2f} mm，平均まわりの RMS {dev:.2f} mm")
    for M in (10, 40):
        f = D/("ident_lik_" + pat.format(M=M, m="_M40" if M == 40 else "") + ".json")
        if not f.exists(): print(f"  マイク {M} 本：{f.name} なし"); continue
        runs = sorted(json.loads(f.read_text())["runs"], key=lambda r: r["seed"]); e = np.array([r["wall_err_mm"] for r in runs]); b = np.array([bw(M, r["seed"]) for r in runs])
        R[(shape, a, M)] = dict(nom=np.sqrt((e**2).mean(1)), mw=np.sqrt(((e - mean)**2).mean(1)), b=b, rec=np.array([np.mean(r["recon_dB"]["est"]) for r in runs]), r1k=np.array([r["recon_dB"]["est"][-1] for r in runs]),
                                beta=np.array([np.sqrt(np.mean(np.array(r["beta_err"])**2)) for r in runs]), rms=rms)
        q = R[(shape, a, M)]; print(f"  マイク {M} 本：壁 RMS（公称位置から）{q['nom'].round(2)} 平均 {q['nom'].mean():.2f} mm（下限の {np.mean(q['nom']/b):.1f} 倍）｜（平均位置から）{q['mw'].round(2)} 平均 {q['mw'].mean():.2f} mm（{np.mean(q['mw']/b):.1f} 倍）｜"
                                    f"再構成 {q['rec'].mean():.1f} dB，1 kHz {q['r1k'].mean():.1f} dB｜beta RMS {q['beta'].mean():.4f}")
A = [0.0, 2.5, 5.0, 10.0, 20.0]; fit = {}
for M in (10, 40):   # error^2 = floor^2 + (c * amplitude)^2, floor = the error without wobble, c by least squares on the shape-0 means
    y = np.array([R[(0, a, M)]["nom"].mean() for a in A]); c = float(np.sqrt(np.sum((y[1:]**2 - y[0]**2)*np.array(A[1:])**2)/np.sum(np.array(A[1:])**4))); fit[M] = (y[0], c)
    print(f"マイク {M} 本，形状 1：誤差² = {y[0]:.2f}² + ({c:.3f} × 振幅)²，予測 {np.round(np.hypot(y[0], c*np.array(A)), 2)}，実測 {y.round(2)} mm；公称位置まわりの RMS に対する係数 {c*10/R[(0, 10.0, M)]['rms']:.2f}")
fig, ax = plt.subplots(1, 3, figsize=(18, 5.3)); col = {10: "#d62728", 40: "#1f4e8c"}; xx = np.linspace(0, 21, 100)
for M in (10, 40):
    c = col[M]; off = -0.25 if M == 10 else 0.25
    for k, key in enumerate(("nom", "mw")):
        for a in A: ax[k].plot([a + off]*3, R[(0, a, M)][key], "o", color=c, mfc="none", ms=6, mew=1.2)
        ax[k].plot(np.array(A) + off, [R[(0, a, M)][key].mean() for a in A], "o-", color=c, ms=8, lw=1.4, label=f"{M} 本，起伏の形状 1（3 試行の平均）")
        for sh, mk in ((1, "s"), (2, "^")):
            if (sh, 10.0, M) in R: ax[k].plot([10 + off + 0.9*sh]*3, R[(sh, 10.0, M)][key], mk, color=c, mfc="none", ms=6, mew=1.2); ax[k].plot(10 + off + 0.9*sh, R[(sh, 10.0, M)][key].mean(), mk, color=c, ms=9, label=f"{M} 本，形状 {sh + 1}")
        ax[k].axhline(np.mean(R[(0, 0.0, M)]["b"]), color=c, ls=":", lw=1.3, label=f"{M} 本，Cramér–Rao 下限（起伏なし）")
    ax[0].plot(xx, np.hypot(fit[M][0], fit[M][1]*xx), "--", color=c, lw=1.1, label=f"{M} 本，√(起伏なしの誤差² ＋ ({fit[M][1]:.2f} × 振幅)²)")
    ax[2].plot(np.array(A) + off, [R[(0, a, M)]["rec"].mean() for a in A], "o-", color=c, ms=8, lw=1.4, label=f"{M} 本，100〜1000 Hz の平均"); ax[2].plot(np.array(A) + off, [R[(0, a, M)]["r1k"].mean() for a in A], "o--", color=c, mfc="none", ms=8, lw=1.2, label=f"{M} 本，1 kHz")
    for sh, mk in ((1, "s"), (2, "^")):
        if (sh, 10.0, M) in R: ax[2].plot(10 + off + 0.9*sh, R[(sh, 10.0, M)]["rec"].mean(), mk, color=c, ms=9); ax[2].plot(10 + off + 0.9*sh, R[(sh, 10.0, M)]["r1k"].mean(), mk, color=c, mfc="none", ms=9, mew=1.2)
for a, yl, t in zip(ax, ("壁の位置誤差 RMS [mm]", "壁の位置誤差 RMS [mm]", "再構成 NMSE [dB]"), ("(a) 公称の壁の位置から測った誤差", "(b) 起伏の平均位置から測った誤差", "(c) 未観測点での音場の再構成")):
    a.set_xlabel("真の壁の起伏の振幅（最大変位）[mm]"); a.set_ylabel(yl); a.set_title(t, fontsize=12); a.grid(alpha=0.3); a.set_xticks(A)
ax[0].set_ylim(0, 8.5); ax[1].set_ylim(0, 8.5); ax[0].legend(fontsize=7.5, loc="upper left"); ax[1].legend(fontsize=7.5, loc="upper left"); ax[2].legend(fontsize=8.5, loc="lower right")
fig.tight_layout(); fig.savefig(H/"fig_wobble_amp.png", dpi=120); print("saved fig_wobble_amp.png")

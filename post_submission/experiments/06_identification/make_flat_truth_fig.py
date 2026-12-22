# Is the wobble of the true walls the reason why the 2-D identification (5-3 (d)) stays far above the Cramer-Rao bound?
# 5-3d_likelihood/ident_lik_lowt{,_M40}{,_bc10}.json (wobbling truth), ident_lik_flat_M{10,40}_w{1,10}.json (straight truth, same microphones,
# noise draws and start values), 5-5_crb/crb.json (joint bound of the same six frequencies) -> fig_flat_truth.png, stdout
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
H = Path(__file__).resolve().parent; D = H/"5-3d_likelihood"; C = json.loads((H/"5-5_crb/crb.json").read_text())["joint"]["lik"]["per"]; G = [(M, s) for M in (10, 40) for s in range(3)]
def runs(name): return {r["seed"]: r for r in json.loads((D/name).read_text())["runs"]}
W = {(M, w): runs(f"ident_lik_lowt{'_M40' if M == 40 else ''}{'_bc10' if w == 10 else ''}.json") for M in (10, 40) for w in (1, 10)}; F = {(M, w): runs(f"ident_lik_flat_M{M}_w{w}.json") for M in (10, 40) for w in (1, 10)}
bw = lambda M, s: 1e3*float(np.sqrt(np.mean(np.array(C[f"{M}_{s}"]["complex"][:4])**2))); bb = lambda M, s: float(np.sqrt(np.sum(np.array(C[f"{M}_{s}"]["complex"][4:])**2)/4))
q = {"壁 RMS mm": lambda r: r["wall_rms_mm"], "beta RMS": lambda r: float(np.sqrt(np.mean(np.array(r["beta_err"])**2))), "再構成 dB（6 周波数の平均）": lambda r: float(np.mean(r["recon_dB"]["est"])), "再構成 1 kHz dB": lambda r: r["recon_dB"]["est"][-1], "真の部屋の再構成 dB": lambda r: float(np.mean(r["recon_dB"]["true"]))}
for M in (10, 40):
    print(f"マイク {M} 本：下限 壁 {[round(bw(M, s), 2) for s in range(3)]} mm，beta {[round(bb(M, s), 4) for s in range(3)]}")
    for w in (1, 10):
        for n, fn in q.items(): a, b = [[fn(X[(M, w)][s]) for s in range(3)] for X in (W, F)]; print(f"  重み {w:2d} | {n} | 起伏あり {np.round(a, 4)}（平均 {np.mean(a):.4g}）→ なし {np.round(b, 4)}（平均 {np.mean(b):.4g}）")
        ra, rb = [[X[(M, w)][s]["wall_rms_mm"]/bw(M, s) for s in range(3)] for X in (W, F)]; print(f"  重み {w:2d} | 壁 / 下限 | 起伏あり {np.round(ra, 1)}（{np.mean(ra):.1f}）→ なし {np.round(rb, 1)}（{np.mean(rb):.1f}）")
fig, ax = plt.subplots(1, 3, figsize=(18, 5.3)); x = np.arange(6); lab = [f"{M} 本\n試行 {s + 1}" for M, s in G]
ax[0].plot(x, [bw(*g) for g in G], "k_", ms=26, mew=2.2, label="Cramér–Rao 下限")
for X, c, m, t in ((W, "#d62728", "o", "起伏 ±1 cm"), (F, "#1f4e8c", "s", "起伏なし")):
    for w, off, fc in ((1, -0.1, "none"), (10, 0.1, c)):
        k = dict(color=c, marker=m, mfc=fc, mew=1.7, ms=8, ls="", label=f"真の壁：{t}，重み {w}")
        ax[0].plot(x + off, [X[(M, w)][s]["wall_rms_mm"] for M, s in G], **k); ax[1].plot(x + off, [X[(M, w)][s]["wall_rms_mm"]/bw(M, s) for M, s in G], **k); ax[2].plot(x + off, [np.mean(X[(M, w)][s]["recon_dB"]["est"]) for M, s in G], **k)
ax[2].plot(x, [np.mean(F[(M, 1)][s]["recon_dB"]["true"]) for M, s in G], "k_", ms=26, mew=2.2, label="真の壁と β を与えた場合（起伏なし）"); ax[1].axhline(1, color="k", lw=1)
for a, yl, t in zip(ax, ("壁の位置誤差 RMS [mm]", "壁の位置誤差 / 下限", "再構成 NMSE [dB]（100〜1000 Hz の平均）"), ("(a) 壁の位置誤差", "(b) 下限との比", "(c) 未観測点での音場の再構成")):
    a.set_xticks(x); a.set_xticklabels(lab); a.set_ylabel(yl); a.set_title(t, fontsize=12); a.grid(alpha=0.3, axis="y")
ax[0].set_ylim(0, 4.6); ax[1].set_ylim(0, 10); ax[0].legend(fontsize=9, ncol=2, loc="upper center"); ax[2].legend(fontsize=8.5, loc="lower left"); ax[2].set_ylim(-60, -24)
fig.tight_layout(); fig.savefig(H/"fig_flat_truth.png", dpi=120); print("saved fig_flat_truth.png")

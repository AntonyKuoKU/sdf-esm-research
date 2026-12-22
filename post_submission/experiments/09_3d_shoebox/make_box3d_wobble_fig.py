# Identification of the shoebox when the TRUE walls have a +-1 cm wobble that the model (flat walls) does not know; boundary weight 10.
# ident_box3d_M*_s*_f500_w10{,_wob10s0}.json, ../14_3d_crb/crb_3d_box.json, fem_box_f*_h*{,_wob10s0}.npz -> fig_box3d_wobble.png, stdout
# (a) wall error, flat vs wobbling truth, with the Cramer-Rao bound of the flat-wall model;  (b) ratio to the bound;
# (c) change of the field caused by the wobble against the noise level, and the reconstruction error with the identified model.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; RUNS = [(5, 0), (10, 0), (10, 1), (10, 2), (20, 0), (40, 0)]; T = "_wob10s0"
C = json.loads((HERE.parent/"14_3d_crb/crb_3d_box.json").read_text()); F = C["freqs"]
def load(M, s, t): r = json.loads((HERE/f"ident_box3d_M{M}_s{s}_f500_w10{t}.json").read_text()); r["b"] = float(np.sqrt(np.mean(np.sum((np.array(r["betas"]) - np.array(r["beta_true"]))**2, 1)))); return r
def crb(M, s): return [x for x in C["rows"] if x["fset"] == F and x["variant"] == "all" and x["M"] == M and x["seed"] == s][0]
W = np.load(HERE/f"fem_box_f100_h0.1{T}.npz"); m = 1e3*W["wobble_mean"]; plane = np.array([m[0], m[2], m[4], -m[1], -m[3], -m[5]])      # mean plane of each wobbling wall
eff = []
for f, h in zip(F, ("0.1", "0.1", "0.0625", "0.0625")):
    a, b = [np.load(HERE/f"fem_box_f{f:.0f}_h{h}{t}.npz")["p_ev"] for t in (T, "")]; eff.append(10*np.log10((abs(a - b)**2).sum()/(abs(b)**2).sum()))
print("起伏の RMS（面 x0, x1, y0, y1, z0, z1）mm", np.round(1e3*W["wobble_rms"], 1), "，平均の変位 mm", np.round(m, 2)); print("起伏による音場の変化 dB", np.round(eff, 1))
A, B, K = [load(*r, "") for r in RUNS], [load(*r, T) for r in RUNS], [crb(*r) for r in RUNS]
for (M, s), a, b, c in zip(RUNS, A, B, K):
    q = np.sqrt(np.mean((np.array(b["wall_err_mm"]) - plane)**2)); k = c["wall_rms_mm"]
    print(f" M{M:2d} {s + 1} | 下限 {k:.1f} | 壁 RMS 平ら {a['wall_rms_mm']:.1f}（{a['wall_rms_mm']/k:.1f} 倍）→ 起伏 {b['wall_rms_mm']:.1f}（{b['wall_rms_mm']/k:.1f} 倍；平均面から {q:.1f}）| beta {a['b']:.4f} → {b['b']:.4f}（下限 {c['beta_rms']:.4f}）| "
          f"再構成 {np.mean(a['recon_dB']['est']):.1f} → {np.mean(b['recon_dB']['est']):.1f}，500 Hz {a['recon_dB']['est'][3]:.1f} → {b['recon_dB']['est'][3]:.1f}（平らな真の壁 {b['recon_dB']['true'][3]:.1f}）")
ra, rb = [np.array([r["wall_rms_mm"]/c["wall_rms_mm"] for r, c in zip(R, K)]) for R in (A, B)]
print(f"平均：壁 {np.mean([r['wall_rms_mm'] for r in A]):.1f} → {np.mean([r['wall_rms_mm'] for r in B]):.1f} mm，下限との比 {ra.mean():.1f}（{ra.min():.1f}〜{ra.max():.1f}）→ {rb.mean():.1f}（{rb.min():.1f}〜{rb.max():.1f}），beta の比 {np.mean([r['b']/c['beta_rms'] for r, c in zip(A, K)]):.1f} → {np.mean([r['b']/c['beta_rms'] for r, c in zip(B, K)]):.1f}")

fig, ax = plt.subplots(1, 3, figsize=(18, 5.4)); x = np.arange(len(RUNS)); lab = [f"{M} 本\n試行 {s + 1}" for M, s in RUNS]; ca, cb = "#1f4e8c", "#d62728"
ax[0].plot(x, [c["wall_rms_mm"] for c in K], "k_", ms=26, mew=2.2, label="Cramér–Rao 下限（平らな壁のモデル）")
for a, ya, yb, yl, t in ((ax[0], [r["wall_rms_mm"] for r in A], [r["wall_rms_mm"] for r in B], "壁の位置誤差 RMS [mm]", "(a) 壁の位置誤差"), (ax[1], ra, rb, "壁の位置誤差 / 下限", "(b) 下限との比")):
    a.plot(x - 0.12, ya, "s", color=ca, mfc="none", mew=1.8, ms=8, label="真の壁が平ら"); a.plot(x + 0.12, yb, "o", color=cb, ms=8, label="真の壁に ±1 cm の起伏")
    a.set_xticks(x); a.set_xticklabels(lab); a.set_ylabel(yl); a.set_ylim(0, None); a.grid(alpha=0.3, axis="y"); a.legend(fontsize=9.5); a.set_title(t, fontsize=12)
ax[1].axhline(1, color="k", lw=1)
a = ax[2]; big = [i for i, (M, s) in enumerate(RUNS) if M >= 10]
a.plot(F, eff, "k^-", label="起伏による音場の変化（FEM どうしの差）"); a.axhline(-30, color="0.5", ls=":", label="観測の雑音（SNR 30 dB）")
a.plot(F, np.mean([A[i]["recon_dB"]["est"] for i in big], 0), "s--", color=ca, mfc="none", mew=1.6, label="再構成，真の壁が平ら（10 本以上の平均）"); a.plot(F, np.mean([B[i]["recon_dB"]["est"] for i in big], 0), "o-", color=cb, label="再構成，起伏あり（10 本以上の平均）")
a.set_xticks(F); a.set_xlabel("周波数 [Hz]"); a.set_ylabel("NMSE [dB]"); a.grid(alpha=0.3); a.legend(fontsize=9); a.set_title("(c) 起伏の影響と周波数", fontsize=12)
fig.tight_layout(); fig.savefig(HERE/"fig_box3d_wobble.png", dpi=120); print("saved fig_box3d_wobble.png")

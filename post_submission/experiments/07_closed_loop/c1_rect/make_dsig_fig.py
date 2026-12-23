# C1 with the two-sided bounded output and no corner gate (closed_loop_rect_M*_dsig_nogate.json, queue_dsig.sh) against the original
# runs with the linear output and the gate (closed_loop_rect_M*.json) -> fig_closed_loop_rect_dsig.png, stdout
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
H = Path(__file__).resolve().parent; MS = (5, 10, 20, 40); col = {5: "#7f7f7f", 10: "#d62728", 20: "#2ca02c", 40: "#1f4e8c"}
A = {M: json.loads((H/f"closed_loop_rect_M{M}.json").read_text()) for M in MS}; B = {M: json.loads((H/f"closed_loop_rect_M{M}_dsig_nogate.json").read_text()) for M in MS}
for M in MS:
    for n, r in (("従来（制限なし＋ゲート）", A[M]), ("両側の出力＋ゲートなし", B[M])):
        o = r["objects"]; rec = np.array(r["recon_dB"]["est"])
        print(f"M {M:2d} {n}：骨格の壁 RMS {r['wall_rms_mm']:.1f} mm（{np.round(r['wall_err_mm'], 1)}），外周 RMS {r['outline_rms_mm']:.1f}（最大 {r['outline_max_mm']:.1f}）mm，max|Δβ| {max(r['beta_err']):.3f}，"
              f"物体 中心/径方向 {o[0]['centre_err_mm']:.0f}/{o[0]['radial_rms_mm']:.0f}，{o[1]['centre_err_mm']:.0f}/{o[1]['radial_rms_mm']:.0f} mm，再構成 {rec.round(1)}（平均 {rec.mean():.1f}）dB")
fig, ax = plt.subplots(1, 3, figsize=(18, 5.2)); f = np.array(A[10]["eval_freqs"]); x = np.arange(4); w = 0.38
for M in MS:
    ax[0].semilogx(f, A[M]["recon_dB"]["est"], "o--", color=col[M], mfc="none", lw=1.2, label=f"{M} 本，従来"); ax[0].semilogx(f, B[M]["recon_dB"]["est"], "s-", color=col[M], lw=1.6, label=f"{M} 本，両側＋ゲートなし")
ax[0].set_xticks(f); ax[0].set_xticklabels([f"{v:.0f}" for v in f], fontsize=8); ax[0].set_xlabel("周波数 [Hz]（同定は 1000 Hz まで）"); ax[0].set_ylabel("再構成 NMSE [dB]"); ax[0].legend(fontsize=8, ncol=2); ax[0].set_title("(a) 未観測点での音場の再構成", fontsize=12)
for k, (key, t) in enumerate((("outline_rms_mm", "(b) 外周（骨格＋残差）の誤差 RMS"), ("wall_rms_mm", "(c) 骨格の壁の位置誤差 RMS"))):
    a = ax[k + 1]; va = [A[M][key] for M in MS]; vb = [B[M][key] for M in MS]
    a.bar(x - w/2, va, w, color="#bbbbbb", edgecolor="k", label="従来（制限なしの出力＋ゲート）"); a.bar(x + w/2, vb, w, color="#1f4e8c", edgecolor="k", label="両側の出力＋ゲートなし")
    for i in range(4): a.text(x[i] - w/2, va[i] + 0.3, f"{va[i]:.1f}", ha="center", fontsize=9); a.text(x[i] + w/2, vb[i] + 0.3, f"{vb[i]:.1f}", ha="center", fontsize=9)
    a.set_xticks(x); a.set_xticklabels([f"{M} 本" for M in MS]); a.set_ylabel("誤差 [mm]"); a.set_title(t, fontsize=12); a.legend(fontsize=9); a.set_ylim(0, 30)
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(H/"fig_closed_loop_rect_dsig.png", dpi=120); print("saved fig_closed_loop_rect_dsig.png")

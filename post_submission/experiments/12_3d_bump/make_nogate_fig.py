# Can the gate (residual forced to 0 near the edges of a face) be removed in 3-D, as in the 2-D rectangle?   (queue_nogate.sh, queue_gate_ctrl.sh)
# Truth: box 5 x 4 x 3 m + one bump (+30 cm) at the centre of the wall x = 0.  Same microphones, noise, start values and stages; boundary weight 10.
#   A : gate, output range -20 ... +40 cm   ident_bump3d_<truth>_res_M*_s*_G_M*_dsigl1_s*_bc10.json   (addendum 12/20)
#   B : gate, output range -40 ... +40 cm   ident_bump3d_<truth>_res_M*_s*_sym_bc10.json              (control with the same range as C)
#   C : no gate, -40 ... +40 cm             ident_bump3d_<truth>_res_M*_s*_sym_bc10_nogate.json
# -> fig_nogate.png, stdout
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
H = Path(__file__).resolve().parent; T = "f0c2.2-1.4W0.7a+30"; G = [(M, s) for M in (40, 10) for s in range(3)]
CFG = [("A", "ゲートあり，出力 −20〜+40 cm", "#7f7f7f", "^", lambda M, s: f"G_M{M}_dsigl1_s{s}_bc10"), ("B", "ゲートあり，出力 −40〜+40 cm", "#1f4e8c", "s", lambda M, s: "sym_bc10"), ("C", "ゲートなし，出力 −40〜+40 cm", "#d62728", "o", lambda M, s: "sym_bc10_nogate")]
def load(M, s, tag):
    d = json.loads((H/f"ident_bump3d_{T}_res_M{M}_s{s}_{tag}.json").read_text()); a = d["args"]
    return dict(wall=d["wall_rms_mm"], peak=d["feat_peak_est_mm"], feat=d["feat_rms_mm"], surf=d["surf_rms_mm"], rec=float(np.mean(d["recon_dB"]["est"]["inner"])), true=float(np.mean(d["recon_dB"]["true"]["inner"])),
                box=float(np.mean(d["recon_dB"]["true_box_only"]["inner"])), a_min=a["a_min"], a_max=a["a_max"], r_in=a["r_in"], r0=a["r0"], w_bc=a["w_bc"], prior=a["prior_l1"], out=a["out"])
R = {(k, M, s): load(M, s, fn(M, s)) for k, _, _, _, fn in CFG for M, s in G}
for k, name, *_ in CFG: r = R[(k, 40, 0)]; print(f"{k}：{name} | out {r['out']} a_min {r['a_min']} a_max {r['a_max']} r_in {r['r_in']} r0 {r['r0']} w_bc {r['w_bc']} prior_l1 {r['prior']}")
for M, s in G:
    print(f"マイク {M} 本，試行 {s + 1}（真の壁面を与えたモデル {R[('B', M, s)]['true']:.1f} dB，凸部を無視した真の直方体 {R[('B', M, s)]['box']:.1f} dB）")
    for k, name, *_ in CFG: r = R[(k, M, s)]; print(f"   {k} | 壁 {r['wall']:5.1f} mm | 頂点 {r['peak']:+6.0f} mm（形の誤差 {r['feat']:5.1f}）| 壁面全体 {r['surf']:4.1f} mm | 再構成 {r['rec']:6.1f} dB")
for M in (40, 10):
    for q, n in (("wall", "壁 mm"), ("feat", "形の誤差 mm"), ("rec", "再構成 dB")): print(f"マイク {M} 本 | {n} | " + " / ".join(f"{k} {np.mean([R[(k, M, s)][q] for s in range(3)]):.1f}" for k, *_ in CFG) + f" | C − B の差 {np.round([R[('C', M, s)][q] - R[('B', M, s)][q] for s in range(3)], 1)}")
fig, ax = plt.subplots(1, 3, figsize=(18, 5.3)); x = np.arange(6); lab = [f"{M} 本\n試行 {s + 1}" for M, s in G]
for j, (k, name, c, m, _) in enumerate(CFG):
    kw = dict(color=c, marker=m, ms=9, mew=1.6, mfc="none" if k == "A" else c, ls="", label=name); off = 0.18*(j - 1)
    ax[0].plot(x + off, [R[(k, M, s)]["peak"] for M, s in G], **kw); ax[1].plot(x + off, [R[(k, M, s)]["wall"] for M, s in G], **kw); ax[2].plot(x + off, [R[(k, M, s)]["rec"] for M, s in G], **kw)
ax[0].axhline(300, color="k", lw=1.2, label="真値 +300 mm"); ax[0].axhline(0, color="k", lw=0.6, ls=":")
ax[2].plot(x, [R[("B", M, s)]["true"] for M, s in G], "k_", ms=26, mew=2.2, label="真の壁面と β を与えたモデル"); ax[2].plot(x, [R[("B", M, s)]["box"] for M, s in G], "_", color="0.55", ms=26, mew=2.2, label="凸部を無視した真の直方体")
ax[1].set_yscale("log")
for a_, t, y in zip(ax, ("(a) 凸部の頂点の高さ", "(b) 壁 6 面の位置の誤差", "(c) 音場の再構成（4 周波数の平均，壁から 0.5 m 以上内側）"), ("推定された頂点の高さ [mm]", "壁の誤差 [mm]（6 面の RMS）", "再構成 NMSE [dB]")):
    a_.set_xticks(x); a_.set_xticklabels(lab); a_.axvline(2.5, color="k", lw=0.6); a_.set_title(t); a_.set_ylabel(y); a_.grid(alpha=0.3, which="both")
ax[0].legend(fontsize=9, loc="center left"); ax[1].legend(fontsize=9, loc="upper left"); ax[2].set_ylim(-46, 2); ax[2].legend(fontsize=9, loc="upper center", ncol=2)
fig.suptitle("3 次元でゲートを外せるか：直方体 5 × 4 × 3 m ＋ 壁 x = 0 の中央の凸部（+30 cm），重み 10，マイク 40・10 本 × 3 試行", fontsize=12)
fig.tight_layout(); fig.savefig(H/"fig_nogate.png", dpi=120); print("saved fig_nogate.png")

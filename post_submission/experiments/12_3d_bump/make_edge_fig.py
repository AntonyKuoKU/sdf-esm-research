# Can the gate be removed when the bump lies next to an edge of its face?   (queue_edge.sh; the centre case is queue_nogate.sh / queue_gate_ctrl.sh)
# Truth: box 5 x 4 x 3 m + one bump (+30 cm, radius 0.7 m) on the wall x = 0, at the centre of the wall / touching one edge / touching two edges.
# Same microphones (40), noise, start values and stages for the two models; boundary weight 10; output range -40 ... +40 cm.
#   B : gate (residual 0 within 0.10 m of an edge, full beyond 0.30 m)   ident_bump3d_<truth>_res_M40_s*_sym_bc10.json
#   C : no gate (--r_in 0 --r0 0.02)                                      ident_bump3d_<truth>_res_M40_s*_sym_bc10_nogate.json
# -> fig_edge.png, stdout
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
H = Path(__file__).resolve().parent
ROOMS = [("壁の中央", "f0c2.2-1.4W0.7a+30"), ("稜 1 本に接する", "f0c0.7-1.4W0.7a+30"), ("稜 2 本に接する", "f0c0.7-0.7W0.7a+30")]
CFG = [("B", "ゲートあり", "#1f4e8c", "s", "sym_bc10"), ("C", "ゲートなし", "#d62728", "o", "sym_bc10_nogate")]
G = [(i, s) for i in range(len(ROOMS)) for s in range(3)]
def load(T, s, tag):
    p = H/f"ident_bump3d_{T}_res_M40_s{s}_{tag}.json"
    if not p.exists(): return None
    d = json.loads(p.read_text()); a = d["args"]; f = d["hist"][-1]
    return dict(wall=d["wall_rms_mm"], peak=d["feat_peak_est_mm"], feat=d["feat_rms_mm"], surf=d["surf_rms_mm"], rec=float(np.mean(d["recon_dB"]["est"]["inner"])), rec500=float(d["recon_dB"]["est"]["inner"][-1]),
                true=float(np.mean(d["recon_dB"]["true"]["inner"])), box=float(np.mean(d["recon_dB"]["true_box_only"]["inner"])), obj=f.get("obj", f.get("J", np.nan)) if isinstance(f, dict) else np.nan,
                a_min=a["a_min"], a_max=a["a_max"], r_in=a["r_in"], r0=a["r0"], w_bc=a["w_bc"], out=a["out"])
R = {(k, i, s): load(ROOMS[i][1], s, tag) for k, _, _, _, tag in CFG for i, s in G}
get = lambda k, i, s, q: R[(k, i, s)][q] if R[(k, i, s)] else np.nan
for k, name, *_ in CFG:
    r = next(v for (kk, _, _), v in R.items() if kk == k and v); print(f"{k}：{name} | out {r['out']} a_min {r['a_min']} a_max {r['a_max']} r_in {r['r_in']} r0 {r['r0']} w_bc {r['w_bc']}")
for i, s in G:
    print(f"{ROOMS[i][0]}，試行 {s + 1}（真の壁面を与えたモデル {get('B', i, s, 'true'):.1f} dB，凸部を無視した真の直方体 {get('B', i, s, 'box'):.1f} dB）")
    for k, name, *_ in CFG:
        r = R[(k, i, s)]
        print(f"   {k} | 壁 {r['wall']:5.1f} mm | 頂点 {r['peak']:+6.0f} mm（形の誤差 {r['feat']:5.1f}）| 壁面全体 {r['surf']:4.1f} mm | 再構成 {r['rec']:6.1f} dB（500 Hz {r['rec500']:6.1f}）| 目的関数 {r['obj']:8.1f}" if r else f"   {k} | （未実行）")
for i, (rn, _) in enumerate(ROOMS):
    for q, n in (("wall", "壁 mm"), ("peak", "頂点 mm"), ("feat", "形の誤差 mm"), ("rec", "再構成 dB")):
        print(f"{rn} | {n} | " + " / ".join(f"{k} {np.nanmean([get(k, i, s, q) for s in range(3)]):.1f}" for k, *_ in CFG) + f" | C − B の差 {np.round([get('C', i, s, q) - get('B', i, s, q) for s in range(3)], 1)}")
fig, ax = plt.subplots(1, 3, figsize=(18, 5.3)); x = np.arange(len(G)); lab = [f"試行 {s + 1}" for _, s in G]
for j, (k, name, c, m, _) in enumerate(CFG):
    kw = dict(color=c, marker=m, ms=9, mew=1.6, mfc=c, ls="", label=name); off = 0.14*(2*j - 1)
    for a_, q in zip(ax, ("peak", "feat", "rec")): a_.plot(x + off, [get(k, i, s, q) for i, s in G], **kw)
ax[0].axhline(300, color="k", lw=1.2, label="真値 +300 mm"); ax[0].axhline(0, color="k", lw=0.6, ls=":")
ax[2].plot(x, [get("B", i, s, "true") for i, s in G], "k_", ms=26, mew=2.2, label="真の壁面と β を与えたモデル"); ax[2].plot(x, [get("B", i, s, "box") for i, s in G], "_", color="0.55", ms=26, mew=2.2, label="凸部を無視した真の直方体")
for a_, t, y in zip(ax, ("(a) 凸部の頂点の高さ", "(b) 凸部の形の誤差", "(c) 音場の再構成（4 周波数の平均，壁から 0.5 m 以上内側）"), ("推定された頂点の高さ [mm]", "形の誤差 [mm]（凸部の範囲の RMS）", "再構成 NMSE [dB]")):
    a_.set_xticks(x); a_.set_xticklabels(lab); a_.set_xlim(-0.5, 8.5); a_.set_title(t); a_.set_ylabel(y); a_.grid(alpha=0.3, which="both")
    for b in (2.5, 5.5): a_.axvline(b, color="k", lw=0.6)
    for i, (rn, _) in enumerate(ROOMS): a_.text((3*i + 1.5)/9, -0.13, rn, ha="center", va="top", fontsize=11, transform=a_.transAxes)
ax[0].legend(fontsize=9, loc="lower left"); ax[1].legend(fontsize=9, loc="upper left"); ax[2].set_ylim(-48, 2); ax[2].legend(fontsize=9, loc="upper center", ncol=2)
fig.suptitle("凸部が稜に接するときのゲートの有無：直方体 5 × 4 × 3 m ＋ 壁 x = 0 の凸部（+30 cm，半径 0.7 m），重み 10，マイク 40 本 × 3 試行", fontsize=12)
fig.tight_layout(); fig.subplots_adjust(bottom=0.17); fig.savefig(H/"fig_edge.png", dpi=120); print("saved fig_edge.png")

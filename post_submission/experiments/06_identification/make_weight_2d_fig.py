# 2-D check of the boundary weight in the marginal likelihood (weight 1 vs 10), rectangle (5-3 (d)) and L-room (5-4 (c)).
# 5-3d_likelihood/ident_lik_lowt{,_bc10,_M40,_M40_bc10}.json, 5-4c_lroom/ident_lroom_M{10,40}{,_bc10}.json -> fig_weight_2d.png, stdout
# (a) error of every wall, weight 1 against weight 10;  (b) wall RMS error per case;  (c) reconstruction NMSE (mean of 6 frequencies).
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; J = lambda p: json.loads((HERE/p).read_text())
CASES = []   # label, colour, marker, run with weight 1, run with weight 10
for M, t, c in ((10, "", "#1f4e8c"), (40, "_M40", "#2e8b57")):
    a, b = J(f"5-3d_likelihood/ident_lik_lowt{t}.json")["runs"], J(f"5-3d_likelihood/ident_lik_lowt{t}_bc10.json")["runs"]
    for r1, r2 in zip(sorted(a, key=lambda r: r["seed"]), sorted(b, key=lambda r: r["seed"])): CASES.append((f"矩形，{M} 本，試行 {r1['seed'] + 1}", c, "o", r1, r2))
for M, c in ((10, "#d98c1f"), (40, "#d62728")): CASES.append((f"L 形，{M} 本", c, "s", J(f"5-4c_lroom/ident_lroom_M{M}.json"), J(f"5-4c_lroom/ident_lroom_M{M}_bc10.json")))
brms = lambda r: float(np.sqrt(np.mean(np.array(r["beta_err"])**2)))
print("場合 | 壁 RMS mm 重み 1 -> 10 | 壁ごとの差の最大 mm | beta RMS 1 -> 10 | 再構成の平均 dB 1 -> 10")
for lab, c, m, r1, r2 in CASES:
    print(f" {lab:14s} | {r1['wall_rms_mm']:.2f} -> {r2['wall_rms_mm']:.2f} | {np.max(np.abs(np.array(r1['wall_err_mm']) - np.array(r2['wall_err_mm']))):.1f} | {brms(r1):.4f} -> {brms(r2):.4f} | {np.mean(r1['recon_dB']['est']):.1f} -> {np.mean(r2['recon_dB']['est']):.1f}"
          + (f" | 段階ごとの壁 RMS 重み 1 {[round(s['wall_rms_mm'], 1) for s in r1['stages']]}，重み 10 {[round(s['wall_rms_mm'], 1) for s in r2['stages']]}" if "L 形" in lab else ""))
fig, ax = plt.subplots(1, 3, figsize=(18, 5.6)); a = ax[0]; a.plot([-10, 10], [-10, 10], "k-", lw=0.8); seen = set()
for lab, c, m, r1, r2 in CASES:
    g = lab.rsplit("，試行", 1)[0]; a.plot(r1["wall_err_mm"], r2["wall_err_mm"], m, color=c, mfc="none", mew=1.6, ms=8, label=None if g in seen else g); seen.add(g)
a.set_xlim(-10, 10); a.set_ylim(-10, 10); a.set_aspect("equal"); a.grid(alpha=0.3); a.set_xlabel("壁ごとの位置誤差 [mm]，重み 1"); a.set_ylabel("壁ごとの位置誤差 [mm]，重み 10"); a.legend(fontsize=9, loc="upper left")
a.annotate("L 形，40 本の重み 10 は 6 面のうち 3 面が\n範囲外（+14〜+40 mm，最後の段階で失敗）", (0.98, 0.03), xycoords="axes fraction", ha="right", fontsize=9); a.set_title("(a) 壁ごとの誤差：重み 1 と 10 の比較", fontsize=12)
x = np.arange(len(CASES)); labs = [q[0].replace("，試行 ", "\n試行 ").replace("形，", "形\n") for q in CASES]
a = ax[1]; a.bar(x - 0.2, [q[3]["wall_rms_mm"] for q in CASES], 0.4, color="#d62728", label="重み 1（これまで）"); a.bar(x + 0.2, [q[4]["wall_rms_mm"] for q in CASES], 0.4, color="#1f4e8c", label="重み 10")
a.set_ylabel("壁の位置誤差 RMS [mm]"); a.legend(fontsize=9, loc="upper left"); a.set_title("(b) 壁の位置誤差", fontsize=12)
a = ax[2]; a.plot(x, [np.mean(q[3]["recon_dB"]["est"]) for q in CASES], "o", color="#d62728", ms=9, mfc="none", mew=1.8, label="重み 1（これまで）"); a.plot(x, [np.mean(q[4]["recon_dB"]["est"]) for q in CASES], "s", color="#1f4e8c", ms=6, label="重み 10")
a.set_ylim(-34, -14); a.set_ylabel("再構成 NMSE [dB]（100〜1000 Hz の 6 周波数の平均）"); a.legend(fontsize=9, loc="upper left"); a.set_title("(c) 未観測点での音場の再構成", fontsize=12)
for a in ax[1:]: a.set_xticks(x); a.set_xticklabels(labs, fontsize=9); a.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(HERE/"fig_weight_2d.png", dpi=130); print("saved fig_weight_2d.png")

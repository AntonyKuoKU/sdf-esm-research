# Identification of an object whose shape is not told (rounded box 0.8 x 0.6 x 0.5 m, edge radius 0.1 m, rotated 20 deg about z).
# ident_shape3d_<name>_{nn,sh,sphere,shape,none}_M{40,10}_s*.json (+ _surface.npz), jscan_*.json -> fig_shape3d.png, stdout (numbers quoted in README.md)
# (a) surface error per model and number of microphones;  (b) surface error after each stage (nn / sh);  (c) reconstruction NMSE near the object;
# (d)(e) horizontal section through the object centre (z = 1.4 m): truth, start and estimates (40 mics, trial 1 / 10 mics, trial 1);
# (f) objective at the true walls, admittances and form with the object scaled (jscan_*.json, run_ident_shape3d.py --jscan): where its minimum lies.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; NAME = "rb3.3-2.5-1.4_0.8x0.6x0.5r0.1z20"
LAB = {"nn": "神経残差", "sh": "球面調和関数（2〜8 次）", "sphere": "球のまま", "shape": "正しい形（中心と 3 辺のみ）", "none": "物体を入れない"}
COL = {"nn": "#1f4e8c", "sh": "#2e8b57", "sphere": "#e8743b", "shape": "#7b4fa0", "none": "0.5"}
def load(m, M, s):
    f = HERE/f"ident_shape3d_{NAME}_{m}_M{M}_s{s}.json"
    return json.loads(f.read_text()) if f.exists() else None
def runs(m, M): return [r for r in (load(m, M, s) for s in range(3)) if r]

print("モデル | マイク 試行 | 壁 RMS mm | β の誤差 | 表面誤差 RMS mm（最大）| 体積の誤差 % | 重心の誤差 mm | 目的関数 推定値 / 真のモデル / 物体なしの真値 | 再構成 dB 全体 / 物体の近く（4 周波数の平均） | 時間 分")
for m in LAB:
    for M in (40, 10):
        for s, r in enumerate(runs(m, M)):
            ob = "" if m == "none" else f"{r['surf_rms_mm']:5.1f} ({r['surf_max_mm']:3.0f}) | {r['vol_err_pct']:+5.1f} | {r['centroid_err_mm']:5.1f}"
            print(f" {LAB[m]:20s} | M{M:2d} {s + 1} | {r['wall_rms_mm']:4.1f} | {r['beta_err']:.3f} | {ob or '— | — | —'} | {r['J_est']:.1f} / {r['J_true']:.1f} / {r['J_true_box']:.1f} | "
                  f"{np.mean(r['recon_dB']['est']['all']):.1f} / {np.mean(r['recon_dB']['est']['near']):.1f} | {r['t_s']/60:.0f}")
for M in (40, 10):
    r = runs("nn", M)
    print(f" 参考 M{M}：真のモデルの再構成 {np.round([np.mean(x['recon_dB']['true']['all']) for x in r], 1)} / 近く {np.round([np.mean(x['recon_dB']['true']['near']) for x in r], 1)}；"
          f"真の壁と β で物体を無視 {np.round([np.mean(x['recon_dB']['true_box_only']['all']) for x in r], 1)} / 近く {np.round([np.mean(x['recon_dB']['true_box_only']['near']) for x in r], 1)}；初期値 {np.round([np.mean(x['recon_dB']['start']['all']) for x in r], 1)}")
for m in ("nn", "sh"):
    for M in (40, 10):
        for s, r in enumerate(runs(m, M)): print(f" {LAB[m]} M{M} 試行 {s + 1}：段階ごとの表面誤差 mm {[round(x['surf_rms_mm'], 1) for x in r['stages']]}，体積 % {[round(x['vol_err_pct'], 1) for x in r['stages']]}")
JS = sorted(HERE.glob(f"jscan_{NAME}_M*_s*.json"))
for f in JS:
    J = json.loads(f.read_text()); rows = J["rows"]; best = min(rows, key=lambda x: x["J"])
    print(f" 目的関数の走査 {f.stem.split(NAME + '_')[1]}：" + "，".join(f"{x['scale']:.2f} → {x['J']:.1f}" for x in rows) + f"（最小は {best['scale']:.2f} 倍）")

fig, ax = plt.subplots(2, 3, figsize=(21, 13.5)); ax = ax.ravel()
a = ax[0]; MODELS = ["nn", "sh", "shape", "sphere"]
for i, m in enumerate(MODELS):
    for j, M in enumerate((40, 10)):
        v = [r["surf_rms_mm"] for r in runs(m, M)]; x = i + (j - 0.5)*0.36
        a.bar(x, np.mean(v), 0.32, color=COL[m], alpha=0.35 if M == 10 else 0.8, label=f"マイク {M} 本" if i == 0 else None, edgecolor=COL[m])
        a.plot([x]*len(v), v, "o", color="k", ms=4)
a.set_xticks(range(len(MODELS))); a.set_xticklabels([LAB[m].replace("（", "\n（") for m in MODELS], fontsize=9); a.set_ylabel("表面の誤差 RMS [mm]"); a.grid(alpha=0.3, axis="y")
a.legend(fontsize=9, title="濃い：40 本，薄い：10 本（点 ＝ 各試行）", title_fontsize=8.5); a.set_title("(a) 物体の表面の誤差（初期値の球：76〜128 mm）", fontsize=12)
a = ax[1]; ST = ["100・200 Hz", "＋残差", "＋300 Hz", "＋500 Hz"]
for m, ls in (("nn", "-"), ("sh", "--")):
    for M in (40, 10):
        for s, r in enumerate(runs(m, M)):
            a.plot(range(4), [x["surf_rms_mm"] for x in r["stages"]], ls, marker="s" if M == 40 else "o", color=COL[m], alpha=0.9 if M == 40 else 0.45, mfc="none",
                   label=f"{LAB[m]}，{M} 本" if s == 0 else None)
a.set_xticks(range(4)); a.set_xticklabels(ST); a.set_xlabel("段階の終わり（2 段階目から形の残差を動かす）"); a.set_ylabel("表面の誤差 RMS [mm]"); a.grid(alpha=0.3); a.legend(fontsize=8.5); a.set_title("(b) 段階ごとの表面の誤差", fontsize=12)
a = ax[2]; ALL = ["nn", "sh", "shape", "sphere", "none"]
for i, m in enumerate(ALL):
    for j, M in enumerate((40, 10)):
        v = [np.mean(r["recon_dB"]["est"]["near"]) for r in runs(m, M)]; x = i + (j - 0.5)*0.36
        a.bar(x, np.mean(v), 0.32, color=COL[m], alpha=0.35 if M == 10 else 0.8, edgecolor=COL[m]); a.plot([x]*len(v), v, "o", color="k", ms=4)
for M, ls in ((40, "-"), (10, ":")):
    a.axhline(np.mean([np.mean(r["recon_dB"]["true"]["near"]) for r in runs("nn", M)]), color="k", ls=ls, lw=1.2, label=f"真のモデル（{M} 本）")
a.set_xticks(range(len(ALL))); a.set_xticklabels([LAB[m].replace("（", "\n（") for m in ALL], fontsize=9); a.set_ylabel("再構成 NMSE [dB]（物体から 0.5 m 以内，4 周波数の平均）")
a.grid(alpha=0.3, axis="y"); a.legend(fontsize=9, loc="lower right"); a.set_title("(c) 物体の近くでの音場の再構成", fontsize=12); a.set_ylim(None, 0)
for k, M in enumerate((40, 10)):
    a = ax[3 + k]
    for m, ls in (("nn", "-"), ("sh", "--"), ("sphere", ":"), ("shape", "-.")):
        f = HERE/f"ident_shape3d_{NAME}_{m}_M{M}_s0_surface.npz"
        if not f.exists(): continue
        z = np.load(f); U = z["U"]; sel = np.abs(U[:, 2]) < 0.06; o = np.argsort(np.arctan2(U[sel, 1], U[sel, 0]))
        for key, cc, col, lw, lab in (("rho_est", "c_est", COL[m], 1.8, LAB[m]), ("rho_true", "c_true", "k", 2.6, "真の形")):
            if key == "rho_true" and m != "nn": continue
            P = np.asarray(z[cc])[None, :2] + (z[key][sel][:, None]*U[sel][:, :2])[o]; P = np.vstack([P, P[:1]])
            a.plot(P[:, 0], P[:, 1], ls if key == "rho_est" else "-", color=col, lw=lw, label=lab, zorder=3 if key == "rho_true" else 2)
    r0 = load("nn", M, 0); c0 = np.array(r0["c0"]); th = np.linspace(0, 2*np.pi, 200)
    a.plot(c0[0] + 0.35*np.cos(th), c0[1] + 0.35*np.sin(th), color="0.6", lw=1, label="初期値（半径 0.35 m の球）")
    a.set_aspect("equal"); a.set_xlim(2.75, 3.85); a.set_ylim(1.95, 3.05); a.grid(alpha=0.3); a.set_xlabel("x [m]"); a.set_ylabel("y [m]")
    a.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False)
    a.set_title(f"({'de'[k]}) 物体の中心を通る水平断面（高さ 1.4 m），{M} 本，試行 1", fontsize=12)
a = ax[5]; JT = lambda t: json.loads((HERE/f"jscan_{NAME}_{t}.json").read_text())["rows"]
for t, lab, c, ls in (("M40_s0", "FEM の観測，SNR 30 dB，重み 10（試行 1〜3）", "#1f4e8c", "-"), ("M40_s1", None, "#1f4e8c", "-"), ("M40_s2", None, "#1f4e8c", "-"),
                      ("M40_s0_fem_snr80", "FEM の観測，SNR 80 dB，重み 10", "#2e8b57", "-"), ("M40_s0_esm_snr80", "モデル自身の観測，SNR 80 dB，重み 10", "#d62728", "--"),
                      ("M40_s0_os0.035-0.025-0.15_esm_snr80_w1", "モデル自身の観測，SNR 80 dB，重み 1", "#e8743b", "--"), ("M40_s0_os0.035-0.025-0.15_esm_snr80_w100", "モデル自身の観測，SNR 80 dB，重み 100", "#7b4fa0", "--")):
    R = [r for r in JT(t) if 0.89 < r["scale"] < 1.04]; x = np.array([r["scale"] for r in R]); y = np.array([r["J"] for r in R]); a.plot(x, y - y.min(), ls, marker="o", ms=4, color=c, label=lab)
a.axvline(1.0, color="k", lw=1); a.set_ylim(-3, 60); a.set_xlabel("物体の寸法の倍率（壁・β・形は真値，3 辺を同じ倍率で拡大縮小）"); a.set_ylabel("目的関数 − その最小値")
a.grid(alpha=0.3); a.legend(fontsize=8.5, loc="upper right"); a.set_title("(f) 真の形を拡大縮小したときの目的関数（マイク 40 本）", fontsize=12)
fig.tight_layout(h_pad=3); fig.savefig(HERE/"fig_shape3d.png", dpi=110); print("saved fig_shape3d.png")

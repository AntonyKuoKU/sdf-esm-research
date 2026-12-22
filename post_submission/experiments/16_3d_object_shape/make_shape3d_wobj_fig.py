# Rerun with a separate boundary weight for the object (walls 10, object 1) against the main runs (10 for both).
# ident_shape3d_<name>_{nn,sh,shape}_M{40,10}_s*{,_wobj1}.json (+ _surface.npz) -> fig_shape3d_wobj.png, stdout (numbers quoted in README.md)
# (a) surface error, (b) volume error, (c) reconstruction near the object: weight 10 -> object weight 1, per trial;
# (d) horizontal section of the "true form" model (centre and side lengths only) with 10 microphones, (e) neural residual with 40 microphones.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; NAME = "rb3.3-2.5-1.4_0.8x0.6x0.5r0.1z20"
LAB = {"nn": "神経残差", "sh": "球面調和関数", "shape": "正しい形"}; COL = {"nn": "#1f4e8c", "sh": "#2e8b57", "shape": "#7b4fa0"}
def load(m, M, s, t=""):
    f = HERE/f"ident_shape3d_{NAME}_{m}_M{M}_s{s}{t}.json"; return json.loads(f.read_text()) if f.exists() else None
RUNS = [(m, M, s) for m in LAB for M in (40, 10) for s in range(3) if load(m, M, s, "_wobj1")]
near = lambda r: float(np.mean(r["recon_dB"]["est"]["near"]))

print("モデル マイク 試行 | 表面誤差 RMS mm（最大）：重み 10 → 物体 1 | 体積 % | 重心 mm | 壁 RMS mm | β の誤差 | 再構成 物体の近く dB | 全体 dB | 目的関数：推定値 − 真のモデル（物体 1）")
for m, M, s in RUNS:
    a, b = load(m, M, s), load(m, M, s, "_wobj1")
    print(f" {LAB[m]:8s} M{M:2d} {s + 1} | {a['surf_rms_mm']:5.1f} ({a['surf_max_mm']:3.0f}) → {b['surf_rms_mm']:5.1f} ({b['surf_max_mm']:3.0f}) | {a['vol_err_pct']:+5.1f} → {b['vol_err_pct']:+5.1f} | "
          f"{a['centroid_err_mm']:4.0f} → {b['centroid_err_mm']:4.0f} | {a['wall_rms_mm']:.1f} → {b['wall_rms_mm']:.1f} | {a['beta_err']:.3f} → {b['beta_err']:.3f} | {near(a):.1f} → {near(b):.1f} | "
          f"{np.mean(a['recon_dB']['est']['all']):.1f} → {np.mean(b['recon_dB']['est']['all']):.1f} | {b['J_est'] - b['J_true']:+.0f}")
for M in (40, 10):
    r = [load("nn", M, s, "_wobj1") for s in range(3)]
    print(f" 参考 M{M}（物体 1）：真のモデルの再構成 物体の近く {np.round([np.mean(x['recon_dB']['true']['near']) for x in r], 1)} dB")

fig = plt.figure(figsize=(21, 12)); gs = fig.add_gridspec(2, 6)
ax = [fig.add_subplot(gs[0, 2*j:2*j + 2]) for j in range(3)] + [fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])]
for j, (key, lab) in enumerate((("surf_rms_mm", "表面の誤差 RMS [mm]"), ("vol_err_pct", "体積の誤差 [%]"), (None, "再構成 NMSE [dB]（物体から 0.5 m 以内）"))):
    a = ax[j]; xt, xl = [], []
    for i, (m, M) in enumerate([(m, M) for m in LAB for M in (40, 10)]):
        ss = [s for s in range(3) if (m, M, s) in RUNS]
        if not ss: continue
        x0 = len(xt); xt.append(x0); xl.append(f"{LAB[m]}\n{M} 本")
        for s in ss:
            a_, b_ = load(m, M, s), load(m, M, s, "_wobj1"); v = [near(a_), near(b_)] if key is None else [a_[key], b_[key]]
            a.plot([x0 - 0.18, x0 + 0.18], v, "-", color=COL[m], alpha=0.7); a.plot(x0 - 0.18, v[0], "o", color=COL[m], mfc="none", mew=1.5, ms=7); a.plot(x0 + 0.18, v[1], "o", color=COL[m], ms=7)
    if j == 1: a.axhline(0, color="k", lw=0.8)
    a.set_xticks(xt); a.set_xticklabels(xl, fontsize=9.5); a.set_ylabel(lab); a.grid(alpha=0.3, axis="y")
    a.plot([], [], "o", color="k", mfc="none", label="重み 10（壁・物体とも）"); a.plot([], [], "o", color="k", label="壁 10，物体 1"); a.legend(fontsize=9)
    a.set_title(f"({'abc'[j]}) {lab.split(' [')[0].split('（')[0]}：左 ＝ 重み 10，右 ＝ 物体の重み 1", fontsize=12)
for k, (m, M) in enumerate((("shape", 10), ("nn", 40))):
    a = ax[3 + k]
    for t, ls, lab in (("", "--", "重み 10"), ("_wobj1", "-", "壁 10，物体 1")):
        z = np.load(HERE/f"ident_shape3d_{NAME}_{m}_M{M}_s0{t}_surface.npz"); U = z["U"]; sel = np.abs(U[:, 2]) < 0.06; o = np.argsort(np.arctan2(U[sel, 1], U[sel, 0]))
        P = np.asarray(z["c_est"])[None, :2] + (z["rho_est"][sel][:, None]*U[sel][:, :2])[o]; P = np.vstack([P, P[:1]]); a.plot(P[:, 0], P[:, 1], ls, color=COL[m], lw=1.8, label=f"{LAB[m]}，{lab}")
        if t == "":
            Q = np.asarray(z["c_true"])[None, :2] + (z["rho_true"][sel][:, None]*U[sel][:, :2])[o]; Q = np.vstack([Q, Q[:1]]); a.plot(Q[:, 0], Q[:, 1], "k-", lw=2.6, label="真の形")
    a.set_aspect("equal"); a.set_xlim(2.75, 3.85); a.set_ylim(1.95, 3.05); a.grid(alpha=0.3); a.set_xlabel("x [m]"); a.set_ylabel("y [m]"); a.legend(fontsize=9.5, loc="upper left")
    a.set_title(f"({'de'[k]}) 水平断面（高さ 1.4 m），{LAB[m]}，{M} 本，試行 1", fontsize=12)
fig.tight_layout(h_pad=3); fig.savefig(HERE/"fig_shape3d_wobj.png", dpi=110); print("saved fig_shape3d_wobj.png")

# What a wrong sound speed in the model does to the identification of the shoebox (boundary weight 10).
# ident_box3d_M{40,10}_s*_f500_w10{,_c-0.01,_c0.003,_c0.01,_c0.02}.json -> fig_box3d_cbias.png, stdout (numbers quoted in README.md)
# (a) wall error vs the relative error of the sound speed;  (b) change of the room size per axis against a pure scaling eps * L;
# (c) reconstruction NMSE at unobserved points (mean of 100-500 Hz) with the identified model and with the true walls and admittances.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; RUNS = [(40, 0), (10, 0), (10, 1), (10, 2)]; EPS = [-0.01, 0.0, 0.003, 0.01, 0.02]; L = np.array([5.0, 4.0, 3.0])
def tag(e): return "" if e == 0 else f"_c{e:g}"
def load(M, s, e): return json.loads((HERE/f"ident_box3d_M{M}_s{s}_f500_w10{tag(e)}.json").read_text())
def size_err(r): w = np.array(r["wall_err_mm"]); return w[3:] - w[:3]          # [mm] length change along x, y, z (far wall minus near wall)

print("音速の誤差 | マイク 試行 | 壁 RMS mm | 壁ごとの誤差 mm (x0, y0, z0, x5, y4, z3) | 部屋の寸法の変化 mm (x, y, z) と εL に対する比 | β の誤差 | 目的関数 推定値 / 真値 | 再構成 dB（4 周波数の平均）推定値 / 真の壁と β")
for e in EPS:
    for M, s in RUNS:
        r = load(M, s, e); d = size_err(r); ratio = d/(1e3*e*L) if e else np.full(3, np.nan)
        print(f" {100*e:+5.1f} % | M{M:2d} {s + 1} | {r['wall_rms_mm']:5.1f} | {np.round(r['wall_err_mm'], 1)} | {np.round(d, 1)} ({np.round(ratio, 2)}) | {r['beta_err']:.3f} | {r['J_est']:.1f} / {r['J_true']:.1f} | "
              f"{np.mean(r['recon_dB']['est']):.1f} / {np.mean(r['recon_dB']['true']):.1f}")
for e in EPS:
    if e: print(f" ε {100*e:+.1f} %：寸法の変化 / εL の平均 {np.mean([size_err(load(M, s, e))/(1e3*e*L) for M, s in RUNS], 0).round(2)}，壁 RMS の平均 {np.mean([load(M, s, e)['wall_rms_mm'] for M, s in RUNS]):.1f} mm")

fig, ax = plt.subplots(1, 3, figsize=(18, 5.4)); X = [100*e for e in EPS]; ST = {40: ("#1f4e8c", "s"), 10: ("#d62728", "o")}
a = ax[0]
for M, s in RUNS:
    c, m = ST[M]; a.plot(X, [load(M, s, e)["wall_rms_mm"] for e in EPS], m + "-", color=c, mfc="none", mew=1.6, ms=7, alpha=0.9, label=f"マイク {M} 本" + (f"（試行 {s + 1}）" if M == 10 else ""))
a.set_xlabel("モデルの音速の誤差 ε [%]（1 % ≈ 3.4 m/s ≈ 気温 5.7 °C）"); a.set_ylabel("壁の位置誤差 RMS [mm]"); a.grid(alpha=0.3); a.legend(fontsize=9); a.set_xticks(X)
a.set_title("(a) 壁の位置誤差", fontsize=12)
a = ax[1]; AX = [("x（5 m）", "#1f4e8c"), ("y（4 m）", "#2e8b57"), ("z（3 m）", "#d62728")]; ee = np.linspace(-0.012, 0.022, 2)
for j, (lab, c) in enumerate(AX):
    a.plot(100*ee, 1e3*ee*L[j], "--", color=c, lw=1, label=f"{lab} 方向：寸法を (1 + ε) 倍した場合")
    for M, s in RUNS: a.plot(X, [size_err(load(M, s, e))[j] for e in EPS], "s" if M == 40 else "o", color=c, mfc="none", mew=1.4, ms=6, label=f"{lab} 方向：同定した寸法の変化" if (M, s) == (40, 0) else None)
a.axhline(0, color="0.5", lw=0.8); a.set_xlabel("モデルの音速の誤差 ε [%]"); a.set_ylabel("同定した部屋の寸法 − 真の寸法 [mm]"); a.grid(alpha=0.3); a.legend(fontsize=8.5, loc="upper left"); a.set_xticks(X)
a.set_title("(b) 部屋の寸法の変化（□ 40 本，○ 10 本）", fontsize=12)
a = ax[2]
for M, s in RUNS:
    c, m = ST[M]
    a.plot(X, [np.mean(load(M, s, e)["recon_dB"]["est"]) for e in EPS], m + "-", color=c, mfc="none", mew=1.6, ms=7, label=("同定したモデル" if s == 0 else None) and f"同定したモデル，{M} 本")
    a.plot(X, [np.mean(load(M, s, e)["recon_dB"]["true"]) for e in EPS], m + ":", color=c, alpha=0.6, ms=5, label=f"真の壁と β（音速だけ誤り），{M} 本" if s == 0 else None)
a.set_xlabel("モデルの音速の誤差 ε [%]"); a.set_ylabel("再構成 NMSE [dB]（100〜500 Hz の 4 周波数の平均）"); a.grid(alpha=0.3); a.legend(fontsize=9); a.set_xticks(X)
a.set_title("(c) 未観測点での音場の再構成", fontsize=12)
fig.tight_layout(); fig.savefig(HERE/"fig_box3d_cbias.png", dpi=130); print("saved fig_box3d_cbias.png")

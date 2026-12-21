# How far the start of the sphere may be from the truth (sphere radius 0.4 m).  The direction of the offset is fixed per trial, only its length changes.
# ident_obj3d_c3.3-2.5-1.4R0.4_obj_M{40,10}_s{0,1,2}{_os0.1,,_os0.3,_os0.5,_os0.7}.json -> fig_obj3d_offset.png, stdout (numbers quoted in README.md)
# (a) error of the centre;  (b) wall error;  (c) objective at the estimate minus objective at the truth (a failure shows as a large positive value).
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; OFF = [0.1, 0.2, 0.3, 0.5, 0.7]; RUNS = [(40, s) for s in range(3)] + [(10, s) for s in range(3)]; NAME = "c3.3-2.5-1.4R0.4"
def load(M, s, o):
    r = json.loads((HERE/f"ident_obj3d_{NAME}_obj_M{M}_s{s}{'' if o == 0.2 else f'_os{o:g}'}.json").read_text())
    mics = np.array(r["mics"]); c0 = np.array(r["obj0"][:3]); r["mic_gap"] = float(np.linalg.norm(mics - c0, axis=1).min() - r["obj0"][3])   # < 0: a microphone lies inside the start sphere
    r["ok"] = r["obj_centre_err_mm"] < 100; return r

print("マイク 試行 | 開始の中心のずれ cm | 開始の球面から最も近いマイクまで m | 壁 RMS mm | β の誤差 | 中心の誤差 mm | 半径の誤差 mm | 目的関数 推定値 / 真値 | 再構成 dB（4 周波数の平均）")
for M, s in RUNS:
    for o in OFF:
        r = load(M, s, o)
        print(f" M{M:2d} {s + 1} | {100*o:3.0f} | {r['mic_gap']:+.2f} | {r['wall_rms_mm']:5.1f} | {r['beta_err']:.3f} | {r['obj_centre_err_mm']:7.1f} | {r['obj_radius_err_mm']:+7.1f} | "
              f"{r['J_est']:.1f} / {r['J_true']:.1f} | {np.mean(r['recon_dB']['est']['all']):.1f}" + ("" if r["ok"] else "  ← 失敗"))
for o in OFF: print(f" ずれ {100*o:.0f} cm：成功 {sum(load(M, s, o)['ok'] for M, s in RUNS)} / {len(RUNS)}")

fig, ax = plt.subplots(1, 3, figsize=(18, 5.4)); X = [100*o for o in OFF]; COL = {(40, 0): "#1f4e8c", (40, 1): "#4f7fc0", (40, 2): "#8fb0e0", (10, 0): "#d62728", (10, 1): "#e8743b", (10, 2): "#f0b050"}
for j, (key, lab) in enumerate((("obj_centre_err_mm", "球の中心の誤差 [mm]"), ("wall_rms_mm", "壁の位置誤差 RMS [mm]"), (None, "目的関数：同定した解 − 真のモデル"))):
    a = ax[j]
    for M, s in RUNS:
        R = [load(M, s, o) for o in OFF]; y = [r[key] if key else r["J_est"] - r["J_true"] for r in R]; c = COL[(M, s)]
        a.plot(X, y, "-", color=c, lw=1.3, alpha=0.8, label=f"マイク {M} 本，試行 {s + 1}")
        for x, v, r in zip(X, y, R): a.plot(x, v, ("s" if M == 40 else "o") if r["ok"] else "X", color=c, ms=7 if r["ok"] else 10, mfc="none" if r["mic_gap"] < 0 else c, mew=1.6)
    if key: a.set_yscale("log")
    if j == 0: a.axhline(400, color="0.4", ls="--", lw=1); a.text(11, 430, "球の半径 400 mm", fontsize=9, color="0.3")
    if j == 2: a.axhline(0, color="0.4", lw=0.8)
    a.set_xticks(X); a.set_xlabel("開始の球の中心のずれ [cm]（方向は試行ごとに固定）"); a.set_ylabel(lab); a.grid(alpha=0.3, which="both")
    a.set_title(("(a) 球の中心の誤差（× ＝ 失敗，白抜き ＝ 開始の球がマイクを含む）", "(b) 壁の位置誤差", "(c) 目的関数の差（同定した解 − 真のモデル；正 ＝ 局所解）")[j], fontsize=11.5)
ax[2].legend(fontsize=9, loc="center left")
fig.tight_layout(); fig.savefig(HERE/"fig_obj3d_offset.png", dpi=130); print("saved fig_obj3d_offset.png")

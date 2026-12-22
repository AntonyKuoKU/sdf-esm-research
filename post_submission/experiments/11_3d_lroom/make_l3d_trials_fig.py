# Is the positive error of the notch wall y = 3 a bias?  All weight-10 runs: microphones 10 x 10 trials, 20 x 3, 40 x 3 (12/20 and 12/22).
# ident_l3d_M{10,20,40}_s*_w4_bc10.json, ../14_3d_crb/crb_3d_l.json -> fig_l3d_trials.png, stdout (numbers quoted in README.md)
# (a) error of each wall for every trial, mean +- standard error;  (b) error of the two notch walls (y = 3, x = 2) per number of microphones,
# with the Cramer-Rao standard deviation of that wall (trials 1-3, where the bound was computed).
import json, math
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; X = HERE.parent; MS = (10, 20, 40); COL = {10: "#d62728", 20: "#2e8b57", 40: "#1f4e8c"}
WALL = ["x = 0", "y = 0", "x = 4", "y = 6", "x = 2\n（凹部）", "y = 3\n（凹部）", "床", "天井"]; KEY = ["x0", "y0", "x1", "y1", "cx", "cy", "z0", "z1"]
R = {(M, s): json.loads(f.read_text()) for M in MS for s in range(10) if (f := HERE/f"ident_l3d_M{M}_s{s}_w4_bc10.json").exists()}
C = json.loads((X/"14_3d_crb/crb_3d_l.json").read_text())
def crb(M, s): return [r for r in C["rows"] if r["fset"] == C["freqs"] and r["variant"] == "all" and r["M"] == M and r["seed"] == s][0]
def sign_p(k, n): return sum(math.comb(n, i) for i in range(k, n + 1))/2**n        # one-sided sign test P(at least k of n positive)

E = {k: np.array(r["wall_err_mm"]) for k, r in R.items()}
print("マイク 試行 | 壁ごとの誤差 mm (x0, y0, x1, y1, 凹部 x = 2, 凹部 y = 3, 床, 天井) | 壁 RMS mm | 凹稜の位置の誤差 mm | β の誤差 | 再構成 dB（4 周波数の平均）| 真のモデル dB")
for (M, s), r in sorted(R.items()):
    print(f" M{M:2d} {s + 1:2d} | {np.round(E[(M, s)], 1)} | {r['wall_rms_mm']:.1f} | {r['edge_err_mm']:.1f} | {r['beta_err']:.3f} | {np.mean(r['recon_dB']['est']['inner']):.1f} | {np.mean(r['recon_dB']['true']['inner']):.1f}")
for name, sel in (("10 本", [k for k in R if k[0] == 10]), ("20・40 本", [k for k in R if k[0] >= 20]), ("10 本以上すべて", list(R))):
    A = np.array([E[k] for k in sel]); n = len(A)
    print(f" {name}（{n} 試行）：平均 {np.round(A.mean(0), 1)}，標準誤差 {np.round(A.std(0, ddof=1)/math.sqrt(n), 1)}，標準偏差 {np.round(A.std(0, ddof=1), 1)}，正の回数 {(A > 0).sum(0)}；"
          f"y = 3 が正 {(A[:, 5] > 0).sum()}/{n}（片側符号検定 p = {sign_p(int((A[:, 5] > 0).sum()), n):.3f}），x = 2 が正 {(A[:, 4] > 0).sum()}/{n}（p = {sign_p(int((A[:, 4] > 0).sum()), n):.3f}）")
for M in MS: print(f" 下限（標準偏差，試行 1〜3）M{M}：y = 3 {np.round([1e3*crb(M, s)['std']['cy'] for s in range(3)], 1)} mm，x = 2 {np.round([1e3*crb(M, s)['std']['cx'] for s in range(3)], 1)} mm")

fig, ax = plt.subplots(1, 2, figsize=(17, 5.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
a = ax[0]; x = np.arange(8); A = np.array([E[k] for k in R]); rng = np.random.default_rng(0)
for k in R: a.plot(x + rng.uniform(-0.18, 0.18, 8)*0 + (MS.index(k[0]) - 1)*0.2, E[k], "o", color=COL[k[0]], ms=5, alpha=0.75, mfc="none", mew=1.3)
for M in MS: a.plot([], [], "o", color=COL[M], mfc="none", mew=1.3, label=f"マイク {M} 本（{sum(1 for k in R if k[0] == M)} 試行）")
a.errorbar(x + 0.38, A.mean(0), yerr=A.std(0, ddof=1)/math.sqrt(len(A)), fmt="D", color="k", ms=6, capsize=4, label=f"全 {len(A)} 試行の平均 ± 標準誤差")
a.axhline(0, color="k", lw=0.8); a.set_xticks(x); a.set_xticklabels(WALL, fontsize=9.5); a.set_ylabel("壁の位置誤差 [mm]（正：座標が大きい側）"); a.grid(alpha=0.3, axis="y"); a.legend(fontsize=9, loc="lower left")
a.set_title("(a) 壁ごとの誤差（重み 10，全試行）", fontsize=12)
a = ax[1]
for j, (w, lab, mk) in enumerate(((5, "凹部の壁 y = 3", "o"), (4, "凹部の壁 x = 2", "s"))):
    for i, M in enumerate(MS):
        v = [E[k][w] for k in R if k[0] == M]; xx = i + (j - 0.5)*0.3
        a.plot([xx]*len(v), v, mk, color=COL[M], mfc="none" if j else COL[M], mew=1.3, ms=6, alpha=0.8)
        a.errorbar(xx + 0.08, np.mean(v), yerr=np.std(v, ddof=1)/math.sqrt(len(v)), fmt="_", color="k", ms=14, capsize=3)
        sd = np.mean([1e3*crb(M, s)["std"]["cy" if w == 5 else "cx"] for s in range(3)]); a.plot([xx - 0.1, xx + 0.1], [sd, sd], color="0.4", lw=1); a.plot([xx - 0.1, xx + 0.1], [-sd, -sd], color="0.4", lw=1)
a.plot([], [], "o", color="k", label="y = 3（塗り）"); a.plot([], [], "s", color="k", mfc="none", label="x = 2（白抜き）"); a.plot([], [], "-", color="0.4", label="± 下限の標準偏差"); a.plot([], [], "_", color="k", ms=14, label="平均 ± 標準誤差")
a.axhline(0, color="k", lw=0.8); a.set_xticks(range(3)); a.set_xticklabels([f"{M} 本" for M in MS]); a.set_ylabel("壁の位置誤差 [mm]（正：取り除いた部分の側）"); a.grid(alpha=0.3, axis="y"); a.legend(fontsize=9, loc="lower right")
a.set_title("(b) 凹部の 2 面の誤差とマイクの本数", fontsize=12)
fig.tight_layout(); fig.savefig(HERE/"fig_l3d_trials.png", dpi=130); print("saved fig_l3d_trials.png")

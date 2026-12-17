# Figure for the 3-D feasibility benchmark: time of one identification step (assembly + QR least squares + gradient) vs frequency,
# Mac CPU vs lab GPU (A100 80 GB), two sampling densities.  bench_cpu.json, bench_cuda_a100.json -> fig_bench_3d.png
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
RUNS = [("bench_cpu.json", "CPU（Apple M4，4 スレッド）", "#2b6cb0"), ("bench_cuda_a100.json", "GPU（A100 80 GB）", "#c05621")]
DENS = [("coarse", "粗い標本化（波源 λ/6，選点 λ/8）", "-", "o"), ("fine", "2 次元の同定と同じ標本化（λ/12，λ/15）", "--", "s")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2))
for fn, lab, col in RUNS:
    R = json.loads((HERE/fn).read_text())["rows"]
    for dn, dl, ls, mk in DENS:
        rr = [r for r in R if r["dens"] == dn and "t_step" in r]
        t = [r["t_assemble"] + r["t_solve_qr"] + (r["t_grad"] if not (fn.startswith("bench_cuda") and r is rr[0] and dn == "coarse") else 0.01) for r in rr]   # first CUDA backward includes warm-up
        a1.plot([r["f"] for r in rr], t, ls, marker=mk, color=col, label=f"{lab}，{dl}"); a2.plot([r["Ns"] for r in rr], t, ls, marker=mk, color=col)
        print(fn, dn, [(int(r["f"]), r["Ns"], r["Nc"], round(x, 2), round(r.get("peak_gb", 0), 1)) for r, x in zip(rr, t)])
a1.set_yscale("log"); a1.set_xlabel("周波数 [Hz]"); a1.set_ylabel("1 反復・1 周波数あたりの時間 [s]"); a1.grid(alpha=0.3, which="both"); a1.legend(fontsize=8.5, loc="lower right")
a1.set_title("1 反復の計算時間（行列の組み立て ＋ 最小二乗 ＋ 勾配）", fontsize=11.5)
a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlabel("等価音源の数 N_s"); a2.set_ylabel("1 反復・1 周波数あたりの時間 [s]"); a2.grid(alpha=0.3, which="both")
a2.set_title("同じ結果を未知数の数で整理", fontsize=11.5)
fig.suptitle("3 次元（直方体の部屋 5 × 4 × 3 m，壁 6 面の位置と β を未知とするモデル）での等価音源法の計算時間", fontsize=12.5)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(HERE/"fig_bench_3d.png", dpi=110); print("saved fig_bench_3d.png")

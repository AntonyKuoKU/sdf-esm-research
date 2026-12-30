# Figure and table: an externally measured shape used as is versus the shape refined with the microphones, in 3-D (queue_ext_geom.sh,
# run_ext_geom3d.py).  ext_geom3d.json (flat walls), ext_geom3d_wob10s0.json (true walls with a +-1 cm wobble) -> fig_ext_geom3d.png, stdout
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
H = Path(__file__).resolve().parent; EPS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1]; X0 = 0.3      # eps = 0 is drawn at 0.3 mm on the log axis
TRUTHS = [(t, lab) for t, lab in (("", "真の壁は平ら"), ("_wob10s0", "真の壁に ±1 cm の起伏")) if (H/f"ext_geom3d{t}.json").exists()]
STY = dict(asis_guess=("外部形状をそのまま（アドミタンスは既定値 0.03）", "tab:gray", "s", "--"), asis_true=("外部形状をそのまま（アドミタンスは真値）", "tab:olive", "v", ":"),
           fix=("外部形状を固定し，アドミタンスだけマイクで推定", "tab:blue", "o", "-"), ref=("壁もアドミタンスもマイクで推定（提案法，外部形状は初期値）", "tab:red", "D", "-"))
fig, axs = plt.subplots(len(TRUTHS), 2, figsize=(13.5, 5.0*len(TRUTHS)), sharey=True, squeeze=False)
for i, (t, tlab) in enumerate(TRUTHS):
    rows = json.loads((H/f"ext_geom3d{t}.json").read_text())["rows"]
    for j, M in enumerate((10, 40)):
        ax = axs[i, j]; R = [r for r in rows if r["M"] == M]; print(f"\n== {tlab}，マイク {M} 本（100・200・300・500 Hz の平均 dB / 500 Hz dB / 壁 RMS mm / |Δβ| の平均；試行数）")
        for e in EPS:
            line = []
            for k in STY:
                v = [r for r in R if r["model"] == k and np.isclose(r["eps"], e)]
                line.append(f"{k} {np.mean([np.mean(r['nmse']) for r in v]):6.1f} /{np.mean([r['nmse'][-1] for r in v]):6.1f} /{np.mean([r['wall_rms_mm'] for r in v]):5.1f} /{np.mean([r['dbeta_mean'] for r in v]):.3f}; {len(v)}" if v else f"{k} —")
            ext = [r["ext_rms_mm"] for r in R if np.isclose(r["eps"], e)]; print(f"  ε {1e3*e:5.0f} mm (RMS {np.mean(ext):5.1f}) | " + " | ".join(line))
        for k, (lab, col, mk, ls) in STY.items():
            v = [r for r in R if r["model"] == k]
            if not v: continue
            ax.plot([X0 if r["eps"] == 0 else r["ext_rms_mm"] for r in v], [np.mean(r["nmse"]) for r in v], mk, color=col, ms=4, alpha=0.35, mec="none")
            es = [e for e in EPS if any(np.isclose(r["eps"], e) for r in v)]
            ax.plot([X0 if e == 0 else np.mean([r["ext_rms_mm"] for r in v if np.isclose(r["eps"], e)]) for e in es], [np.mean([np.mean(r["nmse"]) for r in v if np.isclose(r["eps"], e)]) for e in es], mk + ls, color=col, ms=7, lw=1.8, label=lab)
        ax.set_xscale("log"); ax.set_xlim(0.2, 130); ax.set_xticks([X0, 1, 3, 10, 30, 100]); ax.set_xticklabels(["0", "1", "3", "10", "30", "100"]); ax.minorticks_off(); ax.grid(alpha=0.3)
        ax.set_title(f"{tlab}，マイク {M} 本", fontsize=11)
        if i == len(TRUTHS) - 1: ax.set_xlabel("外部から与えた壁位置の誤差（6 面の RMS）[mm]")
        if j == 0: ax.set_ylabel("音場再構成の誤差 NMSE [dB]\n（100・200・300・500 Hz の平均）")
axs[0, 0].legend(fontsize=8.5, loc="upper left")
fig.suptitle("外部で測った形状をそのまま使う場合と，マイクで修正する場合の再構成誤差（3 次元，直方体 5 × 4 × 3 m，薄い点は各試行）", fontsize=11)
fig.tight_layout(); fig.savefig(H/"fig_ext_geom3d.png", dpi=150); print("\nsaved fig_ext_geom3d.png")

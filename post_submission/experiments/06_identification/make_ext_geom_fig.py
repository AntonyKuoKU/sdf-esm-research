# Figure and table for 5-3 (d): an externally measured shape used as is versus the shape refined with the microphones (queue_ext_geom.sh).
# Run: python experiments/06_identification/make_ext_geom_fig.py
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; D = HERE/"5-3d_likelihood"; TH = np.array([0, 0, 5, 4], float)
EPS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1]; X0 = 0.3   # eps = 0 is drawn at 0.3 mm on the log axis
load = lambda name: json.loads((D/name).read_text())["runs"] if (D/name).exists() else []
mean6 = lambda v: float(np.mean(v)) if v is not None and None not in v else np.nan
rms0 = lambda r: float(1e3*np.sqrt(np.mean((np.array(r["theta0"]) - TH)**2)))

def collect(M):
    """per method: list of (eps, external wall error rms [mm], final wall error rms [mm], reconstruction 6-frequency mean [dB], 1 kHz [dB])"""
    out = {k: [] for k in ("guess", "rigid", "true", "fix", "ref")}; exact = {}
    for r in load(f"ext_geom_asis_M{M}.json"):
        exact[r["seed"]] = (mean6(r["exact_dB"]), r["exact_dB"][-1])
        for k in ("guess", "rigid", "true"): out[k].append((r["eps"], r["wall_rms_mm"], r["wall_rms_mm"], mean6(r["recon_dB"][k]), r["recon_dB"][k][-1]))
    for e in EPS:
        for k in ("fix", "ref"):
            for r in load(f"ident_lik_ext_{k}_e{e:g}_M{M}.json"):
                out[k].append((e, rms0(r), r["wall_rms_mm"], mean6(r["recon_dB"]["est"]), r["recon_dB"]["est"][-1] if r["recon_dB"]["est"][-1] is not None else np.nan))
    for name, e in ((f"ident_lik_start_P1_e0.1_M{M}.json", 0.1),):          # +-10 cm: the runs of queue_start_err.sh (one more 100 Hz stage in front)
        for r in load(name): out["ref"].append((e, rms0(r), r["wall_rms_mm"], mean6(r["recon_dB"]["est"]), r["recon_dB"]["est"][-1]))
    return {k: np.array(v, float).reshape(-1, 5) for k, v in out.items()}, exact

STY = dict(guess=("外部形状をそのまま（アドミタンスは既定値 0.03）", "tab:gray", "s", "--"), true=("外部形状をそのまま（アドミタンスは真値）", "tab:olive", "v", ":"),
           fix=("外部形状を固定し，アドミタンスだけマイクで推定", "tab:blue", "o", "-"), ref=("壁もアドミタンスもマイクで推定（提案法，外部形状は初期値）", "tab:red", "D", "-"))
fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
for ax, M in zip(axs, (10, 40)):
    data, exact = collect(M)
    print(f"\n== M = {M}  (trials: " + ", ".join(f"{k} {len(v)}" for k, v in data.items()) + ")")
    print("  eps[mm] | " + " | ".join(f"{k:>24s}" for k in ("guess", "rigid", "true", "fix", "ref")) + "   (6-frequency mean dB / 1 kHz dB / final wall rms mm; n)")
    for e in EPS:
        row = []
        for k in ("guess", "rigid", "true", "fix", "ref"):
            v = data[k][np.isclose(data[k][:, 0], e)] if len(data[k]) else np.zeros((0, 5))
            row.append(f"{np.mean(v[:, 3]):6.1f} /{np.mean(v[:, 4]):6.1f} /{np.mean(v[:, 2]):5.1f}; {len(v)}" if len(v) else " "*24)
        print(f"  {1e3*e:7.0f} | " + " | ".join(f"{s:>24s}" for s in row))
    if exact: print(f"  exact shape (wobble and true admittance): {np.mean([v[0] for v in exact.values()]):.1f} dB (1 kHz {np.mean([v[1] for v in exact.values()]):.1f} dB)")
    for k, (lab, col, mk, ls) in STY.items():
        v = data[k]
        if not len(v): continue
        x = np.where(v[:, 0] == 0, X0, v[:, 1]); ax.plot(x, v[:, 3], mk, color=col, ms=4, alpha=0.35, mec="none")
        xe = [X0 if e == 0 else np.mean(v[np.isclose(v[:, 0], e), 1]) for e in EPS if np.any(np.isclose(v[:, 0], e))]
        ye = [np.mean(v[np.isclose(v[:, 0], e), 3]) for e in EPS if np.any(np.isclose(v[:, 0], e))]
        ax.plot(xe, ye, mk + ls, color=col, ms=7, lw=1.8, label=lab)
    if exact: ax.axhline(np.mean([v[0] for v in exact.values()]), color="k", lw=1.0, ls="-."); ax.text(110, np.mean([v[0] for v in exact.values()]) + 0.6, "正確な形状（起伏込み，真のアドミタンス）", ha="right", fontsize=9)
    ax.set_xscale("log"); ax.set_xlim(0.2, 130); ax.set_xticks([X0, 1, 3, 10, 30, 100]); ax.set_xticklabels(["0", "1", "3", "10", "30", "100"]); ax.minorticks_off()
    ax.set_xlabel("外部から与えた壁位置の誤差（4 壁の RMS）[mm]"); ax.set_title(f"マイク {M} 本"); ax.grid(alpha=0.3)
axs[0].set_ylabel("音場再構成の誤差 NMSE [dB]（100〜1000 Hz の 6 周波数平均）"); axs[0].legend(fontsize=8.5, loc="upper left")
fig.suptitle("外部で測った形状をそのまま使う場合と，マイクで修正する場合の再構成誤差（矩形 5×4 m，壁の起伏 ±1 cm，薄い点は各試行）", fontsize=11)
fig.tight_layout(); fig.savefig(HERE/"fig_ext_geom.png", dpi=150); print("\nsaved fig_ext_geom.png")

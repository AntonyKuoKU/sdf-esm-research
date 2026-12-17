# Figures for the 3-D shoebox experiment.  check_forward_h0.1_cuda.json, ident_box3d_*_f500.json -> fig_box3d.png
# (a) room, source, microphones, start box;  (b) forward check: ESM with the true box vs FEM;  (c) wall error during the identification;
# (d) final error of each wall;  (e) identified beta of each face;  (f) reconstruction NMSE at unobserved points (identified / start / true model).
import json, glob
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
ScalarFormatter = lambda: FuncFormatter(lambda v, _: f"{v:g}")
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; TAG = "_f500"
runs = sorted([json.loads(Path(f).read_text()) for f in glob.glob(str(HERE/f"ident_box3d_M*_s*{TAG}.json"))], key=lambda r: (r["args"]["M"], r["args"]["seed"]))
COL = {10: ["#1f4e8c", "#3b8fd9", "#8cc7f0"], 20: ["#c05621"], 40: ["#2e8b57"]}
FACE = ["x = 0", "x = 5", "y = 0", "y = 4", "床 z = 0", "天井 z = 3"]
SRC = (1.1, 1.4, 1.2)
name = lambda r: f"マイク {r['args']['M']} 本，試行 {r['args']['seed'] + 1}"
col = lambda r: COL[r["args"]["M"]][r["args"]["seed"] % len(COL[r["args"]["M"]])]


def box(a, th, **kw):
    x0, y0, z0, x1, y1, z1 = th
    for z in (z0, z1): a.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [z]*5, **kw); kw.pop("label", None)
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)): a.plot([x, x], [y, y], [z0, z1], **kw)


fig = plt.figure(figsize=(19, 11))
a0 = fig.add_subplot(2, 3, 1, projection="3d"); a1, a2, a3, a4, a5 = [fig.add_subplot(2, 3, i) for i in range(2, 7)]

r0 = runs[0]; mics = np.array(r0["mics"])
box(a0, r0["theta_true"], color="k", lw=1.4, label="真の壁"); box(a0, r0["theta0"], color="#d62728", lw=1.0, ls="--", label="初期値（各壁 5〜10 cm ずれ）")
a0.scatter(*mics.T, color=col(r0), s=28, depthshade=False, label=f"マイク（{len(mics)} 本，試行 1）"); a0.scatter(*SRC, color="#d62728", marker="*", s=160, depthshade=False, label="音源")
a0.set_xlabel("x [m]"); a0.set_ylabel("y [m]"); a0.set_zlabel("z [m]"); a0.set_box_aspect((5, 4, 3)); a0.view_init(22, -58); a0.set_xticks(range(6)); a0.set_yticks(range(5)); a0.set_zticks(range(4))
a0.set_title("(a) 部屋 5 × 4 × 3 m と観測配置", fontsize=12); a0.legend(fontsize=9, loc="upper left", bbox_to_anchor=(-0.12, 1.0))

fw = json.loads((HERE/"check_forward_h0.1_cuda.json").read_text()); lab = {"6:8:0.20": "等価音源 λ/6，選点 λ/8（同定で使用）", "8:10:0.15": "等価音源 λ/8，選点 λ/10", "12:15:0.10": "等価音源 λ/12，選点 λ/15"}
for d, m in zip(lab, "osD"):
    rr = [r for r in fw if r["dens"] == d]; a1.plot([r["f"] for r in rr], [r["nmse_ev"] for r in rr], "-", marker=m, label=lab[d])
rr = [r for r in fw if r["dens"] == "6:8:0.20"]; a1.plot([r["f"] for r in rr], [r["incident_only"] for r in rr], "k:", marker="x", label="壁を無視（直接音のみ）")
a1.set_xticks([100, 200, 300]); a1.set_xlabel("周波数 [Hz]"); a1.set_ylabel("FEM との差 NMSE [dB]"); a1.set_title("(b) 順問題の確認：真の壁と β を与えた ESM と FEM", fontsize=12); a1.legend(fontsize=9, loc="center right"); a1.grid(alpha=0.3)

n_it = r0["args"]["iters_per"]
for r in runs:
    h = r["hist"]; a2.semilogy(np.arange(len(h)), [q["wall_rms_mm"] for q in h], color=col(r), label=name(r))
for i, st in enumerate(r0["stages"]):
    a2.axvline(i*n_it, color="0.6", lw=0.8); a2.text(i*n_it + n_it/2, 1.25, ("100・200 Hz", "＋ 300 Hz", "＋ 500 Hz")[i] if len(r0["stages"]) == 3 else f"〜{st['freqs'][-1]:.0f} Hz", fontsize=10, color="0.3", ha="center")
a2.set_ylim(1, 120); a2.set_yticks([1, 2, 5, 10, 20, 50, 100]); a2.yaxis.set_major_formatter(ScalarFormatter()); a2.minorticks_off()
a2.set_xlabel("反復回数"); a2.set_ylabel("壁 6 面の位置誤差の RMS [mm]"); a2.set_title("(c) 同定の経過（段階ごとに周波数を追加）", fontsize=12); a2.legend(fontsize=9, loc="upper right"); a2.grid(alpha=0.3)

for j, r in enumerate(runs):
    off = 0.14*(j - (len(runs) - 1)/2)
    a3.plot(np.arange(6) + off, np.abs(r["wall_err_mm"]), "o", ms=8, color=col(r), label=name(r))
a3.plot(np.arange(6), 1e3*np.abs(np.array(r0["theta0"]) - np.array(r0["theta_true"])), "x", color="#d62728", ms=8, label="初期値（試行 1）")
a3.set_yscale("log"); a3.set_ylim(0.08, 150); a3.set_yticks([0.1, 1, 10, 100]); a3.yaxis.set_major_formatter(ScalarFormatter())
a3.set_xticks(range(6)); a3.set_xticklabels(FACE); a3.set_ylabel("壁の位置誤差の絶対値 [mm]"); a3.set_title("(d) 同定後の各壁の位置誤差", fontsize=12); a3.grid(alpha=0.3); a3.legend(fontsize=9, ncol=2, loc="lower left")

bt = np.array(r0["beta_true"]); mk = "o^sDvP"
for i in range(6):
    a4.plot(bt[i, 0], bt[i, 1], mk[i], ms=15, mfc="none", mec="k", mew=1.6, label=f"{FACE[i]}（真値）")
    for r in runs: a4.plot(*np.array(r["betas"])[i], mk[i], ms=7, color=col(r))
a4.plot(0.03, 0.0, "x", color="#d62728", ms=10, mew=2, label="初期値（全面共通）")
for r in runs: a4.plot([], [], "o", color=col(r), label=name(r))
a4.axhline(0, color="0.7", lw=0.8); a4.set_xlabel("Re β"); a4.set_ylabel("Im β"); a4.set_title("(e) 面ごとの β（白抜き＝真値，塗り＝同定値，形＝面）", fontsize=12); a4.legend(fontsize=8.5, ncol=2, loc="upper left", markerscale=0.6); a4.grid(alpha=0.3); a4.set_ylim(-0.025, 0.105)

a5.plot(r0["freqs"], r0["recon_dB"]["start"], ":x", color="#d62728", label="初期値の壁と β（試行 1）")
for r in runs: a5.plot(r["freqs"], r["recon_dB"]["est"], "-o", color=col(r), label=f"同定した壁と β，{name(r)}")
a5.plot(r0["freqs"], r0["recon_dB"]["true"], "k--s", label="真の壁と β（試行 1）")
a5.set_xticks(r0["freqs"]); a5.set_xlabel("周波数 [Hz]"); a5.set_ylabel("再構成誤差 NMSE [dB]"); a5.set_title("(f) マイクのない点での音場の再構成誤差", fontsize=12); a5.legend(fontsize=9, loc="center right", bbox_to_anchor=(1.0, 0.63)); a5.grid(alpha=0.3)

fig.suptitle("3 次元の直方体の部屋：壁 6 面の位置と面ごとの β を同定（真値は 3 次元 FEM，SNR 30 dB，壁の数・向きは既知，位置と β は未知）", fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(HERE/"fig_box3d.png", dpi=110); print("saved fig_box3d.png")
print("M | seed | wall rms mm (start) | wall err mm | max beta err | recon est | start | true | min")
for r in runs:
    print(f"{r['args']['M']} | {r['args']['seed']} | {r['wall_rms_mm']:.1f} ({1e3*np.sqrt(np.mean((np.array(r['theta0']) - np.array(r['theta_true']))**2)):.0f}) | {np.round(r['wall_err_mm'], 1)} | {r['beta_err']:.3f} | {np.round(r['recon_dB']['est'], 1)} | {np.round(r['recon_dB']['start'], 1)} | {np.round(r['recon_dB']['true'], 1)} | {r['t_s']/60:.0f}")
    print("     stage walls rms:", [round(s['wall_rms_mm'], 1) for s in r["stages"]], " stage beta err:", [round(s['beta_err'], 3) for s in r["stages"]])

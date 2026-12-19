# Figure for the 3-D L-room experiment: check_forward_l_*.json, ident_l3d_*.json -> fig_l3d.png, and the table quoted in the README.
# (a) room, source, microphones, start;  (b) forward check with / without the edge functions;  (c) wall error during the identification;
# (d) final error of each wall;  (e) identified admittances;  (f) reconstruction NMSE at unobserved points.
import json, glob
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; TAG = "_w4"; fmt = FuncFormatter(lambda v, _: f"{v:g}")
runs = sorted([json.loads(Path(f).read_text()) for f in glob.glob(str(HERE/f"ident_l3d_M*_s*{TAG}.json"))], key=lambda r: (r["args"]["M"], r["args"]["seed"]))
ctrl = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(HERE/"ident_l3d_M*_s*_nowedge.json")))]
COL = {5: ["#8e44ad"], 10: ["#1f4e8c", "#3b8fd9", "#8cc7f0"], 20: ["#c05621"], 40: ["#2e8b57"]}
FACE = ["x = 0", "y = 0", "x = 4", "y = 3\n（凹部）", "x = 2\n（凹部）", "y = 6", "床", "天井"]; WALL = ["x = 0", "y = 0", "x = 4", "y = 6", "x = 2\n（凹部）", "y = 3\n（凹部）", "床 z = 0", "天井 z = 3"]   # theta order x0, y0, x1, y1, cx, cy, z0, z1
SRC = (1.3, 2.1, 1.2)
name = lambda r: f"マイク {r['args']['M']} 本，試行 {r['args']['seed'] + 1}"
col = lambda r: COL[r["args"]["M"]][r["args"]["seed"] % len(COL[r["args"]["M"]])]


def lroom(a, th, **kw):
    x0, y0, x1, y1, cx, cy, z0, z1 = th; P = np.array([[x0, y0], [x1, y0], [x1, cy], [cx, cy], [cx, y1], [x0, y1], [x0, y0]])
    for z in (z0, z1): a.plot(P[:, 0], P[:, 1], [z]*len(P), **kw); kw.pop("label", None)
    for x, y in P[:-1]: a.plot([x, x], [y, y], [z0, z1], **kw)


fig = plt.figure(figsize=(19, 11.5)); a0 = fig.add_subplot(2, 3, 1, projection="3d"); a1, a2, a3, a4, a5 = [fig.add_subplot(2, 3, i) for i in range(2, 7)]
r0 = next(r for r in runs if r["args"]["M"] == 10); mics = np.array(r0["mics"]); th_t = np.array(r0["theta_true"])
lroom(a0, th_t, color="k", lw=1.4, label="真の壁"); lroom(a0, r0["theta0"], color="#d62728", lw=1.0, ls="--", label="初期値（各壁 5〜10 cm ずれ）")
a0.plot([th_t[4]]*2, [th_t[5]]*2, [th_t[6], th_t[7]], color="#2e8b57", lw=3.5, label="凹稜（内角 270°）")
a0.scatter(*mics.T, color=col(r0), s=28, depthshade=False, label=f"マイク（{len(mics)} 本，試行 1）"); a0.scatter(*SRC, color="#d62728", marker="*", s=160, depthshade=False, label="音源")
a0.set_xlabel("x [m]"); a0.set_ylabel("y [m]"); a0.set_zlabel("z [m]"); a0.set_box_aspect((4, 6, 3)); a0.view_init(24, -50); a0.set_xticks(range(5)); a0.set_yticks(range(7)); a0.set_zticks(range(4))
a0.set_title("(a) L 形の部屋（4 × 6 × 3 m から 2 × 3 m を除く）と観測配置", fontsize=12); a0.legend(fontsize=9, loc="upper left", bbox_to_anchor=(-0.15, 1.0))

fw = [r for fn in sorted(HERE.glob("check_forward_l_final*.json")) for r in json.loads(fn.read_text())]
for wedge, lab, st in ((None, "等価音源のみ", dict(color="#d62728", marker="x", ls=":")), ([2, 1.5], "＋ 稜の特異関数（ν = 2/3, 4/3）", dict(color="#3b8fd9", marker="s", ls="-")),
                       ([4, 1.5], "＋ 稜の特異関数（ν = 2/3 〜 10/3，同定で使用）", dict(color="#1f4e8c", marker="o", ls="-"))):
    rr = sorted([r for r in fw if r["wedge"] == wedge and r["dens"] == "6:8:0.20"], key=lambda r: r["f"])
    if rr: a1.plot([r["f"] for r in rr], [r["nmse_ev"] for r in rr], label=lab, **st); print("forward", lab, [(r["f"], round(r["nmse_ev"], 1)) for r in rr])
rr = sorted([r for r in fw if r["wedge"] is None and r["dens"] == "6:8:0.20"], key=lambda r: r["f"]); a1.plot([r["f"] for r in rr], [r["incident_only"] for r in rr], "k:", marker="+", label="壁を無視（直接音のみ）")
a1.set_xticks(sorted({r["f"] for r in fw})); a1.set_xlabel("周波数 [Hz]"); a1.set_ylabel("FEM との差 NMSE [dB]"); a1.set_title("(b) 順問題の確認：真の壁と β を与えた ESM と FEM", fontsize=12); a1.legend(fontsize=9, loc="center right"); a1.grid(alpha=0.3)

n_it = r0["args"]["iters_per"]
for r in runs: a2.semilogy(np.arange(len(r["hist"])), [q["wall_rms_mm"] for q in r["hist"]], color=col(r), label=name(r))
for r in ctrl: a2.semilogy(np.arange(len(r["hist"])), [q["wall_rms_mm"] for q in r["hist"]], color="#d62728", ls=":", lw=1.6, label=f"特異関数なし（{name(r)}，300 Hz まで）")
for i, st in enumerate(r0["stages"]): a2.axvline(i*n_it, color="0.6", lw=0.8); a2.text(i*n_it + n_it/2, 380, ("100・200 Hz", "＋ 300 Hz", "＋ 500 Hz")[i] if len(r0["stages"]) == 3 else f"〜{st['freqs'][-1]:.0f} Hz", fontsize=10, color="0.3", ha="center")
a2.set_ylim(0.25, 600); a2.set_yticks([1, 2, 5, 10, 20, 50, 100, 200, 500]); a2.yaxis.set_major_formatter(fmt); a2.minorticks_off()
a2.set_xlabel("反復回数"); a2.set_ylabel("壁 8 面の位置誤差の RMS [mm]"); a2.set_title("(c) 同定の経過（段階ごとに周波数を追加）", fontsize=12); a2.legend(fontsize=9, loc="lower center", ncol=2); a2.grid(alpha=0.3)

for j, r in enumerate(runs): a3.plot(np.arange(8) + 0.13*(j - (len(runs) - 1)/2), np.abs(r["wall_err_mm"]), "o", ms=8, color=col(r), label=name(r))
a3.plot(np.arange(8), 1e3*np.abs(np.array(r0["theta0"]) - th_t), "x", color="#d62728", ms=8, label="初期値（試行 1）")
a3.set_yscale("log"); a3.set_ylim(0.012, 150); a3.set_yticks([0.1, 1, 10, 100]); a3.yaxis.set_major_formatter(fmt); a3.axvspan(3.5, 5.5, color="#2e8b57", alpha=0.10, lw=0)
a3.set_xticks(range(8)); a3.set_xticklabels(WALL, fontsize=9); a3.set_ylabel("壁の位置誤差の絶対値 [mm]"); a3.set_title("(d) 同定後の各壁の位置誤差", fontsize=12); a3.grid(alpha=0.3); a3.legend(fontsize=9, ncol=2, loc="lower left")

bt = np.array(r0["beta_true"]); mk = "o^sDvP*X"
for i in range(8):
    a4.plot(bt[i, 0], bt[i, 1], mk[i], ms=15, mfc="none", mec="k", mew=1.6, label=FACE[i].replace("\n", "") + "（真値）")
    for r in runs: a4.plot(*np.array(r["betas"])[i], mk[i], ms=7, color=col(r))
a4.plot(0.03, 0.0, "x", color="#d62728", ms=10, mew=2, label="初期値（全面共通）")
a4.axhline(0, color="0.7", lw=0.8); a4.set_xlabel("Re β"); a4.set_ylabel("Im β"); a4.set_title("(e) 面ごとの β（白抜き＝真値，塗り＝同定値，形＝面）", fontsize=12); a4.legend(fontsize=8.5, ncol=2, loc="upper left", markerscale=0.6); a4.grid(alpha=0.3)

a5.plot(r0["freqs"], r0["recon_dB"]["start"]["inner"], ":x", color="#d62728", label="初期値の壁と β（試行 1）")
for r in runs: a5.plot(r["freqs"], r["recon_dB"]["est"]["inner"], "-o", color=col(r), label=f"同定した壁と β，{name(r)}")
a5.plot(r0["freqs"], r0["recon_dB"]["true"]["inner"], "k--s", label="真の壁と β（試行 1）")
a5.set_xticks(r0["freqs"]); a5.set_xlabel("周波数 [Hz]"); a5.set_ylabel("再構成誤差 NMSE [dB]"); a5.set_title("(f) マイクのない点での音場の再構成誤差", fontsize=12); a5.set_ylim(-70, 0); a5.set_yticks(range(-50, 1, 10)); a5.legend(fontsize=9, loc="lower center", ncol=2); a5.grid(alpha=0.3)
fig.suptitle("3 次元の L 形の部屋：壁 8 面の位置（凹稜の位置を含む）と面ごとの β を同定（真値は 3 次元 FEM，SNR 30 dB，壁の数・向きは既知，位置と β は未知）", fontsize=13.5)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(HERE/"fig_l3d.png", dpi=110); print("saved fig_l3d.png")
for r in runs + ctrl:
    print(f"M {r['args']['M']} seed {r['args']['seed']} wedge {r['args']['wedge']}: walls rms {r['wall_rms_mm']:.1f} mm (start {1e3*np.sqrt(np.mean((np.array(r['theta0']) - th_t)**2)):.0f}), stages {[round(s['wall_rms_mm'], 1) for s in r['stages']]}, "
          f"edge {r['edge_err_mm']:.1f} mm, walls {np.round(r['wall_err_mm'], 1)}, max |beta err| {r['beta_err']:.3f} (stages {[round(s['beta_err'], 3) for s in r['stages']]}), J est {r['J_est']:.1f} / true {r['J_true']:.1f}, {r['t_s']/60:.0f} min")
    print("     recon inner est", np.round(r["recon_dB"]["est"]["inner"], 1), "start", np.round(r["recon_dB"]["start"]["inner"], 1), "true", np.round(r["recon_dB"]["true"]["inner"], 1), "| w", r["recon_dB"]["est"]["w"], "| beta err per face", np.round(r["beta_abs_err"], 3))

# Figure and table for the 3-D identification with one rigid sphere (run_ident_obj3d.py).  -> fig_obj3d.png
# (a) plan and side view of the room: truth, start and estimate of one trial; (b) errors of walls / object centre / object radius against the
# number of microphones; (c) reconstruction error at points that were not observed (mean of 100, 200, 300, 500 Hz); (d) object-centre error
# against the iteration.
import json, glob
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; N = "c3.3-2.5-1.4R0.4"; SRC = (1.1, 1.4, 1.2)
R = {}
for f in sorted(glob.glob(str(HERE/f"ident_obj3d_{N}_*.json"))):
    d = json.loads(Path(f).read_text()); a = d["args"]; R[(a["model"], a["M"], a["seed"])] = d
mean = lambda d, k, w="all": float(np.mean(d["recon_dB"][k][w]))
Ms = [10, 20, 40]; CM = {10: "#c05621", 20: "#2e8b57", 40: "#2b6cb0"}

fig = plt.figure(figsize=(21, 10.2)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.34, wspace=0.3)
fig.suptitle("3 次元：直方体の部屋 ＋ 剛体の球 1 個の同定（壁 6 面・面ごとの β・球の中心と半径を同時に同定，100〜500 Hz，SNR 30 dB）\n"
             "モデルに与える：直方体であること，球が 1 個あること，球のおよその位置と大きさ（中心 20 cm・半径 5 cm ずれ），音源の位置　／　与えない：壁の位置，β，球の正確な中心と半径\n"
             "(a) は球の誤差が最も大きかった試行", fontsize=13)

# ---------------------------------------------------------------- (a) geometry of one trial (10 microphones, trial with the largest error)
key = max((k for k in R if k[0] == "obj" and k[1] == 10), key=lambda k: R[k]["obj_centre_err_mm"]); d = R[key]
th0, tht, th = (np.array(d[k]) for k in ("theta0", "theta_true", "theta")); o0, ot, oe = (np.array(d[k]) for k in ("obj0", "obj_true", "obj")); mics = np.array(d["mics"])
def box(ax, t, i, j, **kw):      # theta = (x0, y0, z0, x1, y1, z1): faces x = 0, y = 0, z = 0, x = 5, y = 4, z = 3
    lo, hi = t[:3], t[3:]; ax.plot([lo[i], hi[i], hi[i], lo[i], lo[i]], [lo[j], lo[j], hi[j], hi[j], lo[j]], **kw)
for c, (i, j, ttl, lab) in enumerate(((0, 1, "(a) 上から見た配置", ("x [m]", "y [m]")), (0, 2, "(a') 横から見た配置", ("x [m]", "z [m]")))):
    ax = fig.add_subplot(gs[0, c]); box(ax, tht, i, j, color="k", lw=2.2, label="真の壁"); box(ax, th0, i, j, color="crimson", lw=1.3, ls="--", label="初期値（壁，球）")
    ax.add_patch(plt.Circle((ot[i], ot[j]), ot[3], color="0.72", label="真の球（半径 0.4 m）")); ax.add_patch(plt.Circle((o0[i], o0[j]), o0[3], fill=False, color="crimson", ls="--", lw=1.3))
    ax.add_patch(plt.Circle((oe[i], oe[j]), oe[3], fill=False, color="#2b6cb0", lw=1.8, label="同定した球"))
    ax.plot(mics[:, i], mics[:, j], "x", color="0.25", ms=7, label=f"マイク {len(mics)} 本"); ax.plot(SRC[i], SRC[j], "*", color="darkorange", ms=15, label="音源")
    ax.set_aspect("equal"); ax.set_xlabel(lab[0]); ax.set_ylabel(lab[1]); ax.set_title(f"{ttl}（マイク {key[1]} 本，試行 {key[2] + 1}）", fontsize=11)
    if c == 0: ax.legend(fontsize=8.5, loc="upper left", ncol=2, framealpha=0.9)
    ax.set_xlim(-0.35, 5.35); ax.set_ylim(-0.35, (4.9 if j == 1 else 3.35))

# ---------------------------------------------------------------- (b) errors against the number of microphones
ax = fig.add_subplot(gs[0, 2])
for lab, fn, mk, col in (("壁の位置（6 面の RMS）", lambda d: d["wall_rms_mm"], "o", "k"), ("球の中心", lambda d: d["obj_centre_err_mm"], "s", "#2b6cb0"), ("球の半径（絶対値）", lambda d: abs(d["obj_radius_err_mm"]), "^", "#c05621")):
    first = True
    for x, M in enumerate(Ms):
        v = [fn(R[k]) for k in sorted(R) if k[0] == "obj" and k[1] == M]
        ax.plot(x + np.linspace(-0.1, 0.1, len(v)) if len(v) > 1 else [x], v, mk, color=col, ms=8, mfc="none", mew=1.8, label=lab if first else None); first = False
ax.axhline(200, color="#2b6cb0", ls=":", lw=1); ax.text(2.42, 215, "球の中心の初期誤差 200 mm", color="#2b6cb0", fontsize=9, ha="right", va="bottom")
ax.axhline(50, color="#c05621", ls=":", lw=1); ax.text(2.42, 54, "半径の初期誤差 50 mm", color="#c05621", fontsize=9, ha="right", va="bottom")
ax.set_yscale("log"); ax.set_ylim(0.12, 400); ax.set_xticks(range(3)); ax.set_xticklabels([f"{M} 本" for M in Ms]); ax.set_xlabel("マイクの本数（10・40 本は 3 試行，20 本は 1 試行）"); ax.set_ylabel("同定の誤差 [mm]")
ax.set_title("(b) 同定の誤差（壁の初期誤差は 69〜87 mm）", fontsize=11); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=9, loc="lower left")

# ---------------------------------------------------------------- (c) reconstruction
ax = fig.add_subplot(gs[0, 3])
series = (("真のモデル（壁・β・球とも正解）", lambda M: [mean(R[k], "true") for k in sorted(R) if k[0] == "obj" and k[1] == M], "k", "D"),
          ("同定したモデル（球あり）", lambda M: [mean(R[k], "est") for k in sorted(R) if k[0] == "obj" and k[1] == M], "#2b6cb0", "o"),
          ("球をモデルに入れずに同定（対照）", lambda M: [mean(R[k], "est") for k in sorted(R) if k[0] == "box" and k[1] == M], "#c05621", "s"),
          ("真の壁と β で球を無視", lambda M: [mean(R[k], "true_box_only") for k in sorted(R) if k[0] == "obj" and k[1] == M], "0.5", "v"),
          ("初期値のモデル", lambda M: [mean(R[k], "start") for k in sorted(R) if k[0] == "obj" and k[1] == M], "crimson", "x"))
for lab, fn, col, mk in series:
    first = True
    for x, M in enumerate(Ms):
        v = fn(M)
        if v: ax.plot(x + np.linspace(-0.1, 0.1, len(v)) if len(v) > 1 else [x], v, mk, color=col, ms=8, mfc="none", mew=1.8, label=lab if first else None); first = False
ax.set_xticks(range(3)); ax.set_xticklabels([f"{M} 本" for M in Ms]); ax.set_xlabel("マイクの本数"); ax.set_ylabel("NMSE [dB]（4 周波数の平均，低いほど良い）"); ax.set_ylim(-78, 0)
ax.set_title("(c) 観測していない点での音場の再構成誤差", fontsize=11); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="lower center")

# ---------------------------------------------------------------- (d) history
for c, (k, ylab, ttl) in enumerate((("obj_centre_err_mm", "球の中心の誤差 [mm]", "(d) 球の中心の誤差の推移"), ("obj_radius_err_mm", "球の半径の誤差 [mm]", "(e) 球の半径の誤差の推移"), ("wall_rms_mm", "壁の誤差（RMS）[mm]", "(f) 壁の誤差の推移（縦の点線 ＝ 周波数を追加する段階）"))):
    ax = fig.add_subplot(gs[1, c] if c < 2 else gs[1, 2:]); seen = set()
    for key in sorted(R):
        if key[0] != "obj": continue
        h = R[key]["hist"]; ax.plot([abs(e[k]) if k != "obj_radius_err_mm" else e[k] for e in h], color=CM[key[1]], lw=1.4, alpha=0.85, label=f"マイク {key[1]} 本" if key[1] not in seen else None); seen.add(key[1])
    n = R[("obj", 40, 0)]["args"]["iters_per"]
    for s, t in enumerate(("100・200 Hz", "＋ 300 Hz", "＋ 500 Hz")):
        ax.axvline(s*n, color="0.6", lw=0.8, ls=":"); ax.text(s*n + 3, 0.97, t, transform=ax.get_xaxis_transform(), fontsize=9, color="0.35", va="top")
    if k == "obj_radius_err_mm": ax.axhline(0, color="k", lw=0.7)
    else: ax.set_yscale("log")
    ax.set_xlabel("反復"); ax.set_ylabel(ylab); ax.set_title(ttl, fontsize=11); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.9))
fig.savefig(HERE/"fig_obj3d.png", dpi=110, bbox_inches="tight"); print("saved fig_obj3d.png")

print("\nmodel | M | trial | walls rms mm (start) | max |beta err| | centre mm | radius mm | objective est / truth / true box without object | recon dB est / start / true / true box without object | near the object: est / true / without object")
for key in sorted(R):
    d = R[key]; w0 = 1e3*np.sqrt(np.mean((np.array(d["theta0"]) - np.array(d["theta_true"]))**2))
    o = f"{d['obj_centre_err_mm']:.0f} | {d['obj_radius_err_mm']:+.0f}" if key[0] == "obj" else "— | —"
    print(f"{key[0]} | {key[1]} | {key[2] + 1} | {d['wall_rms_mm']:.1f} ({w0:.0f}) | {d['beta_err']:.3f} | {o} | {d['J_est']:.0f} / {d['J_true']:.0f} / {d['J_true_box']:.0f} | "
          f"{mean(d, 'est'):.1f} / {mean(d, 'start'):.1f} / {mean(d, 'true'):.1f} / {mean(d, 'true_box_only'):.1f} | {mean(d, 'est', 'near'):.1f} / {mean(d, 'true', 'near'):.1f} / {mean(d, 'true_box_only', 'near'):.1f}")

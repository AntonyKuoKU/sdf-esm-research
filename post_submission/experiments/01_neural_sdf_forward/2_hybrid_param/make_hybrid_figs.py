# Figure for the hybrid test: (a) NMSE per variant, (b) zone-wise wall error, (c,d) zero level sets near corner and bump.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import find  # results of other experiments
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(ROOT/"lib")); sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import torch
from neural_sdf import SDFNet, NeuralSDF
from hybrid_sdf import HybridSDF
from rooms_hybrid import make_lroom_bump
from geometry_sdf_proj import SDFGeometryProj
for f in ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
name = sys.argv[1] if len(sys.argv) > 1 else "lroom_bump_x2.8_a0.1_W0.4"
J = json.loads((HERE/f"hybrid_{name}.json").read_text()); A = J["args"]
R = make_lroom_bump(x0=A["x0"], a=A["a"], W=A["W"]); bbox = R["bbox"]
lo = np.array(bbox[:2]) - 0.5; hi = np.array(bbox[2:]) + 0.5; center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
order = [("true", "厳密な多角形 SDF", AQUA), ("csg-only", "CSG 骨格（凸部を無視）", INK2), ("pure-igr", "純 neural（IGR）", ORANGE), ("hybrid", "混合：骨格＋ゲート付き残差", BLUE), ("hybrid-nogate", "混合：ゲートなし", MAGENTA), ("hybrid-band", "混合＋法線レイ教師", YELLOW), ("hybrid-band-nogate", "混合＋レイ，ゲートなし", "#4a3aa7"), ("hybrid-band_pe5", "混合＋レイ＋位置符号化（5 oct）", "#e34948")]
def final(k):
    r = J["rows"].get(k); return None if r is None else (r["checkpoints"][-1] if "checkpoints" in r else r)
fig = plt.figure(figsize=(15, 9), facecolor="#fcfcfb"); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15])
ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor("#fcfcfb"); ax.grid(True, axis="x", color=GRID); ax.set_axisbelow(True)
ys = []; 
for i, (k, lab, c) in enumerate(order):
    r = final(k)
    if r is None: continue
    y = len(order) - i; ys.append((y, lab))
    ax.plot(r["bvp_refl_dB"], y + 0.12, "o", color=c, ms=9, mec="#fcfcfb", mew=1.2); ax.plot(r["est_median_dB"], y - 0.12, "s", color=c, ms=8, mec="#fcfcfb", mew=1.2)
    ax.annotate(f"{r['bvp_refl_dB']:.1f}", (r["bvp_refl_dB"], y + 0.12), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=INK2)
    ax.annotate(f"{r['est_median_dB']:.1f}", (r["est_median_dB"], y - 0.12), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8, color=INK2)
ax.set_yticks([y for y, _ in ys]); ax.set_yticklabels([l for _, l in ys]); ax.set_xlabel("NMSE (dB)"); ax.set_title("(a) 音場誤差：● BVP 反射場　■ 推定モード中央値", loc="left", fontsize=10.5)
ax = fig.add_subplot(gs[0, 1:]); ax.set_facecolor("#fcfcfb"); ax.grid(True, axis="y", color=GRID); ax.set_axisbelow(True); ax.set_yscale("log")
zn = [("bump", "凸部"), ("corner", "再入角 30 cm 以内"), ("rest", "その他の壁"), ("offset", "オフセット面 (φ=δ)")]; xs = np.arange(len(zn)); wbar = 0.115; k_ = 0
for i, (k, lab, c) in enumerate(order):
    r = final(k)
    if r is None or k == "true": continue
    v = [max((r["zones"][z]["zero_rms_mm"] if z != "offset" else r["offset_rms_mm"]) or 1e-3, 1e-3) for z, _ in zn]
    ax.bar(xs + (k_ - 3.0)*wbar, v, wbar*0.9, color=c, label=lab); k_ += 1
    for x_, v_ in zip(xs + (k_ - 4.0)*wbar, v): ax.annotate(f"{v_:.2f}", (x_, v_), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, color=INK2)
ax.set_xticks(xs); ax.set_xticklabels([l for _, l in zn]); ax.set_ylabel("配置点の零等値面からのずれ RMS (mm)"); ax.set_title("(b) 壁面誤差（領域別）", loc="left", fontsize=10.5); ax.legend(fontsize=8.5, frameon=False, loc="upper right")
# zero level sets near the corner and the bump
nets = {}
for k, lab, c in order[2:]:
    f = find(f"net_{name}_{k}.pt", HERE)   # the final variant is stored in another subfolder
    if not f.exists(): print("missing", f.name); continue
    pe = J["rows"].get(k, {}).get("pe", 0)
    if k == "pure-igr": m = SDFNet(A["width"], 4, pe=pe)
    else: m = HybridSDF(R["csg_torch"](), R["csg_corners"], center, scale, r0=A["r0"], width=A["width"], gate=("nogate" not in k), pe=pe)
    m.load_state_dict(torch.load(f)); m.double(); nets[k] = (NeuralSDF(m, center, scale), lab, c)
sdf_true = R["sdf"]()
for j, (title, xlim, ylim) in enumerate([("(c) 再入角付近の零等値面", (1.9, 2.1), (2.9, 3.1)), ("(d) 凸部付近の零等値面", (A["x0"] - A["W"] - 0.1, A["x0"] + A["W"] + 0.1), (-0.05, A["a"] + 0.1))]):
    ax = fig.add_subplot(gs[1, j]); ax.set_facecolor("#fcfcfb"); ax.set_aspect("equal"); ax.set_title(title, loc="left", fontsize=10.5)
    X, Y = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300)); P = np.stack([X.ravel(), Y.ravel()], 1)
    ax.contour(X, Y, sdf_true(P).reshape(X.shape), levels=[0], colors=[AQUA], linewidths=2.5)
    for k, (ns, lab, c) in nets.items(): ax.contour(X, Y, ns.sdf(P).reshape(X.shape), levels=[0], colors=[c], linewidths=1.6, linestyles="--" if k == "hybrid-nogate" else "-")
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(handles=[Line2D([], [], color=AQUA, lw=2.5, label="真の壁")] + [Line2D([], [], color=c, lw=1.6, ls="--" if k == "hybrid-nogate" else "-", label=lab) for k, (ns, lab, c) in nets.items()], fontsize=8, frameon=False, loc="upper right" if j == 0 else "upper left")
ax = fig.add_subplot(gs[1, 2]); ax.set_facecolor("#fcfcfb"); ax.set_aspect("equal"); ax.set_title("(e) 部屋と凸部", loc="left", fontsize=10.5)
o = R["outline"]; ax.plot(np.r_[o[:, 0], o[0, 0]], np.r_[o[:, 1], o[0, 1]], color=AQUA, lw=2); ax.plot(*R["src"], "*", color=INK, ms=12)
ax.add_patch(plt.Rectangle((1.9, 2.9), 0.2, 0.2, fill=False, ec=INK2, ls=":")); ax.add_patch(plt.Rectangle((A["x0"]-A["W"]-0.1, -0.05), 2*A["W"]+0.2, A["a"]+0.15, fill=False, ec=INK2, ls=":"))
ax.set_xlim(-0.3, 4.3); ax.set_ylim(-0.3, 6.3); ax.set_xlabel("x (m)")
fig.suptitle(f"混合パラメータ化の試験：L 形 ＋ 下の壁の滑らかな凸部（高さ {A['a']*100:.0f} cm，半幅 {A['W']*100:.0f} cm）。IGR，幅 {A['width']}，8000 反復", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(HERE/f"fig_hybrid_{name}.png", dpi=160); print("saved")

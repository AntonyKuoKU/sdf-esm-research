# F1 figure: learned zero sets (4 variants) over the truth + per-component zero-set RMS bars
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import torch
from geometry_sdf_proj import SDFGeometryProj
from neural_sdf import SDFNet, NeuralSDF
from hybrid_sdf import HybridSDF
from scene import TRUE, SRC, scene_sdf, scene_bbox, room_outline, obj_outline
sys.argv = [sys.argv[0]]; import run_f1_scene_defs as D   # csg + corners without running the driver
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_T, C_E, C_U, C_D, C_P = "#1baf7a", "#e34948", "#2a78d6", "#9a9892", "#eb6834"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
R = json.loads((HERE/"f1_scene.json").read_text())["rows"]; bbox = scene_bbox(TRUE)
x0, y0, x1, y1 = bbox; lo = np.array([x0 - 0.5, y0 - 0.5]); hi = np.array([x1 + 0.5, y1 + 0.5]); center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
def load(v):
    kind, w, pe = v.split("_"); width = int(w[1:]); pe = int(pe[2:])
    net = SDFNet(width, 4, pe=pe) if kind == "igr" else HybridSDF(D.csg_scene_torch(), D.ROOM_CORNERS, center, scale, r0=0.15, width=width, gate=True, pe=pe)
    net.load_state_dict(torch.load(HERE/f"net_f1_{v}.pt")); net.eval(); ns = NeuralSDF(net, center, scale)
    return SDFGeometryProj(ns.sdf, bbox, grad_fn=ns.grad)
VARS = [("igr_w128_pe0", "純 IGR，幅 128，PE なし"), ("igr_w256_pe0", "純 IGR，幅 256，PE なし"), ("igr_w128_pe4", "純 IGR，幅 128，PE 4 oct（失敗）"), ("hybrid_w128_pe4", "混合（骨格 = 矩形＋物体，残差が凹凸を学習）")]
ZN = [("walls", "壁 4 面"), ("bump", "凸部 8 cm"), ("dent", "凹み 6 cm"), ("disc_r30", "円柱 r30"), ("disc_r22", "円柱 r22"), ("rbox", "角丸箱"), ("rbox_corners", "箱の角 R10")]
fig = plt.figure(figsize=(21, 10.5), facecolor=BG); gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.75], hspace=0.35, wspace=0.2)
def draw_truth(ax):
    o = room_outline(TRUE["room"], TRUE["feats"]); ax.plot(*np.vstack([o, o[:1]]).T, color=C_T, lw=2.5, label="真のシーン")
    for k, p in TRUE["objs"]: h = obj_outline(k, p); ax.plot(*np.vstack([h, h[:1]]).T, color=C_T, lw=2.5); ax.fill(h[:, 0], h[:, 1], color=C_T, alpha=0.08)
for j, (v, lab) in enumerate(VARS):
    ax = fig.add_subplot(gs[0, j]); ax.set_facecolor(BG); ax.set_aspect("equal"); draw_truth(ax)
    loops = load(v).oriented_loops(0.0)
    for i, L in enumerate(loops): ax.plot(*np.vstack([L, L[:1]]).T, color=C_E, lw=1.2, ls="--", label="学習した零等値面" if i == 0 else None)
    ax.plot(*SRC, marker="*", color=C_U, ms=10, ls="none")
    r = R[v]["checkpoints"][-1]; z = r["zones"]
    ax.set_title(f"({'abcd'[j]}) {lab}\nRMS {r['zero_rms_mm']:.2f} / 最大 {r['zero_max_mm']:.1f} mm，ループ {r['n_loops']}\nBVP {r['bvp_refl_dB']:.1f} dB", loc="left", fontsize=9.5)
    ax.set_xlim(-0.4, 5.4); ax.set_ylim(-0.4, 4.4); ax.set_xlabel("x (m)")
    if j == 0: ax.set_ylabel("y (m)"); ax.legend(loc="upper left", fontsize=9, frameon=False, bbox_to_anchor=(0, -0.12))
ax = fig.add_subplot(gs[1, :3]); ax.set_facecolor(BG); ax.grid(True, axis="y", color=GRID, which="both"); ax.set_axisbelow(True)
good = [("igr_w128_pe0", C_E, "純 IGR 幅 128"), ("igr_w256_pe0", C_P, "純 IGR 幅 256"), ("hybrid_w128_pe4", C_U, "混合")]
x = np.arange(len(ZN)); wbar = 0.26
for i, (v, c, lab) in enumerate(good):
    z = R[v]["checkpoints"][-1]["zones"]; vals = [max(z[k]["zero_rms_mm"] or 0.0, 0.01) for k, _ in ZN]
    ax.bar(x + (i - 1)*wbar, vals, wbar, color=c, label=lab)
    for xi, vv in zip(x + (i - 1)*wbar, vals): ax.text(xi, vv*1.15, f"{vv:.2f}" if vv > 0.01 else "<0.01", ha="center", fontsize=8, color=INK2)
ax.set_yscale("log"); ax.set_ylim(0.01, 10); ax.set_xticks(x); ax.set_xticklabels([n for _, n in ZN]); ax.set_ylabel("零等値面 RMS 誤差 (mm)")
ax.axhline(0.2, color=INK2, ls=":", lw=1); ax.text(len(ZN) - 0.5, 0.22, "論文水準の目安 0.1〜0.2 mm", ha="right", fontsize=9, color=INK2)
ax.set_title("(e) 部品ごとの零等値面 RMS（8000 反復後）", loc="left"); ax.legend(loc="upper left", fontsize=9, frameon=False, ncol=3)
ax = fig.add_subplot(gs[1, 3]); ax.set_facecolor(BG); ax.grid(True, axis="y", color=GRID); ax.set_axisbelow(True)
names = ["真の幾何"] + [lab.replace(" 幅", "\n幅") for _, _, lab in good]; bv = [R["true"]["bvp_refl_dB"]] + [R[v]["checkpoints"][-1]["bvp_refl_dB"] for v, _, _ in good]; es = [R["true"]["est_median_dB"]] + [R[v]["checkpoints"][-1]["est_median_dB"] for v, _, _ in good]
xx = np.arange(len(names)); ax.bar(xx - 0.2, bv, 0.4, color=C_D, label="BVP（反射場）"); ax.bar(xx + 0.2, es, 0.4, color=C_T, label="推定（M = 10，中央値）")
for xi, v1, v2 in zip(xx, bv, es): ax.text(xi - 0.2, v1 + 0.5, f"{v1:.1f}", ha="center", fontsize=8); ax.text(xi + 0.2, v2 + 0.5, f"{v2:.1f}", ha="center", fontsize=8)
ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=9); ax.set_ylim(-32, 0); ax.set_ylabel("NMSE (dB)"); ax.set_title("(f) 500 Hz，部屋用の離散化（δ 6.9 cm，物体適応なし）", loc="left", fontsize=10); ax.legend(loc="lower left", fontsize=8.5, frameon=False)
fig.suptitle("F1（1〜3）：混合シーン全体を 1 つの neural SDF で学習（パラメータ知識なし）— 部品ごとの幾何誤差と順問題精度", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.savefig(HERE/"fig_f1_scene.png", dpi=150, bbox_inches="tight", facecolor=BG); print("saved fig_f1_scene.png")

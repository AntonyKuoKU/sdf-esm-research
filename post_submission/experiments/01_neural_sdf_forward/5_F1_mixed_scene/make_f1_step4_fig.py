# F1 step 4 figure: (a,b) local inradius along the zero loops + automatic ES loops (true SDF / pure-IGR net),
# (c,d) BVP and estimation vs frequency: manual parametric rule vs automatic rule vs room-level rule.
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
from autodelta import auto_discretisation
from scene import TRUE, SRC, scene_sdf, scene_bbox, room_outline, obj_outline
sys.argv = [sys.argv[0]]; import run_f1_scene_defs as D
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_T, C_E, C_U, C_D, C_P = "#1baf7a", "#e34948", "#2a78d6", "#9a9892", "#eb6834"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
R = json.loads((HERE/"f1_step4.json").read_text()); rows = R["rows"]; freqs = [f"{f:.0f}" for f in R["args"]["freqs"]]
bbox = scene_bbox(TRUE); x0, y0, x1, y1 = bbox; lo = np.array([x0 - 0.5, y0 - 0.5]); hi = np.array([x1 + 0.5, y1 + 0.5]); center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
def load(v):
    kind, w, pe = v.split("_"); width = int(w[1:]); pe = int(pe[2:])
    net = SDFNet(width, 4, pe=pe) if kind == "igr" else HybridSDF(D.csg_scene_torch(), D.ROOM_CORNERS, center, scale, r0=0.15, width=width, gate=True, pe=pe)
    net.load_state_dict(torch.load(HERE/f"net_f1_{v}.pt")); net.double().eval(); ns = NeuralSDF(net, center, scale)
    return SDFGeometryProj(ns.sdf, bbox, grad_fn=ns.grad)
LAM = 343.0/500.0
fig = plt.figure(figsize=(20, 10), facecolor=BG); gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85], hspace=0.32, wspace=0.18)
for j, (name, geo, lab) in enumerate([("true", SDFGeometryProj(scene_sdf(TRUE), bbox), "真の SDF"), ("igr_w128_pe0", load("igr_w128_pe0"), "純 IGR（幅 128）が学習した SDF")]):
    ax = fig.add_subplot(gs[0, j]); ax.set_facecolor(BG); ax.set_aspect("equal")
    g = auto_discretisation(geo, LAM)
    o = room_outline(TRUE["room"], TRUE["feats"]); ax.plot(*np.vstack([o, o[:1]]).T, color=C_D, lw=0.8)
    for k, p in TRUE["objs"]: h = obj_outline(k, p); ax.plot(*np.vstack([h, h[:1]]).T, color=C_D, lw=0.8)
    P = np.vstack([p for p, _ in g["inradius"]]); rr = np.concatenate([r for _, r in g["inradius"]])*100
    sc = ax.scatter(P[:, 0], P[:, 1], c=np.minimum(rr, 35), cmap="viridis", vmin=5, vmax=35, s=14, zorder=3, label="零等値面（色 = 局所内接半径）")
    ax.scatter(g["Z"][:, 0], g["Z"][:, 1], s=3, color=C_E, zorder=4, label=f"自動 δ の等価音源（500 Hz，{len(g['Z'])} 個）")
    ax.plot(*SRC, marker="*", color=C_U, ms=10, ls="none")
    for i, e in enumerate(g["loops"]):
        pts, r = g["inradius"][i]; c = pts.mean(0); room = e["length"] > 10
        if room: c = np.array([2.5, 4.0])
        txt = np.array([2.5, 3.4]) if room else (c + np.array([0.0, -0.7]) if c[0] < 2.5 else c + np.array([-0.2, -1.0])) if c[1] > 2 else c + np.array([0.0, -0.65])
        ax.annotate(f"r_in 中央値 {min(e['r_med'], 0.5)*100:.0f}{'+' if e['r_med'] >= 0.5 else ''} / p10 {min(e['r_p10'], 0.5)*100:.0f}{'+' if e['r_p10'] >= 0.5 else ''} cm → δ = {e['delta']*100:.1f} cm",
                    c, txt, ha="center", va="center", fontsize=8.5, color=INK, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=INK2, lw=0.5, alpha=0.95), arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7), zorder=6)
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02); cb.set_label("局所内接半径 r_in (cm)，35 以上は頭打ち")
    ax.set_title(f"({'ab'[j]}) {lab}：法線に沿って零等値面までの距離を追い内接半径を推定 → ループごとの δ", loc="left", fontsize=10.5)
    ax.set_xlim(-0.5, 5.5); ax.set_ylim(-0.5, 4.5); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    if j == 0: ax.legend(loc="upper left", fontsize=8.5, frameon=False, bbox_to_anchor=(0, -0.1), ncol=2)
x = np.arange(len(freqs))
series = [("true", "manual", C_T, "-", "真の形状・手動規則（物体種別を知る，0.35 r / R/2）"), ("true", "auto", C_T, "--", "真の形状・自動規則（SDF のみ，0.25 r_in）"), ("true", "room", C_T, ":", "真の形状・部屋用 δ 一律"),
          ("igr_w128_pe0", "auto", C_E, "--", "純 IGR 幅 128・自動"), ("igr_w128_pe0", "room", C_E, ":", "純 IGR 幅 128・一律"),
          ("igr_w256_pe0", "auto", C_P, "--", "純 IGR 幅 256・自動"), ("hybrid_w128_pe4", "auto", C_U, "--", "混合・自動"), ("hybrid_w128_pe4", "room", C_U, ":", "混合・一律")]
for j, (key, ttl) in enumerate([("bvp_refl_dB", "(c) BVP（反射場）NMSE vs 周波数"), ("est_median_dB", "(d) 推定モード（M = 10，3 seed 中央値）NMSE vs 周波数")]):
    ax = fig.add_subplot(gs[1, j]); ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True)
    for name, rule, c, ls, lab in series:
        if name not in rows: continue
        ys = [rows[name][f][rule][key] if rule in rows[name][f] else np.nan for f in freqs]
        ax.plot(x, ys, color=c, ls=ls, marker="o", ms=4, lw=1.8 if rule == "auto" else 1.3, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([f + " Hz" for f in freqs]); ax.set_ylabel("NMSE (dB)"); ax.set_title(ttl, loc="left", fontsize=10.5)
    if j == 0: ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.12))
fig.suptitle("F1（4）：SDF 自身から物体適応の離散化を導く — 内接半径 → ループごとの δ・間隔，手動規則との一致と 100〜1000 Hz の順問題精度", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.savefig(HERE/"fig_f1_step4.png", dpi=150, bbox_inches="tight", facecolor=BG); print("saved fig_f1_step4.png")

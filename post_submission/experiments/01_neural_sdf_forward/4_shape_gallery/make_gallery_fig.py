# Gallery: can the (hybrid) neural SDF represent arbitrary room shapes?
# For each room: learned phi field with iso-contours + true outline + learned zero set; wall error along the
# boundary (colour = distance of the learned zero set from the true wall, mm); field NMSE in the title.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import find  # results of other experiments
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(ROOT/"lib")); sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import torch
from neural_sdf import SDFNet, NeuralSDF
from hybrid_sdf import HybridSDF
from rooms_hybrid import ROOM_MAKERS
from geometry_sdf_proj import SDFGeometryProj
for f in ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
AQUA, RED, ORANGE, INK, INK2 = "#1baf7a", "#e34948", "#eb6834", "#0b0b0b", "#52514e"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 9.5})
ROOMS = [("lroom_bump", "L 形 ＋ 滑らかな凸部（混合）", "hybrid_lroom_bump_x2.8_a0.1_W0.4.json", "net_lroom_bump_x2.8_a0.1_W0.4_{v}.pt", "hybrid-band_pe5"),
         ("curved", "弧の壁 ＋ 自由曲線の壁（純 neural）", "shape_curved_bow-0.15_amp0.08.json", "net_curved_bow-0.15_amp0.08_{v}.pt", "pure-igr"),
         ("starpillar_big", "三葉形の柱（純 neural；骨格は外枠のみ）", "shape_starpillar_r0.45_a0.04_0.0.json", "net_starpillar_r0.45_a0.04_0.0_{v}.pt", "pure-igr"),
         ("lroom_skel", "L 形，骨格の寸法が 10 % 誤り（混合：失敗例）", "shape_lroom_skel1.1.json", "net_lroom_skel1.1_{v}.pt", "hybrid-band")]
LAM = 0.343
avail = [r for r in ROOMS if find(r[2], HERE).exists() and find(r[3].format(v=r[4]), HERE).exists()]
n = len(avail); fig, axes = plt.subplots(2, n, figsize=(4.6*n, 10.2), facecolor="#fcfcfb", squeeze=False)
for j, (key, title, jf, nf, hv) in enumerate(avail):
    R = ROOM_MAKERS[key](); J = json.loads(find(jf, HERE).read_text())["rows"]
    bbox = R["bbox"]; lo = np.array(bbox[:2]) - 0.5; hi = np.array(bbox[2:]) + 0.5; center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
    row = J[hv]; pe = row.get("pe", 5); fin = row["checkpoints"][-1]
    if hv.startswith("pure"): m = SDFNet(row.get("width", 128), 4, pe=pe)
    else: m = HybridSDF(R["csg_torch"](), R["csg_corners"], center, scale, r0=row.get("r0", 0.15), width=row.get("width", 128), gate=row.get("gate", True), pe=pe)
    m.load_state_dict(torch.load(find(nf.format(v=hv), HERE))); m.double(); ns = NeuralSDF(m, center, scale)
    sdf_true = R["sdf"](); tr = J["true"]; cs = J["csg-only"]
    # --- row 1: learned phi field
    ax = axes[0, j]; ax.set_facecolor("#fcfcfb"); ax.set_aspect("equal")
    X, Y = np.meshgrid(np.linspace(lo[0], hi[0], 260), np.linspace(lo[1], hi[1], 360)); P = np.stack([X.ravel(), Y.ravel()], 1)
    PH = ns.sdf(P).reshape(X.shape)
    im = ax.imshow(PH, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]], cmap="RdBu_r", vmin=-1.0, vmax=1.0, alpha=0.85)
    ax.contour(X, Y, PH, levels=np.arange(-1.0, 1.01, 0.25), colors="#ffffff", linewidths=0.6, alpha=0.9)
    o = R["outline"]; ax.plot(np.r_[o[:, 0], o[0, 0]], np.r_[o[:, 1], o[0, 1]], color=AQUA, lw=2.2, label="真の形状")
    for h in R.get("holes", []): ax.plot(np.r_[h[:, 0], h[0, 0]], np.r_[h[:, 1], h[0, 1]], color=AQUA, lw=2.2)
    ax.contour(X, Y, PH, levels=[0], colors=[RED], linewidths=1.2, linestyles="--")
    PC = sdf_true(P).reshape(X.shape)
    ax.contour(X, Y, R["csg"]()(P).reshape(X.shape), levels=[0], colors=[INK2], linewidths=0.9, linestyles=":")
    ax.plot(*R["src"], "*", color=INK, ms=11)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_title(f"({'abcd'[j]}) {title}", loc="left", fontsize=11)
    if j == 0: ax.set_ylabel("学習した φ 場 (m)，白線 = 25 cm ごとの等値線")
    if j == 0:
        fig.legend(handles=[Line2D([], [], color=AQUA, lw=2.2, label="真の形状"), Line2D([], [], color=RED, lw=1.2, ls="--", label="学習した零等値面"), Line2D([], [], color=INK2, lw=0.9, ls=":", label="CSG 骨格（ゲートありでは角がここに固定される）"), Line2D([], [], color=INK, marker="*", ls="", ms=10, label="音源")], fontsize=9, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    # --- row 2: wall error along the learned zero set
    ax = axes[1, j]; ax.set_facecolor("#fcfcfb"); ax.set_aspect("equal")
    g = SDFGeometryProj(ns.sdf, bbox, grad_fn=ns.grad)
    loops = g.oriented_loops(0.0)
    err_all = []
    for ln in loops:
        e = np.abs(sdf_true(ln))*1e3; err_all.append(e)
        seg = np.stack([ln, np.roll(ln, -1, axis=0)], 1)
        lc = LineCollection(seg, cmap="magma_r", norm=matplotlib.colors.LogNorm(vmin=0.01, vmax=100), linewidths=3.0); lc.set_array(0.5*(e + np.roll(e, -1))); ax.add_collection(lc)
    err_all = np.concatenate(err_all)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    cb = fig.colorbar(lc, ax=ax, shrink=0.7, pad=0.02); cb.set_label("零等値面と真の壁の距離 (mm)", fontsize=8.5)
    def rr(k):
        r = J.get(k); return None if r is None else (r["checkpoints"][-1] if "checkpoints" in r else r)
    pu = rr("pure-igr") or rr("pure-igr_pe5"); hy = rr("hybrid-band_pe5") or rr("hybrid-band")
    fmt = lambda r: "—" if r is None else f"{r['bvp_refl_dB']:.1f} / {r['est_median_dB']:.1f}"
    txt = (f"表示：{'混合' if not hv.startswith('pure') else '純 neural'}，壁面誤差 RMS {fin['zero_rms_mm']:.2f} / 最大 {fin['zero_max_mm']:.1f} mm\n"
           f"BVP / 推定 (dB)   厳密 {fmt(tr)}｜骨格 {fmt(cs)}\n"
           f"                      純 {fmt(pu)}｜混合 {fmt(hy)}")
    if fin["corners"] and len(fin["corners"]) <= 2:
        c = fin["corners"][0]; txt += f"\n再入角 {c['alpha_deg']:.0f}°，位置誤差 {c['pos_err_mm']:.0f} mm"
    elif fin["corners"]: txt += f"\n偽の角 {len(fin['corners'])} 個（偽の壁）"
    ax.text(0.02, 0.02, txt, transform=ax.transAxes, fontsize=8, va="bottom", ha="left", bbox=dict(boxstyle="round", fc="#ffffff", ec="none", alpha=0.85))
    if j == 0: ax.set_ylabel("学習した零等値面，色 = 真の壁からの距離")
fig.suptitle("SDF による任意形状の表現：neural SDF（純 neural，または CSG 骨格 ＋ ゲート付き神経残差）。学習は壁面の点群と法線のみ，ソルバは同じ\n上段：学習した φ 場（壁から ±10 cm の帯で教師あり，ソルバが使うのもこの帯）；下段：零等値面と真の壁のずれ（mm）", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); fig.savefig(HERE/"fig_shape_gallery.png", dpi=150); print("saved", [r[0] for r in avail])

# F1 steps 5-6 figure: (a) amplification law BVP vs zero-set RMS per frequency, (b) BVP loss vs k*sigma (collapse),
# (c) per-component errors of the detail fixes, (d) BVP vs frequency of the fixes, (e,f) zoom on dent / box corner.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import torch, torch.nn as nn
from geometry_sdf_proj import SDFGeometryProj
from neural_sdf import SDFNet, NeuralSDF
from scene import TRUE, scene_sdf, scene_bbox, room_outline, obj_outline
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_T, C_E, C_U, C_D, C_P = "#1baf7a", "#e34948", "#2a78d6", "#9a9892", "#eb6834"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
R5 = json.loads((HERE/"f1_step5.json").read_text())["rows"]; R6 = json.loads((HERE/"f1_step6.json").read_text())["rows"]
R4 = json.loads((HERE/"f1_step4.json").read_text())["rows"]; R1 = json.loads((HERE/"f1_scene.json").read_text())["rows"]
FREQS = ["100", "300", "500", "700", "1000"]; FC = {"100": "#6a3d9a", "300": "#2a78d6", "500": "#1baf7a", "700": "#eb6834", "1000": "#e34948"}
bbox = scene_bbox(TRUE); x0, y0, x1, y1 = bbox; lo = np.array([x0 - 0.5, y0 - 0.5]); hi = np.array([x1 + 0.5, y1 + 0.5]); center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
class TwoStage(nn.Module):
    def __init__(self, width=128, pe=4):
        super().__init__(); self.base = SDFNet(128, 4, pe=0); self.net = SDFNet(width, 4, pe=pe)
    def forward(self, x): return self.base(x) + self.net(x)
def load(name):
    net = TwoStage() if name.startswith("twostage") else SDFNet(128, 4, pe=4 if "pe4" in name else 0)
    net.load_state_dict(torch.load(HERE/f"net_f1_{name}.pt")); net.double().eval(); ns = NeuralSDF(net, center, scale)
    return SDFGeometryProj(ns.sdf, bbox, grad_fn=ns.grad)

fig = plt.figure(figsize=(22, 13), facecolor=BG); gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.25)
# (a) amplification law
ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor(BG); ax.grid(True, color=GRID, which="both"); ax.set_axisbelow(True)
for f in FREQS:
    for ell, mk, ls in ((0.05, "o", "-"), (0.2, "s", "--")):
        pts = sorted((r["zero_rms_mm"], r["freqs"][f]["bvp_refl_dB"]) for k, r in R5.items() if k.startswith(f"noise_l{ell}_"))
        xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
        ax.plot(xs, ys, color=FC[f], marker=mk, ms=4, ls=ls, lw=1.2, alpha=0.9, label=f"{f} Hz" if ell == 0.05 else None)
    pa = sorted((r["zero_rms_mm"], r["freqs"][f]["bvp_refl_dB"]) for k, r in R5.items() if k.startswith("net_a") and r["n_loops"] == 4)
    ax.plot([p[0] for p in pa], [p[1] for p in pa], color=FC[f], marker="^", ms=5, ls=":", lw=1.2)
    ax.plot(R5["net"]["zero_rms_mm"], R5["net"]["freqs"][f]["bvp_refl_dB"], marker="*", ms=13, color=FC[f], mec=INK, ls="none")
    ax.axhline(R5["true"]["freqs"][f]["bvp_refl_dB"], color=FC[f], lw=0.6, ls="-", alpha=0.4)
ax.set_xscale("log"); ax.set_xlabel("零等値面の RMS 誤差 σ (mm)"); ax.set_ylabel("BVP NMSE (dB)")
ax.plot([], [], color=INK2, marker="o", ls="-", label="滑らかな乱れ ℓ = 5 cm"); ax.plot([], [], color=INK2, marker="s", ls="--", label="滑らかな乱れ ℓ = 20 cm")
ax.plot([], [], color=INK2, marker="^", ls=":", label="純 IGR の誤差 × α"); ax.plot([], [], color=INK2, marker="*", ms=11, ls="none", label="純 IGR 幅 128 そのもの")
ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.13)); ax.set_title("(a) 増幅則：幾何誤差 → 順解誤差（自動 δ，真の形状を乱した SDF）", loc="left", fontsize=10.5)
# (b) degradation vs k sigma, (c) vs normal RMS error
def degr(ax, xfun, xlabel, ttl, ref=None):
    ax.set_facecolor(BG); ax.grid(True, color=GRID, which="both"); ax.set_axisbelow(True)
    for f in FREQS:
        k = 2*np.pi*float(f)/343.0; t = R5["true"]["freqs"][f]["bvp_refl_dB"]
        for key, r in R5.items():
            if key == "true" or r["n_loops"] != 4 or key == "net_a1.0": continue
            mk = "^" if key.startswith("net_a") else "*" if key == "net" else "o" if "_l0.05_" in key else "s"
            ax.plot(xfun(k, r), r["freqs"][f]["bvp_refl_dB"] - t, marker=mk, ms=12 if mk == "*" else 5, color=FC[f], ls="none", mec=INK if mk == "*" else None, alpha=0.9)
    if ref is not None: ax.plot(*ref[:2], color=INK2, ls="--", lw=1, label=ref[2]); ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    ax.set_xscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel("BVP の劣化（真の形状との差，dB）"); ax.set_ylim(-5, 50); ax.set_title(ttl, loc="left", fontsize=10.5)
xx = np.logspace(-4, -0.5, 50)
degr(fig.add_subplot(gs[0, 1]), lambda k, r: k*r["zero_rms_mm"]*1e-3, "k σ（波数 × 零等値面 RMS 誤差）", "(b) kσ に対する劣化：ℓ 5 cm（○）と 20 cm（□）が分かれる", (xx, np.maximum(20*np.log10(xx) + 32, 0), "参照 20 log₁₀(kσ) + 32"))
xx2 = np.logspace(-1.2, 1.5, 50)
degr(fig.add_subplot(gs[0, 2]), lambda k, r: r["normal_rms_deg"], "法線の RMS 誤差（度）", "(c) 法線 RMS 誤差に対する劣化：ほぼ 1 本に乗る", (xx2, np.maximum(20*np.log10(xx2) + 10, 0), "参照 20 log₁₀(θ) + 10"))
# (c) per-component bars
ZN = [("walls", "壁"), ("bump", "凸部"), ("dent", "凹み"), ("disc_r30", "円柱 r30"), ("disc_r22", "円柱 r22"), ("rbox", "角丸箱"), ("rbox_corners", "箱の角")]
ax = fig.add_subplot(gs[1, 0]); ax.set_facecolor(BG); ax.grid(True, axis="y", color=GRID, which="both"); ax.set_axisbelow(True)
VAR = [("igr_w128_pe0", R1["igr_w128_pe0"]["checkpoints"][-1]["zones"], C_E, "純 IGR 幅 128（1 段）"),
       ("twostage", R6["twostage"]["checkpoints"][-1]["zones"], C_U, "2 段：凍結 + PE4 残差（法線射線監督）"),
       ("twostage_noband", R6["twostage_noband"]["checkpoints"][-1]["zones"], C_P, "2 段：射線監督なし"),
       ("igr_pe4_rep1", R6["igr_pe4_rep1"]["checkpoints"][-1]["zones"], "#8e6bbf", "1 段 PE4，排斥 ×10"),
       ("hybrid_w128_pe4", R1["hybrid_w128_pe4"]["checkpoints"][-1]["zones"], C_T, "混合（骨格あり，参考）")]
x = np.arange(len(ZN)); w = 0.16
for i, (v, z, c, lab) in enumerate(VAR):
    vals = [max(z[k]["zero_rms_mm"] or 0.0, 0.01) for k, _ in ZN]; ax.bar(x + (i - 2)*w, np.minimum(vals, 30), w, color=c, label=lab)
ax.set_yscale("log"); ax.set_ylim(0.01, 30); ax.set_xticks(x); ax.set_xticklabels([n for _, n in ZN], fontsize=9.5); ax.set_ylabel("零等値面 RMS (mm)")
ax.axhline(0.2, color=INK2, ls=":", lw=1); ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=1)
ax.set_title(f"(d) 細部誤差の対策：部品ごとの零等値面 RMS（排斥×10 はループ {R6['igr_pe4_rep1']['n_loops']} 本に崩壊）", loc="left", fontsize=10.5)
# (d) BVP vs f
ax = fig.add_subplot(gs[1, 1]); ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True); xx = np.arange(len(FREQS))
ax.plot(xx, [R4["true"][f]["auto"]["bvp_refl_dB"] for f in FREQS], color=C_T, marker="o", ms=4, lw=2, label="真の形状")
ax.plot(xx, [R4["igr_w128_pe0"][f]["auto"]["bvp_refl_dB"] for f in FREQS], color=C_E, marker="o", ms=4, lw=1.5, label="純 IGR 幅 128（1 段）")
for v, c, lab in (("twostage", C_U, "2 段（射線監督）"), ("twostage_noband", C_P, "2 段（射線監督なし）")):
    if R6[v]["forward"]: ax.plot(xx, [R6[v]["forward"][f]["bvp_refl_dB"] for f in FREQS], color=c, marker="o", ms=4, lw=1.5, ls="--", label=lab)
ax.plot(xx, [R4["hybrid_w128_pe4"][f]["auto"]["bvp_refl_dB"] for f in FREQS], color=C_T, marker="s", ms=4, lw=1, ls=":", label="混合（参考）")
ax.set_xticks(xx); ax.set_xticklabels([f + " Hz" for f in FREQS]); ax.set_ylabel("BVP NMSE (dB)"); ax.legend(fontsize=8.5, frameon=False); ax.set_title("(e) 順問題（BVP，自動 δ）vs 周波数（排斥×10 は 0 dB 付近，省略）", loc="left", fontsize=10.5)
# (e,f) zooms
geos = [("真", SDFGeometryProj(scene_sdf(TRUE), bbox), C_T, 2.5, "-"), ("純 IGR 1 段", load("igr_w128_pe0"), C_E, 1.3, "--"), ("2 段（射線監督）", load("twostage"), C_U, 1.3, "--"), ("2 段（監督なし）", load("twostage_noband"), C_P, 1.0, ":")]
for j, (ttl, xr_, yr_) in enumerate((("(f) 凹み付近：零等値面（太）と δ = 6.9 cm 等値面（細）", (3.3, 4.5), (3.80, 4.15)),)):
    ax = fig.add_subplot(gs[1, 2]); ax.set_facecolor(BG); ax.set_aspect("equal")
    for lab, geo, c, lw, ls in geos:
        for i, L in enumerate(geo.oriented_loops(0.0)): ax.plot(*np.vstack([L, L[:1]]).T, color=c, lw=lw, ls=ls, label=lab if i == 0 else None)
        for i, L in enumerate(geo.oriented_loops(0.069)): ax.plot(*np.vstack([L, L[:1]]).T, color=c, lw=lw*0.7, ls=ls, alpha=0.6)
    ax.set_xlim(*xr_); ax.set_ylim(*yr_); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title(ttl, loc="left", fontsize=10.5)
    if j == 0: ax.legend(fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.42), ncol=2)
fig.suptitle("F1（5〜6）：幾何誤差の増幅則（RMS 変位ではなく法線誤差が効く）と，純 IGR の細部誤差の対策（2 段学習 ＋ 法線射線監督）", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.savefig(HERE/"fig_f1_step56.png", dpi=150, bbox_inches="tight", facecolor=BG); print("saved fig_f1_step56.png")

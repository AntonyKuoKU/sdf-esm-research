# Figures for 5-4 (d): neural residual (MLP) vs the linear bases of 5-4 (a)/(b) in the same identification framework.
#   fig_ident_nn_bump.png    : bottom-wall profiles a = 5/10/20/30 cm: truth, neural residual, Gaussian basis (5-4 (a) res4 / res4f), rect model
#   fig_ident_nn_summary.png : (a) estimated height, (b) bump-region RMS vs a (neural pe 5/6/7, Gaussian, M = 40), (c) closed-loop NMSE vs f
#   fig_ident_nn_obj.png     : object of unknown shape: truth, neural residual pe 3/4/5, Fourier K = 8 (5-4 (b)), box told; radial RMS; closed loop
#   stdout                   : tables incl. the a = 0 control
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS", "sans-serif"]; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; A_DIR = HERE.parent/"5-4a_wall_bump"; B_DIR = HERE.parent/"5-4b_object_shape"
def load(p): return json.loads(p.read_text()) if p.exists() else None
HEIGHTS = [5, 10, 20, 30]
nn = {a: load(HERE/f"ident_bump_nn_a{a}.json") for a in HEIGHTS}
nn5 = {a: load(HERE/f"ident_bump_nnpe5_a{a}.json") for a in HEIGHTS}; nn7 = {a: load(HERE/f"ident_bump_nnpe7_a{a}.json") for a in HEIGHTS}
nn40 = {a: load(HERE/f"ident_bump_nn_a{a}_M40.json") for a in HEIGHTS}; nn740 = {a: load(HERE/f"ident_bump_nnpe7_a{a}_M40.json") for a in HEIGHTS}
GTAG = "res4f" if (A_DIR/"ident_bump_res4f_a10.json").exists() else "res4"
ga = {a: load(A_DIR/f"ident_bump_{GTAG}_a{a}.json") for a in HEIGHTS}; ga6 = {a: load(A_DIR/f"ident_bump_res6_a{a}.json") for a in HEIGHTS}
rect = {a: load(A_DIR/f"ident_bump_rect_a{a}.json") for a in HEIGHTS}
C_NN, C_GA, C_RECT, C_NN5, C_NN7 = "#a1352d", "#2a6f8f", "0.5", "#d08a2e", "#5b2d8a"
GLAB = "ガウス基底 108 個" + ("（修正後のサンプラー）" if GTAG == "res4f" else "")

# ---------------------------------------------------------------- fig 1: profiles
fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharex=True)
for ax, a in zip(axes.ravel(), HEIGHTS):
    r = nn[a]
    if r is None: ax.set_visible(False); continue
    xs = np.array(r["xs"]); ax.plot(xs, 100*np.array(r["y_true"]), "k", lw=2.0, label="真値（凸部 ＋ 起伏 ±1 cm）")
    ax.plot(xs, 100*np.array(r["stages"][-1]["y_est"]), color=C_NN, lw=1.6, label=f"神経残差（pe 6，{r['K']} 重み）〜1000 Hz")
    if ga[a]: ax.plot(xs, 100*np.array(ga[a]["stages"][-1]["y_est"]), "--", color=C_GA, lw=1.4, label=f"{GLAB} 〜1000 Hz")
    if rect[a]: ax.plot(xs, 100*np.array(rect[a]["stages"][-1]["y_est"]), ":", color=C_RECT, lw=1.4, label="矩形モデル（凸部を無視）")
    if nn40[a]: ax.plot(xs, 100*np.array(nn40[a]["stages"][-1]["y_est"]), "-.", color=C_NN7, lw=1.2, label="神経残差，M = 40")
    ax.axhline(0, color="0.8", lw=0.6); ax.grid(alpha=0.25); ax.set_xlim(1.2, 4.0)
    ax.set_title(f"凸部の高さ {a} cm：神経 {r['stages'][-1]['height_est_cm']:.1f} cm / 凸部 RMS {r['stages'][-1]['bump_rms_mm']:.0f} mm" + (f"，ガウス {ga[a]['stages'][-1]['height_est_cm']:.1f} cm / {ga[a]['stages'][-1]['bump_rms_mm']:.0f} mm" if ga[a] else ""), fontsize=10)
    ax.set_ylabel("下壁の室内側変位 [cm]")
    if a == 10: hh, ll = ax.get_legend_handles_labels()
for ax in axes[1]: ax.set_xlabel("x [m]")
fig.suptitle("5-4 (d)：壁の凸部の同定，φ = φ_矩形(θ) ＋ g·ψ，ψ = MLP（神経残差）vs ガウス基底（M = 10，SNR 30 dB，同じ尤度・サンプラー・段階化）", fontsize=11.5)
fig.legend(hh, ll, fontsize=8.5, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0)); fig.tight_layout(rect=(0, 0.05, 1, 0.95)); fig.savefig(HERE/"fig_ident_nn_bump.png", dpi=130); print("saved fig_ident_nn_bump.png")

# ---------------------------------------------------------------- fig 2: summary
fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6))
series = [("神経残差 pe 6（最細 0.16 m），M 10", nn, C_NN, "o-"), ("神経残差 pe 5（0.31 m），M 10", nn5, C_NN5, "v--"), ("神経残差 pe 7（0.08 m），M 10", nn7, C_NN7, "^--"),
          (GLAB + "，M 10", ga, C_GA, "s-"), ("ガウス基底 0.08 m（216 個），M 40", ga6, C_GA, "D:"), ("神経残差 pe 6，M 40", nn40, C_NN, "D:"), ("神経残差 pe 7，M 40", nn740, C_NN7, "P:")]
for key, ax, ylab, title, log_ in (("height_est_cm", axes[0], "推定した高さ [cm]", "(a) 凸部の高さ", False), ("bump_rms_mm", axes[1], "凸部領域の輪郭 RMS 誤差 [mm]", "(b) 輪郭誤差", True)):
    for lab, d, c, mk in series:
        A = [a for a in HEIGHTS if d[a]]
        if A: ax.plot(A, [d[a]["stages"][-1][key] for a in A], mk, color=c, label=lab, ms=7 if "M 40" in lab else 5, mfc="none" if "M 40" in lab else c)
    if key == "bump_rms_mm" and any(rect.values()): ax.plot([a for a in HEIGHTS if rect[a]], [rect[a]["stages"][-1]["bump_rms_mm"] for a in HEIGHTS if rect[a]], "x", color=C_RECT, ms=8, label="矩形モデル")
    if not log_: ax.plot([0, 32], [0, 32], "k:", lw=1)
    else: ax.set_yscale("log")
    ax.set_xlabel("真の高さ [cm]"); ax.set_ylabel(ylab); ax.set_title(title); ax.grid(alpha=0.25, which="both")
    if "高さ" in title: ax.legend(fontsize=7.5, loc="upper left")
    else: ax.set_ylim(1.5, 900); ax.legend(fontsize=7, ncol=2, loc="upper left")
ax = axes[2]
for a, ls in ((10, "-"), (30, "--")):
    r = nn[a]
    if r is None: continue
    f = r["eval_freqs"]; ax.plot(f, r["recon_dB"]["est"], ls, color=C_NN, marker="o", label=f"神経残差（{a} cm）")
    if ga[a]: ax.plot(f, ga[a]["recon_dB"]["est"], ls, color=C_GA, marker="s", label=f"ガウス基底（{a} cm）")
    ax.plot(f, r["recon_dB"]["nobump"], ls, color="#4f9a94", marker="^", label=f"真の壁・β，凸部を無視（{a} cm）")
    ax.plot(f, r["recon_dB"]["true"], ls, color="k", lw=1, label=f"真の幾何（{a} cm）")
ax.set_xscale("log"); ax.set_xticks([100, 200, 300, 500, 700, 1000]); ax.set_xticklabels(["100", "200", "300", "500", "700", "1000"])
ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("再構成 NMSE [dB]"); ax.set_title("(c) 閉ループ：未観測点の再構成（M = 10）"); ax.grid(alpha=0.25); ax.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout(); fig.savefig(HERE/"fig_ident_nn_summary.png", dpi=130, bbox_inches="tight"); print("saved fig_ident_nn_summary.png")

# ---------------------------------------------------------------- fig 3: object
ob = {pe: load(HERE/f"ident_obj_nn_pe{pe}.json") for pe in (3, 4, 5)}; ob40 = load(HERE/"ident_obj_nn_pe4_M40.json")
fo = load(B_DIR/"ident_obj_K8k2p.json"); fo40 = load(B_DIR/"ident_obj_K8k2p_M40.json"); rb = load(B_DIR/"ident_obj_rbox.json"); rb40 = load(B_DIR/"ident_obj_rbox_M40.json"); disc = load(B_DIR/"ident_obj_disc.json")
if any(ob.values()):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4))
    ax = axes[0]; r0 = next(v for v in ob.values() if v); c = np.array(r0["obj_true"][:2]); al = np.array(r0["alpha"]); rt = np.array(r0["rho_true"])
    ax.plot(c[0] + rt*np.cos(al), c[1] + rt*np.sin(al), "k", lw=2.2, label="真値（角丸箱 0.70×0.50 m）")
    for pe, cc in ((3, C_NN5), (4, C_NN), (5, C_NN7)):
        if ob[pe]:
            for L in ob[pe]["obj_loops_est"]: L = np.array(L); ax.plot(np.r_[L[:, 0], L[0, 0]], np.r_[L[:, 1], L[0, 1]], color=cc, lw=1.4, label=f"神経残差 pe {pe}（径 RMS {ob[pe]['radial_rms_mm']:.0f} mm）" if L is ob[pe]["obj_loops_est"][0] or True else None)
    if fo:
        for L in fo["obj_loops_est"]: L = np.array(L); ax.plot(np.r_[L[:, 0], L[0, 0]], np.r_[L[:, 1], L[0, 1]], "--", color=C_GA, lw=1.4, label=f"フーリエ K = 8（5-4 (b)，{fo['radial_rms_mm']:.0f} mm）")
    if disc:
        for L in disc["obj_loops_est"]: L = np.array(L); ax.plot(np.r_[L[:, 0], L[0, 0]], np.r_[L[:, 1], L[0, 1]], ":", color=C_RECT, lw=1.2, label=f"円のまま（{disc['radial_rms_mm']:.0f} mm）")
    ax.set_aspect("equal"); ax.set_xlim(c[0] - 0.65, c[0] + 0.65); ax.set_ylim(c[1] - 0.55, c[1] + 0.55); ax.grid(alpha=0.25); ax.set_title("(a) 推定した物体の境界（M = 10）"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    h, l = ax.get_legend_handles_labels(); seen = {}; [seen.setdefault(ll, hh) for hh, ll in zip(h, l)]; ax.legend(seen.values(), seen.keys(), fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax = axes[1]; labs, vals, cols = [], [], []
    for lab, d, cc in (("円", disc, C_RECT), ("フーリエ K8", fo, C_GA), ("神経 pe 3", ob[3], C_NN5), ("神経 pe 4", ob[4], C_NN), ("神経 pe 5", ob[5], C_NN7), ("箱と教える", rb, "k"), ("フーリエ K8\nM 40", fo40, C_GA), ("神経 pe 4\nM 40", ob40, C_NN), ("箱と教える\nM 40", rb40, "k")):
        if d: labs.append(lab); vals.append(d["radial_rms_mm"]); cols.append(cc)
    ax.bar(range(len(vals)), vals, color=cols, alpha=0.85); ax.set_xticks(range(len(vals))); ax.set_xticklabels([l.replace("\n", " ") for l in labs], fontsize=8, rotation=30, ha="right"); ax.set_ylabel("径方向 RMS 誤差 [mm]"); ax.set_title("(b) 境界の誤差"); ax.grid(alpha=0.25, axis="y")
    for i, v in enumerate(vals): ax.text(i, v + 1, f"{v:.0f}", ha="center", fontsize=8)
    ax = axes[2]
    for lab, d, cc, mk in (("神経残差 pe 4", ob[4], C_NN, "o"), ("フーリエ K = 8", fo, C_GA, "s"), ("箱と教える", rb, "k", "d")):
        if d: ax.plot(d["eval_freqs"], d["recon_dB"]["est"], "-", color=cc, marker=mk, label=lab)
    if ob[4]: ax.plot(ob[4]["eval_freqs"], ob[4]["recon_dB"]["noobj"], "--", color="#4f9a94", marker="^", label="物体を無視（真の壁・β）"); ax.plot(ob[4]["eval_freqs"], ob[4]["recon_dB"]["true"], "-", color="k", lw=1, label="真の幾何")
    ax.set_xscale("log"); ax.set_xticks([100, 200, 300, 500, 700, 1000]); ax.set_xticklabels(["100", "200", "300", "500", "700", "1000"]); ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("再構成 NMSE [dB]"); ax.set_title("(c) 閉ループ（M = 10）"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.suptitle("5-4 (d)：形を教えない物体の同定，φ_物体 = |x − c| − r₀ ＋ g·ψ_MLP(u)（2 次元の神経残差）vs フーリエ径方向残差", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE/"fig_ident_nn_obj.png", dpi=130, bbox_inches="tight"); print("saved fig_ident_nn_obj.png")

# ---------------------------------------------------------------- tables
print("\nbump: a | model | wall rms | height est | bump rms | flat rms | max|beta err| | recon est (100..1000) | nobump | true | t")
for a in [0] + HEIGHTS:
    for lab, d in (("nn pe6 M10", load(HERE/f"ident_bump_nn_a{a}.json")), ("nn pe5", nn5.get(a)), ("nn pe7", nn7.get(a)), ("nn pe6 M40", nn40.get(a)), ("nn pe7 M40", nn740.get(a)), (GTAG, ga.get(a)), ("res6 M40", ga6.get(a)), ("rect", rect.get(a))):
        if not d: continue
        st = d["stages"][-1]
        print(f"{a:2d} | {lab:11s} | {d['wall_rms_mm']:5.1f} | {st['height_est_cm']:5.1f} | {st['bump_rms_mm']:5.1f} | {st['flat_rms_mm']:5.1f} | {max(d['beta_err']):.3f} | " + " ".join(f"{v:6.1f}" for v in d["recon_dB"]["est"]) + " | " + " ".join(f"{v:6.1f}" for v in d["recon_dB"]["nobump"]) + " | " + " ".join(f"{v:6.1f}" for v in d["recon_dB"]["true"]) + f" | {d['t_s']/60:.0f} min")
print("\nobject: model | wall rms | centre | radial rms / max | area | recon est | noobj | true | t")
for lab, d in (("nn pe3", ob[3]), ("nn pe4", ob[4]), ("nn pe5", ob[5]), ("nn pe4 M40", ob40), ("fourier K8k2p", fo), ("fourier M40", fo40), ("disc", disc), ("rbox", rb), ("rbox M40", rb40)):
    if not d: continue
    print(f"{lab:13s} | {d['wall_rms_mm']:5.1f} | {d['centre_err_mm']:4.0f} | {d['radial_rms_mm']:5.1f} / {d['radial_max_mm']:5.1f} | {d['area_err_pct']:+5.1f} % | " + " ".join(f"{v:6.1f}" for v in d["recon_dB"]["est"]) + " | " + " ".join(f"{v:6.1f}" for v in d["recon_dB"]["noobj"]) + " | " + " ".join(f"{v:6.1f}" for v in d["recon_dB"]["true"]) + f" | {d['t_s']/60:.0f} min")

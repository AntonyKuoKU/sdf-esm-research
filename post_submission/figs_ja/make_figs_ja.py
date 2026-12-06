# =============================================================================
# 日本語版の図（ミーティング用）。既存の JSON / 学習済み重みから 5 枚を生成する。
#   1 fig1_geometry_layer_ja.png   射影サンプリング幾何層の検証
#   2 fig2_stage1_amplification_ja.png  神経 SDF の壁面誤差 → 音場誤差
#   3 fig3_hybrid_ja.png           混合パラメータ化（L 字 + 凸部）
#   4 fig4_bump_sweep_ja.png       凸部高さ掃引
#   5 fig5_shape_gallery_ja.png    任意形状ギャラリー
# 実行:  cd NeuralSDF_ESM && .venv/bin/python figs_ja/make_figs_ja.py
# =============================================================================
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(ROOT/"lib")); 
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
import torch

for f in ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Hiragino Maru Gothic Pro"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
C_TRUE, C_SKEL, C_PURE, C_HYB, C_HYB2, C_OLD = "#1baf7a", "#6b6b6b", "#eb6834", "#2a78d6", "#e34948", "#2a78d6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11, "axes.spines.top": False, "axes.spines.right": False})
class _Find:  # results of the neural-SDF experiments live in several subfolders
    def __init__(self, base): self.base = base
    def __truediv__(self, name):
        hits = sorted(self.base.rglob(str(name))); return hits[0] if hits else self.base / name
VP, NS = ROOT/"experiments"/"00_projection_sampling", _Find(ROOT/"experiments"/"01_neural_sdf_forward")
LAM = 0.343


def ax_setup(ax, grid_axis="both"):
    ax.set_facecolor(BG); ax.grid(True, axis=grid_axis, color=GRID, lw=0.8); ax.set_axisbelow(True)


def final(J, k):
    r = J.get(k); return None if r is None else (r["checkpoints"][-1] if "checkpoints" in r else r)


# ---------------------------------------------------------------- 1. 幾何層
def fig1():
    ps = json.loads((VP/"phase_sweep.json").read_text()); es = json.loads((VP/"estimation_check.json").read_text())
    cases = [("lroom", 0.01, "L 字室, 損失 0.01"), ("lroom", 0.001, "L 字室, 損失 0.001"), ("pillar", 0.01, "柱室, 損失 0.01"), ("pillar", 0.001, "柱室, 損失 0.001")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), facecolor=BG, gridspec_kw=dict(width_ratios=[1.25, 1, 0.9]))
    # (a)
    ax = axes[0]; ax_setup(ax, "x"); y0 = np.arange(len(cases))[::-1]
    style = {"contour g=0.005": (C_OLD, "o", "従来：等値線抽出，格子幅 5 mm"), "contour g=0.0025": (C_OLD, "s", "従来：等値線抽出，格子幅 2.5 mm"),
             "proj-corner g=0.04": (C_TRUE, "D", "提案：射影サンプリング（粗格子 4 / 2 / 1 cm の 3 点が重なる）"), "proj-corner g=0.02": (C_TRUE, "D", None), "proj-corner g=0.01": (C_TRUE, "D", None)}
    for yi, (room, loss, lab) in zip(y0, cases):
        for r in ps[room][f"layers_loss{loss}"]:
            if r["layer"] not in style: continue
            c, m, _ = style[r["layer"]]; ax.plot(r["nmse_refl_dB"], yi, m, color=c, ms=11, mec=BG, mew=1.4, zorder=3)
        pc = [r["nmse_refl_dB"] for r in ps[room][f"layers_loss{loss}"] if r["layer"].startswith("proj-corner")]
        ax.annotate(f"{pc[0]:.1f}", (pc[0], yi), xytext=(0, -20), textcoords="offset points", ha="center", fontsize=10.5, color=C_TRUE, fontweight="bold")
    ax.set_yticks(y0); ax.set_yticklabels([c[2] for c in cases]); ax.set_xlabel("BVP 反射場 NMSE (dB)　← 良い")
    ax.set_title("(a) 幾何層の比較（音源間隔 λ/4，コロケーション λ/5）", loc="left")
    ax.legend(handles=[Line2D([], [], color=c, marker=m, ls="", ms=9, label=l) for k, (c, m, l) in style.items() if l], loc="lower left", frameon=False, fontsize=10)
    # (b)
    ax = axes[1]; ax_setup(ax, "y"); cols = [C_HYB, C_PURE, C_TRUE, "#eda100"]
    for (room, loss, lab), c in zip(cases, cols):
        sw = ps[room][f"phase_loss{loss}"]; st = np.array([r["stagger"] for r in sw]); v = np.array([r["nmse_refl_dB"] for r in sw])
        d = v - np.mean(v[np.abs(st) < 0.1]); ax.plot(st, d, "-o", color=c, lw=2.2, ms=6, mec=BG, mew=1, label=lab)
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks([-0.45, -0.25, 0, 0.25, 0.45])
    ax.set_xlabel("サンプリング位相（壁に沿った平行移動 / 間隔）\n0 = 壁の中央に対称，±0.5 = 点が角に乗る"); ax.set_ylabel("対称サンプリングからの NMSE 変化 (dB)")
    ax.set_title("(b) サンプリング位相の掃引", loc="left"); ax.legend(frameon=False, loc="upper center", fontsize=10)
    # (c)
    ax = axes[2]; ax_setup(ax, "y"); rng = np.random.default_rng(0)
    layers = [("contour g=0.005", C_OLD, "従来（等値線抽出）"), ("proj-corner g=0.02", C_TRUE, "提案（射影サンプリング）")]
    for i, room in enumerate(("lroom", "pillar")):
        for j, (key, c, lab) in enumerate(layers):
            x = i*3 + j; vals = np.array([s["nmse_total_dB"] for s in es[room][key]["seeds"]])
            ax.plot(x + rng.uniform(-0.18, 0.18, len(vals)), vals, "o", color=c, ms=6, alpha=0.5, mec="none", zorder=3)
            ax.hlines(np.median(vals), x - 0.32, x + 0.32, color=c, lw=3, zorder=4)
            ax.annotate(f"{np.median(vals):.1f}", (x + 0.36, np.median(vals)), fontsize=10.5, color=INK2, va="center")
    ax.set_xticks([0.5, 3.5]); ax.set_xticklabels(["L 字室", "柱室"]); ax.set_xlim(-0.8, 5.4)
    ax.set_ylabel("全音場 NMSE (dB)"); ax.set_title("(c) 推定モード\n（M=10，SNR 30 dB，20 配置；点 = 配置，線 = 中央値）", loc="left", fontsize=12)
    ax.legend(handles=[Line2D([], [], color=c, marker="o", ls="", ms=7, label=l) for _, c, l in layers], loc="upper right", frameon=False, fontsize=10)
    fig.suptitle("射影サンプリング幾何層の検証：格子幅に依存せず，従来法と同じ精度（2026-10-07）", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE/"fig1_geometry_layer_ja.png", dpi=170); plt.close(fig)


# ---------------------------------------------------------------- 2. 増幅率
def fig2():
    R = json.loads((NS/"stage1_results.json").read_text())
    rooms = ["lroom", "pillar"]; names = {"lroom": "L 字室（再入隅あり）", "pillar": "柱室（再入隅なし）"}
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG)
    mode_col = {"sdf": C_HYB, "igr": C_PURE}; wmark = {256: "o", 128: "s", 64: "^", 32: "v"}
    for j, room in enumerate(rooms):
        base = R[room]["analytic"]
        for i, (key, lab) in enumerate((("bvp_refl_dB", "BVP 反射場 NMSE (dB)"), ("est_median_dB", "推定モード 全音場 NMSE 中央値 (dB)"))):
            ax = axes[i, j]; ax_setup(ax); ax.set_xscale("log")
            ax.axhline(base[key], color=C_TRUE, lw=2.5, zorder=2)
            ax.text(0.02, base[key] + 0.8, f"解析 SDF {base[key]:.1f} dB（上限）", transform=ax.get_yaxis_transform(), fontsize=11, color=C_TRUE, ha="left", va="bottom", fontweight="bold")
            xs_, ys_ = [], []
            for k, run in R[room].items():
                if k == "analytic": continue
                mode, w = k.split("_w"); w = int(w)
                rows = [r for r in run["rows"] if "error" not in r and not r.get("oracle_corners")]
                x = [max(r["zero_rms_mm"], 1e-2) for r in rows]; y = [r[key] for r in rows]
                ax.plot(x, y, "-", color=mode_col[mode], lw=1, alpha=0.45); ax.plot(x, y, wmark[w], color=mode_col[mode], ms=8, mec=BG, mew=1.2, zorder=4)
                for r in rows:
                    if r["zero_rms_mm"] < 20: xs_.append(np.log10(r["zero_rms_mm"])); ys_.append(r[key])
            a_, b_ = np.polyfit(xs_, ys_, 1); xx = np.logspace(np.log10(0.1), np.log10(20), 20)
            ax.plot(xx, a_*np.log10(xx) + b_, "--", color=INK2, lw=1.2, zorder=2)
            ax.text(0.02, 0.97, f"破線の傾き：壁面誤差 10 倍あたり {a_:.0f} dB", transform=ax.transAxes, va="top", fontsize=11, color=INK2)
            ax.axvline(10, color=INK2, lw=0.8, ls=":"); ax.text(0.98, 0.04, "点線：EXP9（論文）の 1 cm ずれ ≈ −12.7 dB", transform=ax.transAxes, fontsize=10, color=INK2, ha="right", va="bottom")
            ax.set_xlabel("コロケーション点のゼロレベルセット偏差 RMS (mm)　= 神経 SDF の壁面誤差"); ax.set_ylabel(lab)
            ax.set_title(f"({'ab'[i]}{j+1}) {names[room]}", loc="left")
    h = [Line2D([], [], color=C_HYB, marker="o", ls="", ms=8, label="メッシュ教師あり回帰"), Line2D([], [], color=C_PURE, marker="o", ls="", ms=8, label="点群のみ（IGR）"),
         Line2D([], [], color=C_TRUE, lw=2.5, label="解析 SDF（上限）")] + [Line2D([], [], color=INK2, marker=m, ls="", ms=8, label=f"幅 {w}") for w, m in wmark.items()]
    fig.legend(handles=h, loc="lower center", ncol=7, frameon=False, fontsize=11)
    fig.suptitle("神経 SDF の壁面誤差 → 音場誤差（同じソルバ・同じ幾何層。各線は 1 回の学習の checkpoint 100…8000）\n→ 音場誤差は壁面誤差だけで決まり，論文水準には 0.1〜0.2 mm（λ/2000）が必要（2026-10-08）",
                 x=0.01, ha="left", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.92)); fig.savefig(HERE/"fig2_stage1_amplification_ja.png", dpi=170); plt.close(fig)


# ---------------------------------------------------------------- 3. 混合
def load_net(R, J, key, nf):
    from neural_sdf import SDFNet, NeuralSDF
    from hybrid_sdf import HybridSDF
    bbox = R["bbox"]; lo = np.array(bbox[:2]) - 0.5; hi = np.array(bbox[2:]) + 0.5; center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
    row = J[key]; pe = row.get("pe", 0)
    if key.startswith("pure"): m = SDFNet(row.get("width", 128), 4, pe=pe)
    else: m = HybridSDF(R["csg_torch"](), R["csg_corners"], center, scale, r0=row.get("r0", 0.15), width=row.get("width", 128), gate=row.get("gate", "nogate" not in key), pe=pe)
    m.load_state_dict(torch.load(nf)); m.double(); return NeuralSDF(m, center, scale)


def fig3():
    from rooms_hybrid import make_lroom_bump
    name = "lroom_bump_x2.8_a0.1_W0.4"; J = json.loads((NS/f"hybrid_{name}.json").read_text())["rows"]; R = make_lroom_bump()
    order = [("true", "厳密な多角形 SDF（上限）", C_TRUE), ("csg-only", "CSG 骨格のみ（凸部を無視）", C_SKEL), ("pure-igr", "純粋な神経 SDF（IGR）", C_PURE),
             ("hybrid", "混合：骨格 + ゲート付き残差", C_HYB), ("hybrid-band", "混合 + 法線方向レイ教師", "#eda100"), ("hybrid-band_pe5", "混合 + レイ教師 + 位置符号化（最終）", C_HYB2)]
    fig = plt.figure(figsize=(17, 10), facecolor=BG); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, 0]); ax_setup(ax, "x"); ys = []
    for i, (k, lab, c) in enumerate(order):
        r = final(J, k); y = len(order) - i; ys.append((y, lab))
        ax.plot(r["bvp_refl_dB"], y + 0.13, "o", color=c, ms=11, mec=BG, mew=1.2); ax.plot(r["est_median_dB"], y - 0.13, "s", color=c, ms=10, mec=BG, mew=1.2)
        ax.annotate(f"{r['bvp_refl_dB']:.1f}", (r["bvp_refl_dB"], y + 0.13), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10, color=INK2)
        ax.annotate(f"{r['est_median_dB']:.1f}", (r["est_median_dB"], y - 0.13), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=10, color=INK2)
    ax.set_yticks([y for y, _ in ys]); ax.set_yticklabels([l for _, l in ys], fontsize=11); ax.set_xlabel("NMSE (dB)　← 良い")
    ax.set_title("(a) 音場誤差　● BVP 反射場　■ 推定モード中央値", loc="left")
    ax = fig.add_subplot(gs[0, 1:]); ax_setup(ax, "y"); ax.set_yscale("log")
    zn = [("bump", "凸部の壁"), ("corner", "再入隅 30 cm 以内"), ("rest", "その他の壁"), ("offset", "オフセット面 (φ=δ)")]; xs = np.arange(len(zn)); wbar = 0.16; k_ = 0
    for k, lab, c in order[1:]:
        r = final(J, k); v = [max((r["zones"][z]["zero_rms_mm"] if z != "offset" else r["offset_rms_mm"]) or 1e-3, 1e-3) for z, _ in zn]
        ax.bar(xs + (k_ - 2.0)*wbar, v, wbar*0.9, color=c, label=lab); k_ += 1
        for x_, v_ in zip(xs + (k_ - 3.0)*wbar, v): ax.annotate(f"{v_:.2f}" if v_ < 10 else f"{v_:.0f}", (x_, v_), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l in zn]); ax.set_ylim(1e-3, 3e3); ax.set_ylabel("ゼロレベルセット偏差 RMS (mm)"); ax.set_title("(b) 幾何誤差（領域別）", loc="left"); ax.legend(frameon=False, loc="upper center", fontsize=10, ncol=3)
    nets = {k: (load_net(R, J, k, NS/f"net_{name}_{k}.pt"), lab, c) for k, lab, c in order[2:] if (NS/f"net_{name}_{k}.pt").exists() and k in ("pure-igr", "hybrid", "hybrid-band_pe5")}
    sdf_true = R["sdf"](); A = dict(x0=2.8, a=0.1, W=0.4)
    for j, (title, xlim, ylim) in enumerate([("(c) 再入隅付近のゼロレベルセット", (1.9, 2.1), (2.9, 3.1)), ("(d) 凸部付近のゼロレベルセット", (2.3, 3.3), (-0.05, 0.2))]):
        ax = fig.add_subplot(gs[1, j]); ax.set_facecolor(BG); ax.set_aspect("equal"); ax.set_title(title, loc="left")
        X, Y = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300)); P = np.stack([X.ravel(), Y.ravel()], 1)
        ax.contour(X, Y, sdf_true(P).reshape(X.shape), levels=[0], colors=[C_TRUE], linewidths=3)
        for k, (ns, lab, c) in nets.items(): ax.contour(X, Y, ns.sdf(P).reshape(X.shape), levels=[0], colors=[c], linewidths=2)
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.legend(handles=[Line2D([], [], color=C_TRUE, lw=3, label="真の壁")] + [Line2D([], [], color=c, lw=2, label=lab) for k, (ns, lab, c) in nets.items()], frameon=False, fontsize=10, loc="upper right" if j == 0 else "upper left")
    ax = fig.add_subplot(gs[1, 2]); ax.set_facecolor(BG); ax.set_aspect("equal"); ax.set_title("(e) 部屋と凸部\n（高さ 10 cm，半幅 40 cm）", loc="left")
    o = R["outline"]; ax.plot(np.r_[o[:, 0], o[0, 0]], np.r_[o[:, 1], o[0, 1]], color=C_TRUE, lw=2.5); ax.plot(*R["src"], "*", color=INK, ms=14)
    ax.add_patch(plt.Rectangle((1.9, 2.9), 0.2, 0.2, fill=False, ec=INK2, ls=":", lw=1.5)); ax.add_patch(plt.Rectangle((2.3, -0.05), 1.0, 0.25, fill=False, ec=INK2, ls=":", lw=1.5))
    ax.text(2.1, 3.15, "(c)", fontsize=11, color=INK2); ax.text(3.35, 0.05, "(d)", fontsize=11, color=INK2)
    ax.set_xlim(-0.3, 4.3); ax.set_ylim(-0.3, 6.3); ax.set_xlabel("x (m)")
    fig.suptitle("混合パラメータ化（CSG 骨格 + ゲート付き神経残差）：L 字室 + 滑らかな壁面凸部。学習は壁面点群と法線のみ（2026-10-09）", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(HERE/"fig3_hybrid_ja.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------- 4. 掃引
def fig4():
    A = [0.02, 0.05, 0.1, 0.2]
    variants = [("true", "厳密な SDF（上限）", C_TRUE, "o"), ("csg-only", "CSG 骨格（凸部を無視）", C_SKEL, "x"), ("pure-igr", "純粋な神経 SDF", C_PURE, "s"), ("hybrid-band_pe5", "混合（最終レシピ）", C_HYB2, "D")]
    data = {}
    for a in A:
        J = json.loads((NS/f"hybrid_lroom_bump_x2.8_a{a}_W0.4.json").read_text())["rows"]; rows = {}
        for k, *_ in variants:
            r = J.get(k) or J.get(k + "_pe5"); rows[k] = r["checkpoints"][-1] if "checkpoints" in r else r
        data[a] = rows
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), facecolor=BG)
    for ax in axes:
        ax_setup(ax); ax.set_xscale("log"); ax.set_xticks([2, 5, 10, 20]); ax.set_xticklabels(["2", "5", "10", "20"]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("凸部の高さ a (cm)　［半幅 40 cm 固定，1 kHz，λ = 34 cm］")
    for i, (key, lab) in enumerate((("bvp_refl_dB", "BVP 反射場 NMSE (dB)"), ("est_median_dB", "推定モード 全音場 NMSE 中央値 (dB)"))):
        ax = axes[i]
        for k, vl, c, m in variants:
            xs = [a*100 for a in A]; ys = [data[a][k][key] for a in A]
            ax.plot(xs, ys, "-", color=c, lw=2.2, marker=m, ms=9, mfc=c if m != "x" else None, mec=BG if m != "x" else c, mew=1.2 if m != "x" else 2.5, label=vl)
            for x_, y_ in zip(xs, ys): ax.annotate(f"{y_:.1f}", (x_, y_), xytext=(0, 7 if k != "csg-only" else -14), textcoords="offset points", ha="center", fontsize=9.5, color=c)
        ax.set_ylabel(lab); ax.set_title(f"({'ab'[i]}) 音場誤差 vs 凸部高さ", loc="left")
        ax2 = ax.secondary_xaxis("top", functions=(lambda x: x/100/LAM, lambda r: r*LAM*100)); ax2.set_xlabel("a / λ", fontsize=10); ax2.set_xticks([0.05, 0.1, 0.2, 0.5]); ax2.set_xticklabels(["0.05", "0.1", "0.2", "0.5"]); ax2.xaxis.set_minor_formatter(plt.NullFormatter()); ax2.tick_params(labelsize=9)
    axes[0].legend(frameon=False, loc="center right", fontsize=10.5)
    ax = axes[2]; ax.set_yscale("log")
    for k, vl, c, m in variants[2:]:
        xs = [a*100 for a in A]; ax.plot(xs, [data[a][k]["zones"]["bump"]["zero_rms_mm"] for a in A], "-", color=c, lw=2.2, marker=m, ms=9, mfc=c, mec=BG, mew=1.2, label=vl + "：凸部の壁面誤差")
        ax.plot(xs, [data[a][k]["offset_rms_mm"] for a in A], "--", color=c, lw=1.6, marker=m, ms=6, mfc=BG, mec=c, mew=1.2, label=vl + "：オフセット面誤差")
    ax.plot([a*100 for a in A], [data[a]["csg-only"]["zones"]["bump"]["zero_rms_mm"] for a in A], ":", color=C_SKEL, lw=1.6, marker="x", ms=9, mew=2.5, label="骨格：凸部の壁面誤差（= 凸部そのもの）")
    ax.set_ylabel("壁面 / オフセット面 偏差 RMS (mm)"); ax.set_title("(c) 幾何誤差 vs 凸部高さ", loc="left"); ax.legend(frameon=False, loc="center left", fontsize=9.5)
    fig.suptitle("凸部高さの掃引（第 3 段階の雛形）：2 cm（λ/17）の凸部でも無視すると推定で 14 dB 失う。混合は全高さで厳密解に追従（2026-10-09）", x=0.01, ha="left", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(HERE/"fig4_bump_sweep_ja.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------- 5. ギャラリー
def fig5():
    from rooms_hybrid import ROOM_MAKERS
    from geometry_sdf_proj import SDFGeometryProj
    ROOMS = [("lroom_bump", "L 字室 + 滑らかな凸部\n［混合］", "hybrid_lroom_bump_x2.8_a0.1_W0.4.json", "net_lroom_bump_x2.8_a0.1_W0.4_{v}.pt", "hybrid-band_pe5"),
             ("curved", "弓なりの壁 + 自由曲線の壁\n［純粋な神経 SDF］", "shape_curved_bow-0.15_amp0.08.json", "net_curved_bow-0.15_amp0.08_{v}.pt", "pure-igr"),
             ("starpillar_big", "三葉形の柱（骨格は外枠のみ）\n［純粋な神経 SDF］", "shape_starpillar_r0.45_a0.04_0.0.json", "net_starpillar_r0.45_a0.04_0.0_{v}.pt", "pure-igr"),
             ("lroom_skel", "L 字室，骨格の寸法が 10 % 誤り\n［混合：失敗例］", "shape_lroom_skel1.1.json", "net_lroom_skel1.1_{v}.pt", "hybrid-band")]
    n = len(ROOMS); fig, axes = plt.subplots(2, n, figsize=(5.2*n, 11.5), facecolor=BG)
    for j, (key, title, jf, nf, hv) in enumerate(ROOMS):
        R = ROOM_MAKERS[key](); J = json.loads((NS/jf).read_text())["rows"]
        bbox = R["bbox"]; lo = np.array(bbox[:2]) - 0.5; hi = np.array(bbox[2:]) + 0.5
        ns = load_net(R, J, hv, NS/nf.format(v=hv)); fin = final(J, hv); sdf_true = R["sdf"]()
        ax = axes[0, j]; ax.set_facecolor(BG); ax.set_aspect("equal")
        X, Y = np.meshgrid(np.linspace(lo[0], hi[0], 260), np.linspace(lo[1], hi[1], 360)); P = np.stack([X.ravel(), Y.ravel()], 1); PH = ns.sdf(P).reshape(X.shape)
        ax.imshow(PH, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]], cmap="RdBu_r", vmin=-1.0, vmax=1.0, alpha=0.85)
        ax.contour(X, Y, PH, levels=np.arange(-1.0, 1.01, 0.25), colors="#ffffff", linewidths=0.6, alpha=0.9)
        o = R["outline"]; ax.plot(np.r_[o[:, 0], o[0, 0]], np.r_[o[:, 1], o[0, 1]], color=C_TRUE, lw=2.4)
        for h in R.get("holes", []): ax.plot(np.r_[h[:, 0], h[0, 0]], np.r_[h[:, 1], h[0, 1]], color=C_TRUE, lw=2.4)
        ax.contour(X, Y, PH, levels=[0], colors=[C_HYB2], linewidths=1.3, linestyles="--")
        ax.contour(X, Y, R["csg"]()(P).reshape(X.shape), levels=[0], colors=[INK2], linewidths=1.0, linestyles=":")
        ax.plot(*R["src"], "*", color=INK, ms=12); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_title(f"({'abcd'[j]}) {title}", loc="left", fontsize=12.5)
        if j == 0: ax.set_ylabel("学習した φ 場 (m)，白線 = 25 cm ごとの等値線")
        ax = axes[1, j]; ax.set_facecolor(BG); ax.set_aspect("equal")
        g = SDFGeometryProj(ns.sdf, bbox, grad_fn=ns.grad); lc = None
        for ln in g.oriented_loops(0.0):
            e = np.abs(sdf_true(ln))*1e3; seg = np.stack([ln, np.roll(ln, -1, axis=0)], 1)
            lc = LineCollection(seg, cmap="magma_r", norm=matplotlib.colors.LogNorm(vmin=0.01, vmax=100), linewidths=3.2); lc.set_array(0.5*(e + np.roll(e, -1))); ax.add_collection(lc)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); cb = fig.colorbar(lc, ax=ax, shrink=0.65, pad=0.02); cb.set_label("学習したゼロレベルセットと真の壁の距離 (mm)", fontsize=9.5)
        pu = final(J, "pure-igr") or final(J, "pure-igr_pe5"); hy = final(J, "hybrid-band_pe5") or final(J, "hybrid-band"); tr = final(J, "true"); cs = final(J, "csg-only")
        fmt = lambda r: "—" if r is None else f"{r['bvp_refl_dB']:.1f} / {r['est_median_dB']:.1f}"
        txt = (f"壁面誤差 RMS {fin['zero_rms_mm']:.2f} / 最大 {fin['zero_max_mm']:.1f} mm\n" f"BVP / 推定 (dB)\n  厳密 {fmt(tr)}　骨格 {fmt(cs)}\n  純粋 {fmt(pu)}　混合 {fmt(hy)}")
        if fin["corners"] and len(fin["corners"]) <= 2: c = fin["corners"][0]; txt += f"\n再入隅 {c['alpha_deg']:.0f}°，位置誤差 {c['pos_err_mm']:.0f} mm"
        elif fin["corners"]: txt += f"\n偽の角 {len(fin['corners'])} 個（偽の壁）"
        ax.text(0.03, 0.03, txt, transform=ax.transAxes, fontsize=9.5, va="bottom", ha="left", bbox=dict(boxstyle="round", fc="#ffffff", ec="none", alpha=0.9))
        if j == 0: ax.set_ylabel("学習したゼロレベルセット，色 = 真の壁からの距離")
    fig.legend(handles=[Line2D([], [], color=C_TRUE, lw=2.4, label="真の形状"), Line2D([], [], color=C_HYB2, lw=1.3, ls="--", label="学習したゼロレベルセット"),
                        Line2D([], [], color=INK2, lw=1.0, ls=":", label="CSG 骨格（ゲートは骨格の角に固定）"), Line2D([], [], color=INK, marker="*", ls="", ms=12, label="音源")],
               loc="lower center", ncol=4, frameon=False, fontsize=11)
    fig.suptitle("SDF は任意形状を表現できるか：壁面点群と法線のみで学習した神経 SDF（純粋 / 混合），同じソルバで評価（2026-10-13）\n上段：学習した φ 場（壁から ±10 cm の帯で教師あり，ソルバが使うのもこの帯）　下段：ゼロレベルセットと真の壁の偏差",
                 x=0.01, ha="left", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93)); fig.savefig(HERE/"fig5_shape_gallery_ja.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(); print("saved", f.__name__, flush=True)

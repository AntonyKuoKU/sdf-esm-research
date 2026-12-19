# Figures for 5.2 robustness: object start error 5 / 10 / 20 / 30 cm x seeds, rectangle + 2 objects (centres only).
#   fig_ident_robust_traj.png    : one panel per start error; truth, start -> estimate of the two object centres and the walls, per seed
#   fig_ident_robust_summary.png : (a) final object centre error vs start error; (b) wall RMS and |beta err|; (c) closed-loop NMSE (mean over f) vs start error
# argv[1:] = start errors in cm (default 5 10 20 30); seeds = whatever ident_robust_e{E}_s*.json exist
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, re, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS", "sans-serif"]; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
ERRS = [int(e) for e in sys.argv[1:]] or [5, 10, 20, 30]
runs = {}
for f in sorted(HERE.glob("ident_robust_e*_s*.json")):
    m = re.match(r"ident_robust_e(\d+)_s(\d+)\.json", f.name); e, s = int(m[1]), int(m[2])
    if e in ERRS: runs[(e, s)] = json.loads(f.read_text())
ERRS = [e for e in ERRS if any(k[0] == e for k in runs)]; SEEDS = sorted({k[1] for k in runs})
SC = ["#2a6f8f", "#d08a2e", "#a1352d", "#4f9a94", "#5b2d8a"]; MK = {"disc": "o", "rbox": "s"}
def closed(L): L = np.asarray(L); return np.vstack([L, L[:1]])
def rect(th): x0, y0, x1, y1 = th; return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
def draw_obj(ax, k, p, **kw):
    if k == "disc": t = np.linspace(0, 2*np.pi, 100); ax.plot(p[0] + p[2]*np.cos(t), p[1] + p[2]*np.sin(t), **kw)
    else: ax.plot(*closed([[p[0]-p[2], p[1]-p[3]], [p[0]+p[2], p[1]-p[3]], [p[0]+p[2], p[1]+p[3]], [p[0]-p[2], p[1]+p[3]]]).T, **kw)

# ---------------------------------------------------------------- trajectories
n = len(ERRS); nc = n if n <= 4 else (n + 1)//2; nr = (n + nc - 1)//nc
fig, axes = plt.subplots(nr, nc, figsize=(4.3*nc, 4.3*nr + 1.1), squeeze=False); axes = axes.ravel()
for ax in axes[n:]: ax.axis("off")
for ax, e in zip(axes, ERRS):
    r0 = next(runs[k] for k in runs if k[0] == e)
    ax.plot(*closed(rect(r0["theta_true"])).T, "k", lw=1.8)
    for k, p in r0["objs_true"]: draw_obj(ax, k, p, color="k", lw=1.8)
    for s in SEEDS:
        if (e, s) not in runs: continue
        r = runs[(e, s)]; col = SC[s % len(SC)]
        ax.plot(*closed(rect(r["theta0"])).T, ":", color=col, lw=1.0); ax.plot(*closed(rect(r["theta"])).T, "-", color=col, lw=1.0, alpha=0.9)
        for (k, p0), (_, p1), (_, pt) in zip(r["objs0"], r["objs"], r["objs_true"]):
            draw_obj(ax, k, p0, color=col, lw=0.8, ls=":")
            ax.annotate("", xy=p1[:2], xytext=p0[:2], arrowprops=dict(arrowstyle="->", color=col, lw=1.3, shrinkA=0, shrinkB=0))
            ax.plot(p1[0], p1[1], MK[k], color=col, ms=5, mfc="none", mew=1.3)
        ax.plot(*np.array(r["mics"]).T, "x", color=col, ms=4, mew=0.8, alpha=0.5)
    ax.set_aspect("equal"); ax.set_xlim(-0.25, 5.25); ax.set_ylim(-0.25, 4.25); ax.set_title(f"物体の開始ずれ {e} cm", fontsize=11); ax.set_xlabel("x [m]")
    if list(axes).index(ax) % nc == 0: ax.set_ylabel("y [m]")
    ax.grid(alpha=0.25)
H = [Line2D([], [], color="k", lw=1.8, label="真値（壁の起伏 ±1 cm，物体 2）")] + [Line2D([], [], color=SC[s % len(SC)], lw=1.2, label=f"seed {s}") for s in SEEDS] + \
    [Line2D([], [], color="0.4", ls=":", lw=1.0, label="開始（点線）"), Line2D([], [], color="0.4", lw=1.0, label="推定（実線），矢印 = 物体中心の開始 → 推定"), Line2D([], [], color="0.4", marker="x", ls="none", label="マイク（M = 10）")]
fig.legend(handles=H, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0)); fig.tight_layout(rect=(0, 1.0/(4.3*nr + 1.1), 1, 1))
fig.savefig(HERE/"fig_ident_robust_traj.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- summary
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
ax = axes[0]
for s in SEEDS:
    for k, kind in enumerate(("disc", "rbox")):
        xs = [e for e in ERRS if (e, s) in runs]; ys = [runs[(e, s)]["obj_centre_err_mm"][k] for e in xs]; xs0 = [runs[(e, s)]["obj_start_err_mm"][k]/10 for e in xs]
        ax.plot(xs0, ys, MK[kind], color=SC[s % len(SC)], ms=6, mfc="none" if kind == "rbox" else SC[s % len(SC)], mew=1.3, ls="none")
for k, kind in enumerate(("disc", "rbox")):
    med = [np.median([runs[(e, s)]["obj_centre_err_mm"][k] for s in SEEDS if (e, s) in runs]) for e in ERRS]; ax.plot(ERRS, med, "-" if kind == "disc" else "--", color="0.3", lw=1.2)
ax.plot([4, 32], [40, 320], ":", color="0.6", lw=1); ax.text(11, 75, "開始ずれそのまま", fontsize=8, color="0.5", rotation=33)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(ERRS); ax.set_xticklabels([str(e) for e in ERRS]); ax.set_yticks([1, 2, 5, 10, 20, 50, 100, 200]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100", "200"]); ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("物体中心の開始ずれ [cm]"); ax.set_ylabel("推定後の中心誤差 [mm]"); ax.set_title("(a) 物体の位置", fontsize=11); ax.grid(alpha=0.3, which="both")
ax.legend(handles=[Line2D([], [], marker="o", color="0.3", ls="-", label="円柱（中央値）"), Line2D([], [], marker="s", color="0.3", mfc="none", ls="--", label="角丸の箱（中央値）")] + [Line2D([], [], marker="o", color=SC[s % len(SC)], ls="none", label=f"seed {s}") for s in SEEDS], fontsize=8, loc="upper left")
ax = axes[1]; ax2 = ax.twinx()
for s in SEEDS:
    xs = [e for e in ERRS if (e, s) in runs]
    ax.plot(xs, [runs[(e, s)]["wall_rms_mm"] for e in xs], "o-", color=SC[s % len(SC)], ms=5, lw=1.0)
    ax2.plot(xs, [max(runs[(e, s)]["beta_err"]) for e in xs], "^--", color=SC[s % len(SC)], ms=5, lw=1.0, mfc="none")
ax.set_xscale("log"); ax.set_xticks(ERRS); ax.set_xticklabels([str(e) for e in ERRS]); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_ylim(0, max(12, 1.1*max(r["wall_rms_mm"] for r in runs.values())))
ax.set_xlabel("物体中心の開始ずれ [cm]"); ax.set_ylabel("壁位置 RMS 誤差 [mm]（●）"); ax2.set_ylabel("max |Δβ|（△）"); ax2.set_ylim(0, max(0.05, 1.1*max(max(r["beta_err"]) for r in runs.values())))
ax.set_title("(b) 壁とアドミタンス（壁の開始 ±5〜10 cm）", fontsize=11); ax.grid(alpha=0.3)
ax = axes[2]; LAB = dict(est="推定した部屋", start="開始の部屋", flat_trueobj="平らな矩形 ＋ 真の物体・β", true="真値（起伏込み）"); LS = dict(est="-", start=":", flat_trueobj="--", true="-.")
for name in ("true", "flat_trueobj", "est", "start"):
    for s in SEEDS:
        xs = [e for e in ERRS if (e, s) in runs]; ax.plot(xs, [np.mean(runs[(e, s)]["recon_dB"][name]) for e in xs], LS[name], color=SC[s % len(SC)], lw=1.2 if name == "est" else 0.9, marker="o" if name == "est" else None, ms=4, alpha=0.9 if name in ("est", "start") else 0.6)
ax.set_xscale("log"); ax.set_xticks(ERRS); ax.set_xticklabels([str(e) for e in ERRS]); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlabel("物体中心の開始ずれ [cm]"); ax.set_ylabel("再構成 NMSE（100〜1000 Hz の平均）[dB]"); ax.set_ylim(-50, 2)
ax.set_title("(c) 閉ループ", fontsize=11); ax.grid(alpha=0.3)
ax.legend(handles=[Line2D([], [], color="0.3", ls=LS[k], marker="o" if k == "est" else None, ms=4, label=LAB[k]) for k in ("est", "flat_trueobj", "true", "start")], fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(HERE/"fig_ident_robust_summary.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- table
print("start_cm seed | obj start mm (disc, rbox) -> final mm | wall rms mm | max|dbeta| | recon est / start / flat+trueobj / true (mean dB; at 1000 Hz) | min")
for e in ERRS:
    for s in SEEDS:
        if (e, s) not in runs: continue
        r = runs[(e, s)]; R = r["recon_dB"]; f1 = r["eval_freqs"].index(1000.0)
        print(f"{e:8d} {s:4d} | {r['obj_start_err_mm'][0]:5.0f} {r['obj_start_err_mm'][1]:5.0f} -> {r['obj_centre_err_mm'][0]:5.1f} {r['obj_centre_err_mm'][1]:5.1f} | {r['wall_rms_mm']:5.1f} | {max(r['beta_err']):.3f} | "
              + " / ".join(f"{np.mean(R[k]):6.1f} ({R[k][f1]:6.1f})" for k in ("est", "start", "flat_trueobj", "true")) + f" | {r['t_s']/60:4.0f}")

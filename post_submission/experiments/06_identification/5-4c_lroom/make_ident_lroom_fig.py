# Figures for 5-4 (c): L-shaped room (6 wall coordinates + 6 per-wall admittances) identified from M microphones.
#   fig_ident_lroom_outlines.png : top = whole room (truth / start / estimate per stage), bottom = zoom on the re-entrant corner; one column per run
#   fig_ident_lroom_summary.png  : (a) wall RMS and corner error vs f_max of the stage; (b) closed-loop reconstruction NMSE vs f
# argv[1:] = run tags (default: _M10 _M40 _M10_objs _M40_objs, missing files skipped); "_nowedge" tags = identification without the wedge basis (diagnostic)
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS", "sans-serif"]; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
TAGS = sys.argv[1:] or ["_M10", "_M40", "_M10_objs", "_M40_objs"]
load = lambda t: json.loads((HERE/f"ident_lroom{t}.json").read_text()) if (HERE/f"ident_lroom{t}.json").exists() else None
res = {t: load(t) for t in TAGS if load(t)}; TAGS = list(res)
NW = {t + "_nowedge": load(t + "_nowedge") for t in TAGS[:1] if load(t + "_nowedge")}      # ONE diagnostic run without the wedge basis (first tag) -> summary only
res.update(NW); STAGS = TAGS + list(NW); LAB = lambda t, r: f"M = {r['args']['M']}" + ("，物体 2 個（位置 20 cm ずれから）" if r["args"]["objs"] else "，物体なし") + ("，楔なし" if "nowedge" in t else "")
SLB = lambda t, r: f"M {r['args']['M']}" + ("・物体 2" if r["args"]["objs"] else "") + ("・楔なし" if "nowedge" in t else "")      # short label for the summary legends
COL = ["#2a6f8f", "#4f9a94", "#d08a2e", "#a1352d", "#5b2d8a"]; SLAB = lambda st: f"〜{int(max(st['freqs']))} Hz"
def closed(L): L = np.asarray(L); return np.vstack([L, L[:1]])
def verts(th): x0, y0, x1, y1, cx, cy = th; return np.array([[x0, y0], [x1, y0], [x1, cy], [cx, cy], [cx, y1], [x0, y1]])

n = len(TAGS); fig, axes = plt.subplots(2, n, figsize=(4.0*n, 9.2), squeeze=False)
for j, t in enumerate(TAGS):
    r = res[t]; tt = np.array(r["theta_true"]); c = tt[4:6]
    for row, (ax, zoom) in enumerate(zip(axes[:, j], (False, True))):
        ax.plot(*closed(r["outline_true"]).T, "k", lw=2.0, label="真値（壁の起伏 ±1 cm）")
        for k, p in r["objs_true"]:
            if k == "disc": th_ = np.linspace(0, 2*np.pi, 100); ax.plot(p[0] + p[2]*np.cos(th_), p[1] + p[2]*np.sin(th_), "k", lw=2.0)
            else: ax.plot(*closed([[p[0]-p[2], p[1]-p[3]], [p[0]+p[2], p[1]-p[3]], [p[0]+p[2], p[1]+p[3]], [p[0]-p[2], p[1]+p[3]]]).T, "k", lw=2.0)
        ax.plot(*closed(verts(r["theta0"])).T, ":", color="0.45", lw=1.3, label="開始（各壁 ±5〜10 cm）")
        for st, col in zip(r["stages"], COL[-len(r["stages"]):]):
            for L in st["loops"]: ax.plot(*closed(L).T, color=col, lw=1.2, label=f"推定 {SLAB(st)}")
        ax.plot(*np.array(r["mics"]).T, "x", color="0.6", ms=4, mew=0.8, label="マイク"); ax.set_aspect("equal"); ax.grid(alpha=0.25)
        if zoom: ax.set_xlim(c[0] - 0.35, c[0] + 0.35); ax.set_ylim(c[1] - 0.35, c[1] + 0.35); ax.set_title("凹角の拡大", fontsize=10)
        else: ax.set_xlim(-0.4, 4.4); ax.set_ylim(-0.4, 6.4); ax.set_title(f"{LAB(t, r)}\n壁 RMS {r['wall_rms_mm']:.1f} mm，凹角 {r['corner_err_mm']:.1f} mm", fontsize=10)
        ax.set_xlabel("x [m]")
    axes[0, j].set_ylabel("y [m]"); axes[1, j].set_ylabel("y [m]")
h, l = axes[0, 0].get_legend_handles_labels(); seen = {}; [seen.setdefault(ll, hh) for hh, ll in zip(h, l)]
fig.legend(seen.values(), seen.keys(), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=9, frameon=False)
fig.suptitle("L 形の部屋の同定（6 壁座標 + 各壁の β，SNR 30 dB，低周波周辺尤度 + 周波数段階化）", fontsize=12)
fig.tight_layout(rect=(0, 0.07, 1, 0.96), h_pad=2.5); fig.savefig(HERE/"fig_ident_lroom_outlines.png", dpi=160); print("saved outlines")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.6))
MC = {"_M10": "#2a6f8f", "_M40": "#a1352d", "_M10_objs": "#4f9a94", "_M40_objs": "#d08a2e", "_M10_nowedge": "#7fa6b8", "_M40_nowedge": "#d09a96", "_M10_objs_nowedge": "#9fc9c5", "_M40_objs_nowedge": "#e8c48f"}
for t in STAGS:
    r = res[t]; col = MC.get(t, "0.3"); fm = [max(st["freqs"]) for st in r["stages"]]
    a1.plot(fm, [st["wall_rms_mm"] for st in r["stages"]], "o-", color=col, label=f"壁 RMS，{SLB(t, r)}")
    a1.plot(fm, [st["corner_err_mm"] for st in r["stages"]], "s--", color=col, alpha=0.8, label=f"凹角，{SLB(t, r)}")
a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xticks([200, 300, 500, 1000]); a1.set_xticklabels(["200", "300", "500", "1000"]); a1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a1.set_yticks([3, 5, 10, 20, 30, 50, 100]); a1.set_yticklabels(["3", "5", "10", "20", "30", "50", "100"]); a1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a1.set_xlabel("使った最高周波数 f_max [Hz]"); a1.set_ylabel("誤差 [mm]"); a1.grid(alpha=0.3, which="both"); a1.set_title("(a) 壁 RMS（●）・凹角の位置誤差（■）vs 使った帯域"); a1.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
r0 = res[TAGS[0]]; f = r0["eval_freqs"]
for t in STAGS: a2.plot(f, res[t]["recon_dB"]["est"], "o-" if t in TAGS else "o--", color=MC.get(t, "0.3"), label=f"推定，{SLB(t, res[t])}")
a2.plot(f, r0["recon_dB"]["rect"], "s--", color="0.3", label="外形 4×6 の矩形だけ（凹みを知らない）"); a2.plot(f, r0["recon_dB"]["start"], "^:", color="0.6", label="開始値のまま")
for t in [x for x in TAGS if not res[x]["args"]["objs"]]: a2.plot(f, res[t]["recon_dB"]["true"], "-", color=MC.get(t, "k"), lw=2, alpha=0.45, label=f"真の幾何，M {res[t]['args']['M']}")
a2.set_xscale("log"); a2.set_xticks(f); a2.set_xticklabels([str(int(x)) for x in f]); a2.set_xlabel("周波数 [Hz]"); a2.set_ylabel("未観測点の再構成 NMSE [dB]"); a2.grid(alpha=0.3, which="both")
a2.set_title("(b) 閉ループ：同定した幾何で音場を推定"); a2.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(HERE/"fig_ident_lroom_summary.png", dpi=160); print("saved summary")
for t in STAGS:
    r = res[t]; print(f"{t:10s} walls rms {r['wall_rms_mm']:5.1f} mm {np.round(r['wall_err_mm'],1)} | corner {r['corner_err_mm']:5.1f} mm | beta {np.round(r['beta_err'],3)} | obj {np.round(r['obj_centre_err_mm'],0)} | per stage {[round(st['wall_rms_mm'],1) for st in r['stages']]} | recon est {np.round(r['recon_dB']['est'],1)} rect {np.round(r['recon_dB']['rect'],1)} true {np.round(r['recon_dB']['true'],1)} | {r['t_s']/60:.0f} min")

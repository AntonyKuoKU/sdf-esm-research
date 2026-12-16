# Figures for 5-4 (e): dents and two-wall features (ident_feat_*.json -> fig_feat_dent.png, fig_feat_two.png) + result table.
# Per run (one row): the room (true / start / identified outline, source, mics), the inward-displacement profile of the bottom wall
# and of the right wall (true vs identified), and the reconstruction NMSE at unobserved points.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
WNAME = ["下の壁", "右の壁", "上の壁", "左の壁"]
def load(tag):
    f = HERE/f"ident_feat_{tag}.json"; return json.loads(f.read_text()) if f.exists() else None
def closed(o): o = np.asarray(o); return np.vstack([o, o[:1]]).T
def desc(r): return "，".join(f"{WNAME[int(w)]}に{'凸部' if a > 0 else '凹み'} {abs(100*a):.0f} cm" for w, s0, W, a in r["feats"])
def draw(runs, fname, title):
    runs = [(t, r) for t, r in runs if r is not None]
    if not runs: return
    fig, axes = plt.subplots(len(runs), 4, figsize=(19, 4.3*len(runs)), gridspec_kw=dict(width_ratios=[1.05, 1.15, 1.15, 1.0]), squeeze=False)
    fig.suptitle(title, fontsize=13)
    for row, (tag, r) in enumerate(runs):
        M = r["args"]["M"]; fin = r["final"]; P = fin["profiles"]; th0 = r["theta0"]
        ax = axes[row, 0]; ax.plot(*closed(r["outline_true"]), "k-", lw=1.8, label="真値"); ax.plot(*closed(r["outline_est"]), "-", color="#c0392b", lw=1.2, label="同定")
        ax.plot([th0[0], th0[2], th0[2], th0[0], th0[0]], [th0[1], th0[1], th0[3], th0[3], th0[1]], "--", color="0.5", lw=1.0, label="初期値")
        m = np.asarray(r["mics"]); ax.plot(m[:, 0], m[:, 1], "x", color="#2b6cb0", ms=6, label=f"マイクロホン（{M} 本）"); ax.plot(1.1, 1.4, "*", color="#c0392b", ms=13, label="音源")
        ax.set_aspect("equal"); ax.set_xlim(-0.45, 5.45); ax.set_ylim(-0.45, 4.45); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(alpha=0.2)
        ax.set_title(f"真値：{desc(r)}，M = {M}", fontsize=10)
        if row == len(runs) - 1: ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
        for col, w in ((1, 0), (2, 1)):
            ax = axes[row, col]; s = np.asarray(P["s"][w]); ax.plot(s, 100*np.asarray(P["d_true"][w]), "k-", lw=1.8, label="真値（凹凸 ＋ 起伏 ±1 cm）"); ax.plot(s, 100*np.asarray(P["d_est"][w]), "-", color="#c0392b", lw=1.4, label="同定")
            ax.axhline(0, color="0.6", lw=0.7); f = [x for x in fin["feats"] if x["wall"] == w]
            ttl = f"{WNAME[w]}：" + (f"真値 {f[0]['a_true_cm']:+.0f} cm，同定 {f[0]['peak_est_cm']:+.1f} cm，輪郭の RMS 誤差 {f[0]['rms_mm']:.0f} mm" if f else f"凹凸なし，RMS 誤差 {fin['wall_profile_rms_mm'][w]:.0f} mm")
            ax.set_title(ttl, fontsize=9.5); ax.set_xlabel("壁に沿った位置 [m]"); ax.set_ylabel("室内側への変位 [cm]"); ax.grid(alpha=0.25)
            lo = min(-4, 100*min(np.min(P["d_true"][w]), np.min(P["d_est"][w])) - 2); hi = max(4, 100*max(np.max(P["d_true"][w]), np.max(P["d_est"][w])) + 2); ax.set_ylim(lo, hi)
            if row == 0 and col == 1: ax.legend(fontsize=8)
        ax = axes[row, 3]; F = r["eval_freqs"]
        for key, lab, st in (("start", "初期値の幾何", "s--"), ("nobump", "真の壁と β，凹凸を無視", "^--"), ("est", "同定した幾何", "o-"), ("true", "真の幾何", "k-")):
            ax.plot(F, r["recon_dB"][key], st, label=lab, ms=5)
        ax.set_xscale("log"); ax.set_xticks(F); ax.set_xticklabels([f"{f:.0f}" for f in F]); ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("未観測点の NMSE [dB]"); ax.grid(alpha=0.25, which="both"); ax.set_ylim(-58, 4)
        ax.set_title("再構成誤差", fontsize=10)
        if row == 0: ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout(rect=(0, 0, 1, 0.97 if len(runs) > 2 else 0.94)); fig.savefig(HERE/fname, dpi=120); plt.close(fig); print("saved", fname)
DENT = [(t, load(t)) for t in ("dent10", "dent20")]; TWO = [(t, load(t)) for t in ("two_p10m10", "two_p10m10_M40", "two_p20p20", "two_p20p20_M40")]
draw(DENT, "fig_feat_dent.png", "壁の凹み（位置も形状も与えない）：骨格 ＋ 神経残差による同定，M = 10")
draw(TWO, "fig_feat_two.png", "2 つの壁にある凹凸（位置も形状も与えない）：骨格 ＋ 神経残差による同定")
print("\ntag | M | features: true -> est peak cm (rms mm) | wall rms | outline rms / flat rms | max beta err | recon est 100/300/500/1000 | nobump | true | t min")
for tag, r in DENT + TWO:
    if r is None: print(tag, "| (missing)"); continue
    fin = r["final"]; F = r["eval_freqs"]; sel = [F.index(f) for f in (100.0, 300.0, 500.0, 1000.0)]; g = lambda k: " / ".join(f"{r['recon_dB'][k][i]:.0f}" for i in sel)
    print(f"{tag} | {r['args']['M']} | " + "; ".join(f"w{f['wall']} {f['a_true_cm']:+.0f} -> {f['peak_est_cm']:+.1f} ({f['rms_mm']:.1f})" for f in fin["feats"])
          + f" | {r['wall_rms_mm']:.1f} | {fin['outline_rms_mm']:.1f} / {fin['flat_rms_mm']:.1f} | {max(r['beta_err']):.3f} | {g('est')} | {g('nobump')} | {g('true')} | {r['t_s']/60:.0f}")
    print("    stages peak cm: " + " -> ".join("/".join(f"{f['peak_est_cm']:+.1f}" for f in s["feats"]) for s in r["stages"]) + "   est-nobump dB: " + " ".join(f"{a-b:+.0f}" for a, b in zip(r["recon_dB"]["est"], r["recon_dB"]["nobump"])))

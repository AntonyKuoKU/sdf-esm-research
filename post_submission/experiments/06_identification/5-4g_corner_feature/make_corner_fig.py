# Figure and table for 5-4 (g): a wall feature that touches a corner, identified with the corner gate on / off and with the unbounded /
# a_max sigmoid residual output.  ident_feat_<run>.json -> fig_corner.png.
# Row per truth (bump 20 cm, 10 cm): (left) the corner region, true vs identified outlines; (middle) inward displacement of the bottom
# wall near the corner; (right) outline error by distance from the corner (0-10 cm = dead zone of the gate, 10-30 cm = transition, rest).
# Also prints the same error split for the gate-off probes of 5-4 (f) (bump in the middle of the wall).
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; F5 = HERE.parent/"5-4f_bounded_residual"
CFG = [("lin_gate", "線形，ゲートあり（従来）", "#2b6cb0", "-"), ("lin_nogate", "線形，ゲートなし", "#2b6cb0", "--"),
       ("sig_gate", "上限 × sigmoid，ゲートあり", "#2e8b57", "-"), ("sig_nogate", "上限 × sigmoid，ゲートなし", "#2e8b57", "--")]
C0 = np.array([0.0, 0.0]); CORN = np.array([[0, 0], [5, 0], [5, 4], [0, 4]], float)
def load(f): return json.loads(f.read_text()) if f.exists() else None
def seg_dist(P, V):
    V = np.asarray(V); d = np.full(len(P), np.inf)
    for a, b in zip(V, np.roll(V, -1, axis=0)):
        ab = b - a; t = np.clip(((P - a) @ ab)/(ab @ ab), 0, 1); d = np.minimum(d, np.linalg.norm(P - (a + t[:, None]*ab), axis=1))
    return d
def split(r, corners):
    """rms / max distance [mm] from the identified outline to the true outline, for points 0-10, 10-30 and > 30 cm from the given corners"""
    E = np.asarray(r["outline_est"]); d = seg_dist(E, np.asarray(r["outline_true"])); dc = np.linalg.norm(E[:, None] - np.atleast_2d(corners)[None], axis=-1).min(1); out = []
    for lo, hi in ((0, 0.10), (0.10, 0.30), (0.30, 99)):
        m = (dc >= lo) & (dc < hi); out.append((1e3*np.sqrt(np.mean(d[m]**2)), 1e3*d[m].max()))
    return out
def closed(o): o = np.asarray(o); return np.vstack([o, o[:1]]).T
CASES = [("c20", "凸部 20 cm"), ("c10", "凸部 10 cm")]
fig, axes = plt.subplots(len(CASES), 3, figsize=(19, 5.0*len(CASES)), gridspec_kw=dict(width_ratios=[1.25, 1.0, 0.8]), squeeze=False)
fig.suptitle("角に接する凸部の同定（下の壁，角 (0, 0) から 0〜0.8 m，位置も形状も与えない，M = 10）：ゲート = 角から 10 cm 以内で残差を 0 にする処理", fontsize=13)
rows = []
for row, (key, title) in enumerate(CASES):
    axO, axP, axE = axes[row]; first = True; xb = np.arange(3); wbar = 0.2
    for i, (cfg, lab, col, ls) in enumerate(CFG):
        r = load(HERE/f"ident_feat_{cfg}_{key}.json")
        if r is None: rows.append((title, lab, None)); axO.plot([], [], ls, color=col, label=lab + "：発散"); continue
        P = r["final"]["profiles"]; s = np.asarray(P["s"][0]); f = r["final"]["feats"][0]
        if first:
            axO.plot(*closed(r["outline_true"]), "k-", lw=2.2, label="真値"); axP.plot(s, 100*np.asarray(P["d_true"][0]), "k-", lw=2.2, label="真値"); first = False
            th0 = r["theta0"]; axO.plot([th0[0], th0[2], th0[2], th0[0], th0[0]], [th0[1], th0[1], th0[3], th0[3], th0[1]], ":", color="0.55", lw=1.2, label="初期値")
        axO.plot(*closed(r["outline_est"]), ls, color=col, lw=1.5, label=lab); axP.plot(s, 100*np.asarray(P["d_est"][0]), ls, color=col, lw=1.5, label=lab)
        sp = split(r, C0); axE.bar(xb + (i - 1.5)*wbar, [v[0] for v in sp], wbar, color=col if ls == "-" else "white", edgecolor=col, hatch=None if ls == "-" else "///", label=lab)
        Fq = r["eval_freqs"]; g = lambda k: [r["recon_dB"][k][Fq.index(x)] for x in (300.0, 1000.0)]
        rows.append((title, lab, dict(peak=f["peak_est_cm"], rms=f["rms_mm"], sp=sp, wall=r["wall_err_mm"], outline=r["final"]["outline_rms_mm"], est=g("est"), nob=g("nobump"), tru=g("true"), t=r["t_s"]/60)))
    for rr, c in ((0.10, "0.45"), (0.30, "0.7")): axO.add_patch(plt.Circle((0, 0), rr, fill=False, ls="-.", lw=0.9, color=c))
    axO.text(0.075, -0.06, "10 cm", fontsize=8, color="0.35", ha="center"); axO.text(0.30, -0.06, "30 cm", fontsize=8, color="0.5", ha="center")
    axO.set_aspect("equal"); axO.set_xlim(-0.2, 1.3); axO.set_ylim(-0.2, 0.7); axO.set_xlabel("x [m]"); axO.set_ylabel("y [m]"); axO.grid(alpha=0.25)
    axO.set_title(f"真値：{title}（左下の角の付近を拡大，一点鎖線は角から 10 cm・30 cm）", fontsize=10.5); axO.legend(fontsize=8.5, loc="upper right")
    axP.axvspan(0, 0.10, color="0.82", alpha=0.6, lw=0); axP.axvspan(0.10, 0.30, color="0.92", alpha=0.6, lw=0); axP.axhline(0, color="0.6", lw=0.7)
    axP.set_xlim(0, 1.5); axP.set_xlabel("下の壁に沿った位置（角からの距離）[m]"); axP.set_ylabel("室内側への変位 [cm]"); axP.grid(alpha=0.25)
    axP.set_title("下の壁の変位（濃い灰 = 従来のゲートで残差が 0，薄い灰 = 弱められる）", fontsize=10.5)
    axE.set_xticks(xb); axE.set_xticklabels(["角から\n0〜10 cm", "10〜30 cm", "30 cm より遠い\n（外周の残り全部）"], fontsize=9.5); axE.set_ylabel("真の外周までの距離の RMS [mm]"); axE.grid(alpha=0.25, axis="y")
    axE.set_title("同定した外周の誤差（角 (0, 0) からの距離別）", fontsize=10.5)
    if row == 0: axE.legend(fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(HERE/"fig_corner.png", dpi=120); print("saved fig_corner.png")
print("\ncase | setting | peak cm | feature rms mm | outline error rms (max) mm: 0-10 cm | 10-30 cm | rest | wall err mm | NMSE est 300/1000 (ignore feature; true geometry) | min")
for title, lab, d in rows:
    if d is None: print(f"{title} | {lab} | DIVERGED / no result"); continue
    print(f"{title} | {lab} | {d['peak']:+.1f} | {d['rms']:.1f} | " + " | ".join(f"{a:.1f} ({b:.0f})" for a, b in d["sp"]) + f" | {np.round(d['wall'], 0)} | {d['est'][0]:.0f} / {d['est'][1]:.0f} ({d['nob'][0]:.0f} / {d['nob'][1]:.0f}; {d['tru'][0]:.0f} / {d['tru'][1]:.0f}) | {d['t']:.0f}")
print("\n5-4 (f) probes, bump 30 cm in the MIDDLE of the bottom wall (no feature near a corner), error split by distance to the nearest of the four corners:")
for tag, lab in (("lin_cap_a30", "線形，ゲートあり（10 / 30 cm）"), ("lin_cap_a30_gate7", "線形，ゲート 7 / 15 cm"), ("lin_cap_a30_nogate", "線形，ゲートなし"), ("sig_cap_a30", "sigmoid，ゲートあり"), ("sig_cap_a30_nogate", "sigmoid，ゲートなし")):
    r = load(F5/f"ident_feat_{tag}.json")
    if r is None: continue
    f = r["final"]["feats"][0]; Fq = r["eval_freqs"]; sp = split(r, CORN)
    print(f"{lab} | {f['peak_est_cm']:+.1f} | {f['rms_mm']:.1f} | " + " | ".join(f"{a:.1f} ({b:.0f})" for a, b in sp) + f" | {np.round(r['wall_err_mm'], 0)} | {r['recon_dB']['est'][Fq.index(300.0)]:.0f} / {r['recon_dB']['est'][Fq.index(1000.0)]:.0f}")

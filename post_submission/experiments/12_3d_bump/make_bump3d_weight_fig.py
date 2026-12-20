# Wall-feature identification with the boundary weight 1 (first runs) and 10 (rerun, see ../09_3d_shoebox/README.md, addendum of 12/20).
# ident_bump3d_*_G_M*_{dsigl1,rect}_s*{,_bc10}.json / *_surface.npz, ../14_3d_crb/crb_3d_bump.json -> fig_bump3d_weight.png, stdout
# (a)-(d) surface of the wall x = 0: truth, 10 microphones with weight 1 / 10, 40 microphones with weight 10;  (e) section through the feature;
# (f) estimated peak height;  (g) error of the feature shape and of the wall positions;  (h) reconstruction NMSE (mean of 100-500 Hz).
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; G = "f0c2.2-1.4W0.7a+30"; MS = [10, 20, 40]; CM = {40: "#2e8b57", 20: "#c05621", 10: "#1f4e8c"}; W1, W10 = "#d62728", "#1f4e8c"


def load(model, M, seed, w):
    kind = "dsigl1" if model == "res" else "rect"; f = HERE/f"ident_bump3d_{G}_{model}_M{M}_s{seed}_G_M{M}_{kind}_s{seed}{'_bc10' if w == 10 else ''}.json"
    if not f.exists(): return None
    r = json.loads(f.read_text()); r["surf"] = np.load(str(f)[:-5] + "_surface.npz"); r["rec"] = float(np.mean(r["recon_dB"]["est"]["inner"])); return r


def wall_map(r, face=0):
    s = r["surf"]; m = s["fid"] == face; i, j = [q for q in range(3) if q != face//2]; P = s["P"][m]; u, v = np.unique(P[:, i]), np.unique(P[:, j])
    o = np.lexsort((P[:, j], P[:, i])); sh = (len(u), len(v)); return u, v, 1e3*s["h_true"][m][o].reshape(sh), 1e3*s["h_est"][m][o].reshape(sh)


R = {(w, M, s): load("res", M, s, w) for w in (1, 10) for M in MS for s in range(3)}; R = {k: r for k, r in R.items() if r}
C = {(w, M): load("rect", M, 0, w) for w in (1, 10) for M in MS}; C = {k: r for k, r in C.items() if r}; r0 = R[(10, 40, 0)]; L = r0["theta_true"][3:]
B = json.loads((HERE.parent/"14_3d_crb/crb_3d_bump.json").read_text())
print("本数 試行 | 重み 1：頂点 / 真値 mm，凸部の形 RMS mm，壁 RMS mm，beta，再構成の平均 dB | 重み 10：同じ | 残差なしの直方体（重み 1 / 10）の再構成 | 真の直方体（凸部を無視） | 真の壁面")
for M in MS[::-1]:
    for s in range(3):
        q = [R.get((w, M, s)) for w in (1, 10)]
        if not any(q): continue
        cell = lambda r: "  （なし）" if r is None else f"{r['feat_peak_est_mm']:4.0f} / {r['feat_peak_true_mm']:.0f}，{r['feat_rms_mm']:5.1f}，{r['wall_rms_mm']:4.1f}，{r['beta_err']:.3f}，{r['rec']:.1f}（{' / '.join(f'{x:.1f}' for x in r['recon_dB']['est']['inner'])}）"
        r = q[0] or q[1]; ctl = " / ".join(f"{C[(w, M)]['rec']:.1f}" if (w, M) in C and s == 0 else "—" for w in (1, 10))
        print(f" {M:2d} {s + 1} | {cell(q[0])} | {cell(q[1])} | {ctl} | {np.mean(r['recon_dB']['true_box_only']['inner']):.1f} | {np.mean(r['recon_dB']['true']['inner']):.1f}")
for w in (1, 10):
    print(f" 重み {w}：本数ごとの平均（頂点 mm，形 RMS mm，壁 RMS mm，再構成 dB） " + "；".join(f"{M} 本 " + "，".join(f"{np.mean([r[k] for (w_, M_, s), r in R.items() if w_ == w and M_ == M]):.1f}" for k in ("feat_peak_est_mm", "feat_rms_mm", "wall_rms_mm", "rec"))
          + f"（{sum(1 for (w_, M_, s) in R if w_ == w and M_ == M)} 試行）" for M in MS))

fig, ax = plt.subplots(2, 4, figsize=(23, 11)); vmax = 300; kw = dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="nearest")
for a, key, ttl in ((ax[0, 0], None, "(a) 真の壁面（x = 0）"), (ax[0, 1], (1, 10, 0), "(b) 10 本（試行 1），重み 1"), (ax[0, 2], (10, 10, 0), "(c) 10 本（試行 1），重み 10"), (ax[0, 3], (10, 40, 0), "(d) 40 本（試行 1），重み 10")):
    r = R.get(key) if key else r0; u, v, ht, he = wall_map(r); im = a.pcolormesh(u, v, (ht if key is None else he).T, **kw); a.contour(u, v, ht.T, levels=[30, 150], colors="k", linewidths=0.7, linestyles="--")
    a.set_aspect("equal"); a.set_xlabel("y [m]"); a.set_ylabel("z [m]"); a.set_xticks(range(5)); a.set_yticks(range(4))
    a.set_title(ttl + (f"（頂点 {r['feat_peak_est_mm']:.0f} / {r['feat_peak_true_mm']:.0f} mm）" if key else ""), fontsize=12); cb = fig.colorbar(im, ax=a, fraction=0.035, pad=0.03); cb.set_label("室内側への変位 [mm]")
ax[0, 1].text(0.02, 0.03, "破線：真の凸部の高さ 30・150 mm", transform=ax[0, 1].transAxes, fontsize=9)

a = ax[1, 0]; u, v, ht, _ = wall_map(r0); j = int(np.argmin(abs(v - 1.4))); a.plot(u, ht[:, j], "k-", lw=2.4, label="真の壁面")
for (w, M, s), r in sorted(R.items(), key=lambda kv: (-kv[0][1], kv[0][2])):
    if w == 10: a.plot(u, wall_map(r)[3][:, j], color=CM[M], lw=1.5, alpha=1.0 if s == 0 else 0.55, label=f"重み 10，マイク {M} 本" if s == 0 else None)
if (1, 10, 0) in R: a.plot(u, wall_map(R[(1, 10, 0)])[3][:, j], color=W1, lw=1.5, ls="--", label="重み 1，マイク 10 本（試行 1）")
a.set_xlabel("y [m]"); a.set_ylabel("室内側への変位 [mm]"); a.set_xlim(0, L[1]); a.grid(alpha=0.3); a.legend(fontsize=9, loc="upper left"); a.set_title(f"(e) 凸部の中心を通る断面（z = {v[j]:.2f} m；薄い線は別の試行）", fontsize=12)

def scat(a, key, w, **kw):
    pts = [(M*(0.94 if w == 1 else 1.06), r[key]) for (w_, M, s), r in R.items() if w_ == w]; a.plot(*zip(*pts), **kw)
a = ax[1, 1]; a.axhline(r0["feat_peak_true_mm"], color="k", lw=2, label="真の高さ"); scat(a, "feat_peak_est_mm", 1, marker="o", ls="", color=W1, mfc="none", mew=1.8, ms=9, label="重み 1（これまで）"); scat(a, "feat_peak_est_mm", 10, marker="s", ls="", color=W10, ms=7, label="重み 10")
a.set_xscale("log"); a.set_ylim(-20, 340); a.set_ylabel("推定した凸部の頂点の高さ [mm]"); a.legend(fontsize=9, loc="center right"); a.set_title("(f) 凸部の頂点の高さ", fontsize=12)
a = ax[1, 2]; scat(a, "feat_rms_mm", 1, marker="o", ls="", color=W1, mfc="none", mew=1.8, ms=9, label="凸部の形の誤差，重み 1"); scat(a, "feat_rms_mm", 10, marker="s", ls="", color=W10, ms=7, label="凸部の形の誤差，重み 10")
scat(a, "wall_rms_mm", 1, marker="^", ls="", color=W1, mfc="none", mew=1.5, ms=8, label="壁の位置誤差，重み 1"); scat(a, "wall_rms_mm", 10, marker="v", ls="", color=W10, ms=7, label="壁の位置誤差，重み 10")
bd = [np.median([x["wall_rms_mm"] for x in B["rows"] if x["ok"] and x["fset"] == B["freqs"] and x["variant"] == "all" and x["M"] == M]) for M in MS]
a.plot(MS, bd, "k--", lw=1.2, label="壁の位置の下限（凸部の形を既知とした場合）"); print(" 壁の位置の下限 mm（10 / 20 / 40 本）", np.round(bd, 1))
a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.12, 400); a.set_ylabel("RMS 誤差 [mm]"); a.legend(fontsize=9, loc="lower left"); a.set_title("(g) 凸部の形と壁の位置の誤差", fontsize=12)
a = ax[1, 3]; scat(a, "rec", 1, marker="o", ls="", color=W1, mfc="none", mew=1.8, ms=9, label="同定：残差あり，重み 1"); scat(a, "rec", 10, marker="s", ls="", color=W10, ms=7, label="同定：残差あり，重み 10")
a.plot([M for M in MS if (10, M) in C], [C[(10, M)]["rec"] for M in MS if (10, M) in C], "x-", color="#c05621", label="同定：残差なしの直方体，重み 10")
tr = {M: np.mean([np.mean(r["recon_dB"][k]["inner"]) for (w, M_, s), r in R.items() if M_ == M and s == 0 and w == 10]) for M in MS for k in ("true",)}; a.plot(MS, [tr[M] for M in MS], "k^-", label="真の壁面と β")
a.set_xscale("log"); a.set_ylim(-46, 0); a.set_ylabel("再構成 NMSE [dB]（100・200・300・500 Hz の平均）"); a.legend(fontsize=9, loc="upper right"); a.set_title("(h) 未観測点での音場の再構成", fontsize=12)
for a in ax[1, 1:]: a.set_xticks(MS); a.set_xticklabels([str(M) for M in MS]); a.minorticks_off(); a.set_xlabel("マイクの本数"); a.grid(alpha=0.3, which="both")
fig.tight_layout(w_pad=3.0); fig.savefig(HERE/"fig_bump3d_weight.png", dpi=130); print("saved fig_bump3d_weight.png")

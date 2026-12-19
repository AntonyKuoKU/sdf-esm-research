# Figure for the 3-D wall-feature experiment.  ident_bump3d_*_G_*.json / *_surface.npz, check_forward_bump_*.json, chk_cap.json -> fig_bump3d.png
# (a) room, feature, source, microphones;  (b) forward check: distance of the equivalent sources;  (c) true surface of the wall x = 0;
# (d)-(f) estimated surface with 40 / 20 / 10 microphones;  (g) section through the centre of the feature;  (h) reconstruction NMSE.
import json, glob
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; G = "f0c2.2-1.4W0.7a+30"; A = "f2c2.6-1.4W0.5a+20"; MAIN = "dsigl1"; SRC = (1.1, 1.4, 1.2)
CM = {40: "#2e8b57", 20: "#c05621", 10: "#1f4e8c"}


def load(name, model, M, kind, seed):
    f = HERE/f"ident_bump3d_{name}_{model}_M{M}_s{seed}_{name[1] == '0' and 'G' or 'A'}_M{M}_{kind}_s{seed}.json"
    if not f.exists(): return None
    r = json.loads(f.read_text()); r["surf"] = np.load(str(f)[:-5] + "_surface.npz"); return r


def wall_map(r, face=0):
    """heights of the true and the estimated surface of one face on its grid -> (c1, c2, true, est), heights in mm"""
    s = r["surf"]; m = s["fid"] == face; i, j = [q for q in range(3) if q != face//2]; P = s["P"][m]; u, v = np.unique(P[:, i]), np.unique(P[:, j])
    o = np.lexsort((P[:, j], P[:, i])); sh = (len(u), len(v)); return u, v, 1e3*s["h_true"][m][o].reshape(sh), 1e3*s["h_est"][m][o].reshape(sh)


def box(a, L, **kw):
    for z in (0, L[2]): a.plot([0, L[0], L[0], 0, 0], [0, 0, L[1], L[1], 0], [z]*5, **kw)
    for x, y in ((0, 0), (L[0], 0), (L[0], L[1]), (0, L[1])): a.plot([x, x], [y, y], [0, L[2]], **kw)


runs = {(M, s): load(G, "res", M, MAIN, s) for M in (40, 20, 10) for s in (0, 1, 2)}; runs = {k: r for k, r in runs.items() if r}
rect = {M: load(G, "rect", M, "rect", 0) for M in (40, 20, 10)}; r40 = runs[(40, 0)]; L = r40["theta_true"][3:]
fig = plt.figure(figsize=(23, 11)); a0 = fig.add_subplot(2, 4, 1, projection="3d"); ax = [fig.add_subplot(2, 4, i) for i in range(2, 9)]

# (a) room
box(a0, L, color="k", lw=1.3); u, v, ht, _ = wall_map(r40); U, V = np.meshgrid(u, v, indexing="ij"); a0.plot_surface(0*U, U, V, color="#f3d9c4", alpha=0.35, linewidth=0, rstride=8, cstride=8)
hb = np.where(ht > 1.0, ht/1e3, np.nan); a0.plot_surface(hb, U, V, color="#e07b39", alpha=0.95, linewidth=0, rstride=1, cstride=1)
mics = np.array(r40["mics"]); a0.scatter(*mics.T, color=CM[40], s=16, depthshade=False, label=f"マイク（{len(mics)} 本，試行 1）"); a0.scatter(*SRC, color="#d62728", marker="*", s=160, depthshade=False, label="音源")
a0.plot([], [], color="#e07b39", lw=6, label="壁 x = 0 の凸部（半径 0.7 m，高さ 0.30 m）"); a0.set_xlabel("x [m]"); a0.set_ylabel("y [m]"); a0.set_zlabel("z [m]"); a0.set_box_aspect(L); a0.view_init(22, -58)
a0.set_xticks(range(6)); a0.set_yticks(range(5)); a0.set_zticks(range(4)); a0.set_title("(a) 部屋 5 × 4 × 3 m，壁の凸部と観測配置", fontsize=12); a0.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.0))

# (b) forward check with the true feature (feature A, coarse FEM): sources at 0.2 lambda vs sources kept within 0.2 m of the wall
a = ax[0]; fw = json.loads((HERE/f"check_forward_bump_{A}_h0.125_cuda.json").read_text()); cp = json.loads((HERE/"chk_cap.json").read_text())
sel = lambda rows, dens, model: sorted([(r["f"], r["nmse_ev"]) for r in rows if r["dens"] == dens and r["model"] == model])
for rows, dens, model, lab, st in [(fw, "6:8:0.20", "true features", "真の凸部，等価音源を壁から 0.2 λ", dict(color="#d62728", marker="o")),
                                   (cp, "6:8:0.20 cap 0.16:0.12:0.2", "true features", "真の凸部，距離の上限 0.2 m（同定で使用）", dict(color="#1f4e8c", marker="s")),
                                   (cp, "6:8:0.20 cap 0.16:0.12:0.2", "features ignored", "凸部を無視した直方体", dict(color="0.4", marker="x", ls=":"))]:
    q = sel(rows, dens, model); a.plot([x for x, _ in q], [y for _, y in q], label=lab, **st)
a.set_xticks([100, 200, 300]); a.set_xlabel("周波数 [Hz]"); a.set_ylabel("FEM との差 NMSE [dB]"); a.set_ylim(-70, 12); a.grid(alpha=0.3); a.legend(fontsize=9, loc="upper center")
a.set_title("(b) 順問題の確認（凸部 半径 0.5 m，高さ 0.20 m）", fontsize=12)

# (c)-(f) surface of the wall x = 0, seen from inside the room
vmax = 300; kw = dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="nearest"); pan = [(ax[1], None, "(c) 真の壁面（x = 0）")] + [(ax[i], (M, 0), f"({'def'[k]}) 推定，マイク {M} 本") for k, (i, M) in enumerate(((2, 40), (3, 20), (4, 10)))]
for a, key, ttl in pan:
    r = runs.get(key) if key else r40
    if r is None: a.axis("off"); continue
    u, v, ht, he = wall_map(r); im = a.pcolormesh(u, v, (ht if key is None else he).T, **kw); a.contour(u, v, ht.T, levels=[30, 150], colors="k", linewidths=0.7, linestyles="--")
    a.set_aspect("equal"); a.set_xlabel("y [m]"); a.set_ylabel("z [m]"); a.set_xticks(range(5)); a.set_yticks(range(4))
    if key: ttl += f"（頂点 {r['feat_peak_est_mm']:.0f} / {r['feat_peak_true_mm']:.0f} mm）"
    a.set_title(ttl, fontsize=12); cb = fig.colorbar(im, ax=a, fraction=0.035, pad=0.03); cb.set_label("室内側への変位 [mm]")
ax[2].text(0.02, 0.03, "破線：真の凸部の高さ 30・150 mm", transform=ax[2].transAxes, fontsize=9)

# (g) section through the centre of the feature (z = 1.4 m)
a = ax[5]; u, v, ht, _ = wall_map(r40); j = int(np.argmin(abs(v - 1.4))); a.plot(u, ht[:, j], "k-", lw=2.2, label="真の壁面")
for (M, s), r in sorted(runs.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
    _, _, _, he = wall_map(r); a.plot(u, he[:, j], color=CM[M], lw=1.5, alpha=1.0 if s == 0 else 0.55, ls="-" if s == 0 else "--", label=f"マイク {M} 本" + ("" if s == 0 else f"（試行 {s + 1}）"))
if rect[40]: a.axhline(1e3*rect[40]["theta"][0], color="0.5", ls=":", label="残差なしの直方体（40 本）")
a.set_xlabel("y [m]"); a.set_ylabel("室内側への変位 [mm]"); a.set_xlim(0, L[1]); a.grid(alpha=0.3); a.legend(fontsize=9, loc="upper left"); a.set_title(f"(g) 凸部の中心を通る断面（z = {v[j]:.2f} m）", fontsize=12)

# (h) reconstruction at unobserved points, 40 microphones
a = ax[6]; f = r40["freqs"]; rd = r40["recon_dB"]; a.plot(f, rd["start"]["inner"], "x:", color="0.5", label="初期値")
if rect[40]: a.plot(f, rect[40]["recon_dB"]["est"]["inner"], "s-", color="#c05621", label="同定：残差なしの直方体")
a.plot(f, rd["true_box_only"]["inner"], "d--", color="#8c6d31", label="真の直方体と β（凸部を無視）")
for s in (0, 1, 2):
    if (40, s) in runs: a.plot(f, runs[(40, s)]["recon_dB"]["est"]["inner"], "o-", color=CM[40], alpha=1.0 if s == 0 else 0.5, label="同定：残差あり（3 試行）" if s == 0 else None)
a.plot(f, rd["true"]["inner"], "k^-", label="真の壁面と β"); a.set_xticks(f); a.set_xlabel("周波数 [Hz]"); a.set_ylabel("再構成 NMSE [dB]（壁から 0.5 m 以上の未観測点）"); a.grid(alpha=0.3); a.legend(fontsize=9, loc="lower center", ncol=2)
a.set_ylim(-72, 0); a.set_title("(h) 音場の再構成（マイク 40 本）", fontsize=12)
fig.tight_layout(w_pad=3.0); fig.savefig(HERE/"fig_bump3d.png", dpi=130); print("saved fig_bump3d.png")

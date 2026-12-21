# Dents and features on two walls (queue_feat2.sh): ident_bump3d_<truth>_{res,rect}_M*_s*{_sym_bc10,_bc10,_sym_bc10_follow}.json / *_surface.npz,
# chkfollow*.json (forward checks)  ->  fig_feat2.png, stdout (table)
# top: estimated wall displacement, 40 microphones, trial 1 (dashed = true height +-30, +-150 mm);
# bottom: (e) estimated peak / true peak for every feature and trial, (f) section through the dent, (g) reconstruction NMSE,
#         (h) forward problem with the TRUE wall shape against FEM (why the dent is not reproduced).
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
X0, Y4 = "f0c2.2-1.4W0.7", "f3c3.2-1.5W0.7"
NAME = dict(G=f"{X0}a+30", D=f"{X0}a-30", BB=f"{X0}a+30_{Y4}a+30", BD=f"{X0}a+30_{Y4}a-30")
LAB = dict(G="凸 1 つ（x = 0）", D="凹 1 つ（x = 0）", BB="凸 2 つ（x = 0 と y = 4）", BD="凸（x = 0）と凹（y = 4）")
FACE = {0: "x = 0", 3: "y = 4"}


def load(c, model, M, s, tag=None):
    tag = tag if tag is not None else ("_sym_bc10" if model == "res" else "_bc10"); f = HERE/f"ident_bump3d_{NAME[c]}_{model}_M{M}_s{s}{tag}.json"
    if not f.exists(): return None
    r = json.loads(f.read_text()); g = Path(str(f)[:-5] + "_surface.npz"); r["surf"] = np.load(g) if g.exists() else None
    r["rec"] = {k: float(np.mean(v["inner"])) for k, v in r["recon_dB"].items()}; return r


def wall_map(r, face):
    s = r["surf"]; m = s["fid"] == face; i, j = [q for q in range(3) if q != face//2]; P = s["P"][m]; u, v = np.unique(P[:, i]), np.unique(P[:, j])
    o = np.lexsort((P[:, j], P[:, i])); sh = (len(u), len(v)); return u, v, 1e3*s["h_true"][m][o].reshape(sh), 1e3*s["h_est"][m][o].reshape(sh)


R = {(c, M, s): load(c, "res", M, s) for c in NAME for M in (10, 40) for s in range(3)}; R = {k: r for k, r in R.items() if r}
C = {c: load(c, "rect", 40, 0) for c in ("D", "BB", "BD")}
FOL = {(c, 40, s): load(c, "res", 40, s, "_sym_bc10_follow") for c in ("D", "BD") for s in range(3)}; FOL = {k: r for k, r in FOL.items() if r}

print("真値 | 本数 | 試行 | 壁 RMS mm（最大）| beta | 各凹凸：面 真値→推定 mm（形の誤差 RMS mm）| 再構成 dB：同定 / 真の壁面 / 真の直方体（凹凸を無視）/ 初期値")
def row(tag, c, M, s, r):
    fe = "；".join(f"{FACE[e['face']]} {e['a_true_mm']:+.0f}→{e['peak_est_mm']:+.0f}（{e['rms_mm']:.0f}）" for e in r["feat_each"])
    print(f"{LAB[c]}{tag} | {M} | {s + 1} | {r['wall_rms_mm']:.1f}（{np.abs(r['wall_err_mm']).max():.0f}）| {r['beta_err']:.3f} | {fe} | {r['rec']['est']:.1f} / {r['rec']['true']:.1f} / {r['rec']['true_box_only']:.1f} / {r['rec']['start']:.1f}")
for (c, M, s), r in sorted(R.items(), key=lambda kv: (list(NAME).index(kv[0][0]), -kv[0][1], kv[0][2])): row("", c, M, s, r)
for c, r in C.items():
    if r: row("，残差なし（対照）", c, 40, 0, r)
for (c, M, s), r in sorted(FOL.items()): row("，音源を凹部に追従", c, M, s, r)

fig = plt.figure(figsize=(23, 11.6)); gs = fig.add_gridspec(2, 4, hspace=0.36, wspace=0.3)
fig.suptitle("3 次元：壁の凹部と，2 つの壁の凹凸の同定（直方体 5 × 4 × 3 m，凹凸の裾の半径 0.7 m，高さ ±30 cm；100〜500 Hz，SNR 30 dB，境界条件の重み 10）\n"
             "モデルに与える：おおよそ直方体であること，音源の位置　／　与えない：壁 6 面の位置，β，凹凸の有無・個数・ある壁・位置・大きさ・符号（残差は 6 面すべてに作用，出力 −40〜+40 cm）", fontsize=13)
kw = dict(cmap="RdBu_r", vmin=-300, vmax=300, shading="nearest")
for c_, (key, face, ttl) in enumerate(((("D", 40, 0), 0, "(a) 凹 1 つ：壁 x = 0"), (("BB", 40, 0), 3, "(b) 凸 2 つ：壁 y = 4"), (("BD", 40, 0), 0, "(c) 凸と凹：壁 x = 0（凸）"), (("BD", 40, 0), 3, "(d) 凸と凹：壁 y = 4（凹）"))):
    a = fig.add_subplot(gs[0, c_]); r = R[key]; u, v, ht, he = wall_map(r, face); im = a.pcolormesh(u, v, he.T, **kw)
    a.contour(u, v, ht.T, levels=[-150, -30, 30, 150], colors="k", linewidths=0.7, linestyles="--"); e = next(e for e in r["feat_each"] if e["face"] == face)
    a.set_aspect("equal"); a.set_xlabel("y [m]" if face < 2 else "x [m]"); a.set_ylabel("z [m]"); a.set_title(f"{ttl}\n推定 {e['peak_est_mm']:+.0f} mm / 真値 {e['a_true_mm']:+.0f} mm", fontsize=11.5)
    cb = fig.colorbar(im, ax=a, fraction=0.035, pad=0.03)
    if c_ == 3: cb.set_label("室内側への変位 [mm]")
fig.text(0.5, 0.915, "上段：同定した壁面の変位（マイク 40 本，試行 1）。破線 ＝ 真の変位 ±30・±150 mm", ha="center", fontsize=11, color="0.25")

# (e) estimated / true peak
a = fig.add_subplot(gs[1, 0]); cats = [("G", 0), ("D", 0), ("BB", 0), ("BB", 3), ("BD", 0), ("BD", 3)]; CM = {10: "#c05621", 40: "#2b6cb0"}
for x, (c, face) in enumerate(cats):
    for M, dx in ((10, -0.17), (40, 0.17)):
        v = [100*e["peak_est_mm"]/e["a_true_mm"] for (c2, M2, s), r in sorted(R.items()) if c2 == c and M2 == M for e in r["feat_each"] if e["face"] == face]
        if v: a.plot(x + dx + np.linspace(-0.07, 0.07, len(v)), v, "o" if M == 40 else "s", color=CM[M], ms=8, mfc="none", mew=1.8, label=f"マイク {M} 本" if x == 1 else None)
    v = [100*e["peak_est_mm"]/e["a_true_mm"] for (c2, M2, s), r in sorted(FOL.items()) if c2 == c for e in r["feat_each"] if e["face"] == face]
    if v: a.plot(x + 0.38 + np.linspace(-0.05, 0.05, len(v)), v, "D", color="#2e8b57", ms=7, label="40 本，音源を凹部に追従" if x == 1 else None)
a.axhline(100, color="k", lw=1.5); a.axhline(0, color="0.6", lw=0.8); a.set_xticks(range(len(cats)))
a.set_xticklabels(["凸 1 つ", "凹 1 つ", "凸 2 つ\nx = 0", "凸 2 つ\ny = 4", "凸と凹\nの凸", "凸と凹\nの凹"], fontsize=9.5)
a.set_ylabel("推定した頂点の高さ／真値 [%]"); a.set_ylim(-25, 125); a.grid(alpha=0.3, axis="y"); a.legend(fontsize=9, loc="center left"); a.set_title("(e) 凹凸ごとの頂点の高さ\n（各 3 試行，凸 1 つは 1 試行）", fontsize=11.5)

# (f) section through the dent
a = fig.add_subplot(gs[1, 1]); r0 = R[("D", 40, 0)]; u, v, ht, _ = wall_map(r0, 0); j = int(np.argmin(abs(v - 1.4))); a.plot(u, ht[:, j], "k-", lw=2.4, label="真の壁面")
for s in range(3):
    if ("D", 40, s) in R: a.plot(u, wall_map(R[("D", 40, s)], 0)[3][:, j], color=CM[40], lw=1.5, alpha=1 - 0.25*s, label="40 本（3 試行）" if s == 0 else None)
    if ("D", 10, s) in R: a.plot(u, wall_map(R[("D", 10, s)], 0)[3][:, j], color=CM[10], lw=1.2, alpha=1 - 0.25*s, label="10 本（3 試行）" if s == 0 else None)
    if ("D", 40, s) in FOL: a.plot(u, wall_map(FOL[("D", 40, s)], 0)[3][:, j], color="#2e8b57", lw=1.5, ls="--", alpha=1 - 0.25*s, label="40 本，音源を凹部に追従" if s == 0 else None)
a.axhline(-200, color="crimson", lw=1, ls=":"); a.text(0.05, -196, "等価音源の位置（壁の外側 20 cm）", color="crimson", fontsize=9, va="bottom")
a.set_xlabel("y [m]"); a.set_ylabel("室内側への変位 [mm]"); a.set_xlim(0, 4); a.grid(alpha=0.3); a.legend(fontsize=9, loc="lower right"); a.set_title(f"(f) 凹 1 つ：凹部の中心を通る断面\n（z = {v[j]:.2f} m）", fontsize=11.5)

# (g) reconstruction
a = fig.add_subplot(gs[1, 2]); cs = ["G", "D", "BB", "BD"]
for x, c in enumerate(cs):
    for M, dx in ((10, -0.2), (40, 0.2)):
        rr = [r for (c2, M2, s), r in sorted(R.items()) if c2 == c and M2 == M]
        if not rr: continue
        xs = x + dx + np.linspace(-0.07, 0.07, len(rr)) if len(rr) > 1 else [x + dx]
        a.plot(xs, [r["rec"]["est"] for r in rr], "o", color=CM[M], ms=8, mfc="none", mew=1.8, label=f"同定したモデル，{M} 本" if x == 1 else None)
        a.plot(xs, [r["rec"]["true"] for r in rr], "_", color="k", ms=13, mew=2, label="真の壁面を与えたモデル" if (x == 1 and M == 10) else None)
        a.plot(xs, [r["rec"]["true_box_only"] for r in rr], "v", color="0.55", ms=6, label="真の直方体（凹凸を無視）" if (x == 1 and M == 10) else None)
    rr = [r for (c2, M2, s), r in sorted(FOL.items()) if c2 == c]
    if rr: a.plot(x + 0.4 + np.linspace(-0.05, 0.05, len(rr)), [r["rec"]["est"] for r in rr], "D", color="#2e8b57", ms=7, label="40 本，音源を凹部に追従" if c == "D" else None)
a.set_xticks(range(len(cs))); a.set_xticklabels(["凸 1 つ", "凹 1 つ", "凸 2 つ", "凸と凹"]); a.set_ylabel("NMSE [dB]（4 周波数の平均）"); a.set_ylim(-66, 0); a.grid(alpha=0.3, axis="y")
a.legend(fontsize=8.5, loc="lower left", ncol=2); a.set_title("(g) 観測していない点での再構成誤差\n（各組の左 ＝ 10 本，右 ＝ 40 本）", fontsize=11.5)

# (h) forward problem with the true shape
a = fig.add_subplot(gs[1, 3]); F = [100, 200, 300, 500]
def fwd(c, follow, cap, model="true features"):
    out = []
    for f, part in zip(F, ("lo", "lo", "hi", "hi")):
        p = HERE/f"chkfollow{follow}_{NAME[c]}_{part}.json"; q = [x for x in (json.loads(p.read_text()) if p.exists() else []) if x["f"] == f and x["model"] == model and x["dens"].endswith(cap)]
        out.append(q[0]["nmse_ev"] if q else np.nan)
    return out
ser = (("凸 1 つ（真の形を与える）", fwd("G", 0, "0.16:0.12:0.2"), "#2b6cb0", "o-"), ("凹 1 つ（真の形を与える）：今回の設定", fwd("D", 0, "0.16:0.12:0.2"), "crimson", "s-"),
       ("凹 1 つ：音源を凹部に追従，距離 10 cm", fwd("D", 1, "0.16:0.12:0.1"), "#2e8b57", "D--"), ("凹 1 つ：凹部を無視（平らな壁）", fwd("D", 0, "0.16:0.12:0.2", "features ignored"), "0.55", "v:"))
print("\n順問題（真の形を与えた ESM と FEM の差 [dB]，100 / 200 / 300 / 500 Hz）")
for lab, v, col, st in ser:
    a.plot(range(4), v, st, color=col, lw=1.6, ms=8, label=lab); print(" ", lab, " / ".join(f"{x:.1f}" for x in v))
a.set_xticks(range(4)); a.set_xticklabels([f"{f} Hz" for f in F]); a.set_ylabel("FEM との差 NMSE [dB]"); a.set_ylim(-105, 0); a.grid(alpha=0.3); a.legend(fontsize=9, loc="lower left")
a.set_title("(h) 順問題の確認\n真の壁面を与えた等価音源法と FEM の差", fontsize=11.5)
fig.savefig(HERE/"fig_feat2.png", dpi=105, bbox_inches="tight"); print("saved fig_feat2.png")

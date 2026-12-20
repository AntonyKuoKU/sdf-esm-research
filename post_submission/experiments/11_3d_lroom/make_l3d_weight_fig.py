# L-room identification with the boundary weight 1 (first runs) and 10 (rerun, see ../09_3d_shoebox/README.md, addendum of 12/20).
# ident_l3d_M*_s*_w4{,_bc10}.json, ../14_3d_crb/crb_3d_l.json, ../13_3d_closed_loop/closed_loop_3d_l{,_w10}.json -> fig_l3d_weight.png, stdout
# (a) wall error vs number of microphones and the bound;  (b) the same for the admittances;  (c) error of each wall coordinate;
# (d) reconstruction NMSE at unobserved points (100 / 200 / 300 / 500 Hz, leave-one-out weight).
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; X = HERE.parent; RUNS = [(5, 0), (10, 0), (10, 1), (10, 2), (20, 0), (40, 0)]; MS = [5, 10, 20, 40]; TAG = {1: "_w4", 10: "_w4_bc10"}
ST = {1: ("#d62728", "o", "重み 1（これまで）"), 10: ("#1f4e8c", "s", "重み 10")}; WALL = ["x = 0", "y = 0", "x = 4", "y = 6", "x = 2\n（凹部）", "y = 3\n（凹部）", "床", "天井"]
C = json.loads((X/"14_3d_crb/crb_3d_l.json").read_text()); F4 = C["freqs"]
CL = {w: json.loads(p.read_text()) for w, p in ((1, X/"13_3d_closed_loop/closed_loop_3d_l.json"), (10, X/"13_3d_closed_loop/closed_loop_3d_l_w10.json")) if p.exists()}
def load(M, s, w):
    f = HERE/f"ident_l3d_M{M}_s{s}{TAG[w]}.json"
    if not f.exists(): return None
    r = json.loads(f.read_text()); r["beta_rms"] = float(np.sqrt(np.mean(np.array(r["beta_abs_err"])**2))); r["rec4"] = float(np.mean(r["recon_dB"]["est"]["inner"])); return r
def bound(M, s): return [x for x in C["rows"] if x["fset"] == F4 and x["variant"] == "all" and x["M"] == M and x["seed"] == s][0]
def recon(w, M, s, kind="ident"):
    J = CL[w]; name = "exact" if kind == "exact" else f"{kind}_M{M}s{s}"
    return np.array([[r["nmse"] for r in J["rows"] if r["model"] == name and r["M"] == M and r["seed"] == s and r["f"] == f][0] for f in J["freqs"]])
R = {(w, M, s): load(M, s, w) for w in (1, 10) for M, s in RUNS}; R = {k: r for k, r in R.items() if r}

print("マイク 試行 | 下限 壁 mm / beta | 重み 1 / 10：壁 RMS mm（下限との比），凹部の稜 mm，beta RMS（比），再構成 NMSE の平均 dB（100・200・300・500 Hz）")
for M, s in RUNS:
    b = bound(M, s); out = []
    for w in (1, 10):
        r = R.get((w, M, s))
        out.append("（なし）" if r is None else f"{r['wall_rms_mm']:.1f} ({r['wall_rms_mm']/b['wall_rms_mm']:.1f})，{r['edge_err_mm']:.1f}，{r['beta_rms']:.4f} ({r['beta_rms']/b['beta_rms']:.1f})，{r['rec4']:.1f}")
    print(f" M{M:2d} {s + 1} | {b['wall_rms_mm']:.1f} / {b['beta_rms']:.4f} | " + " | ".join(out) + (f" | 真のモデル {recon(1, M, s, 'exact').mean():.1f}" if 1 in CL else ""))
    for w in (1, 10):
        if (w, M, s) in R: print(f"      重み {w:2d} 壁ごとの誤差 mm {np.round(R[(w, M, s)]['wall_err_mm'], 1)}")
conv = [(M, s) for M, s in RUNS if M >= 10]
for w in (1, 10):
    q = [R[(w, M, s)] for M, s in conv if (w, M, s) in R]
    print(f" 重み {w:2d}：10 本以上の {len(q)} 試行の平均 壁 {np.mean([r['wall_rms_mm'] for r in q]):.1f} mm，凹部の壁 y = 3 の誤差 {np.round([r['wall_err_mm'][5] for r in q], 1)}，beta RMS {np.mean([r['beta_rms'] for r in q]):.4f}"
          + (f"，再構成 {np.mean([recon(w, M, s) for M, s in conv if (w, M, s) in R]):.1f} dB；本数ごと " + " / ".join(f"{np.mean([recon(w, M, s) for (M_, s) in RUNS if M_ == M and (w, M, s) in R]):.1f}" for M in MS) if w in CL else ""))
if 1 in CL: print(f" 真のモデル：本数ごと " + " / ".join(f"{np.mean([recon(1, M, s, 'exact') for (M_, s) in RUNS if M_ == M]):.1f}" for M in MS))

fig, ax = plt.subplots(1, 4, figsize=(23, 5.8))
for j, (key, lab) in enumerate((("wall_rms_mm", "壁の位置誤差 RMS [mm]"), ("beta_rms", "β の誤差 RMS"))):
    a = ax[j]; a.loglog(MS, [np.median([bound(M, s)[key] for s in range(3)]) for M in MS], "k-", lw=2.2, label="Cramér–Rao 下限")
    for w, (c, m, l) in ST.items():
        q = [(M*(0.96 if w == 1 else 1.04), r[key]) for (w_, M, s), r in R.items() if w_ == w]; a.loglog(*zip(*q), m, color=c, ms=8, mfc="none", mew=1.8, label=l)
    a.set_xticks(MS); a.set_xticklabels([str(M) for M in MS]); a.minorticks_off(); yt = [1, 2, 5, 10, 20, 40] if j == 0 else [0.005, 0.01, 0.02, 0.05]; a.set_yticks(yt); a.set_yticklabels([f"{v:g}" for v in yt])
    a.set_xlabel("マイクの本数"); a.set_ylabel(lab); a.grid(alpha=0.3, which="both"); a.legend(fontsize=9, loc="upper right"); a.set_title(f"({'ab'[j]}) 同定の誤差：{lab.split(' RMS')[0]}", fontsize=12)
a = ax[2]; x = np.arange(8)
for w, (c, m, l) in ST.items():
    for i, (M, s) in enumerate(conv):
        if (w, M, s) in R: a.plot(x + (-0.2 if w == 1 else 0.2) + 0.05*(i - 2), R[(w, M, s)]["wall_err_mm"], m, color=c, ms=7, mfc="none", mew=1.6, label=l + "（10 本以上の 5 試行）" if i == 0 else None)
a.axhline(0, color="k", lw=0.8); a.set_xticks(x); a.set_xticklabels(WALL, fontsize=9); a.set_ylim(-14, 16); a.set_ylabel("壁の位置誤差 [mm]（正：座標が大きい側）"); a.grid(alpha=0.3, axis="y"); a.legend(fontsize=9, loc="lower left"); a.set_title("(c) 壁ごとの誤差", fontsize=12)
a = ax[3]
if CL:
    for w, (c, m, l) in ST.items():
        if w in CL: q = [(M*(0.96 if w == 1 else 1.04), recon(w, M, s).mean()) for (w_, M, s) in R if w_ == w]; a.semilogx(*zip(*q), m, color=c, ms=8, mfc="none", mew=1.8, label="同定したモデル，" + l)
    a.semilogx(MS, [np.mean([recon(1, M, s, "exact") for (M_, s) in RUNS if M_ == M]) for M in MS], "k^-", label="真の壁と β"); a.semilogx(MS, [np.mean([recon(1, M, s, "start") for (M_, s) in RUNS if M_ == M]) for M in MS], "x:", color="0.5", label="初期値のモデル")
a.set_xticks(MS); a.set_xticklabels([str(M) for M in MS]); a.minorticks_off(); a.set_xlabel("マイクの本数"); a.set_ylabel("再構成 NMSE [dB]（100・200・300・500 Hz の平均）"); a.grid(alpha=0.3); a.set_ylim(-48, 12); a.legend(fontsize=9, loc="upper center", ncol=2)
a.set_title("(d) 未観測点での音場の再構成", fontsize=12)
fig.tight_layout(); fig.savefig(HERE/"fig_l3d_weight.png", dpi=130); print("saved fig_l3d_weight.png")

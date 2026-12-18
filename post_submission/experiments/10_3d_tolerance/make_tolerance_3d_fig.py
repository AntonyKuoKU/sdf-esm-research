# Figure for the 3-D tolerance experiment: tolerance_3d_{a,b}.json -> fig_tolerance_3d.png, and the numbers quoted in the README.
# (a) NMSE vs wall error / wavelength (10 microphones) with the fitted line and the 2-D law;  (b) the same for 10 / 20 / 40 microphones;
# (c) admittance error with the true walls;  (d) the models identified in 09: both wrong / walls only / admittance only / all true.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False; plt.rcParams["font.size"] = 11
HERE = Path(__file__).resolve().parent; C = 343.0
R = [r for fn in sorted(HERE.glob("tolerance_3d_[ab].json")) for r in json.loads(fn.read_text())["rows"]]
F = sorted({r["f"] for r in R}); EPS = sorted({r["param"] for r in R if r["kind"] == "shift"}); DB = sorted({r["param"] for r in R if r["kind"] == "dbeta"})


def vals(f, kind, param=None, M=10, key="nmse"):
    return [r[key] for r in R if r["f"] == f and r["kind"] == kind and r["M"] == M and (param is None or abs(r["param"] - param) < 1e-9)]
def med(*a, **k): return float(np.median(vals(*a, **k)))
def fit(x, y, lo=3e-3, hi=0.15):
    s = (x > lo) & (x < hi); a = np.linalg.lstsq(np.vstack([np.ones(s.sum()), np.log10(x[s])]).T, y[s], rcond=None)[0]; return a, int(s.sum()), float(np.sqrt(np.mean((y[s] - a[0] - a[1]*np.log10(x[s]))**2)))


cmap = plt.get_cmap("viridis"); FC = {f: cmap(i/(len(F) - 1)*0.92) for i, f in enumerate(F)}
fig, ax = plt.subplots(2, 2, figsize=(15.5, 11.5)); a0, a1, a2, a3 = ax.ravel(); xx = np.logspace(-3.3, -0.6, 60)

# (a) eps / lambda, M = 10
X = np.array([e/(C/f) for f in F for e in EPS]); Y = np.array([med(f, "shift", e) for f in F for e in EPS]); (c0, c1), n, rms = fit(X, Y)
for f in F: a0.plot([e/(C/f) for e in EPS], [med(f, "shift", e) for e in EPS], "o", color=FC[f], ms=7, label=f"{f:.0f} Hz")
a0.plot(xx, c0 + c1*np.log10(xx), "k-", lw=1.6, label=f"3 次元の当てはめ：{c0:.0f} + {c1:.0f} log10(ε/λ)"); a0.plot(xx, 13 + 17*np.log10(xx), "k--", lw=1.2, label="2 次元の法則：13 + 17 log10(ε/λ)")
ex = [med(f, "exact") for f in F]; ng = [med(f, "nogeo") for f in F]
a0.axhspan(min(ex), max(ex), color="k", alpha=0.10, lw=0); a0.text(0.45, np.mean(ex), "壁と β がすべて正しい", fontsize=10, ha="right", va="center")
a0.axhspan(min(ng), max(ng), color="#d62728", alpha=0.18, lw=0); a0.text(0.45, min(ng) - 2.2, "幾何を使わない", color="#d62728", fontsize=10, ha="right")
iw = [(r["param"]/(C/r["f"]), r["nmse"]) for r in R if r["kind"] == "identwalls" and r["M"] == 10]
a0.plot(*zip(*iw), "*", color="#d62728", ms=7, alpha=0.55, mec="none", label="09 で同定した壁（β は真値）")
a0.set_title("(a) 壁の位置誤差と再構成誤差（マイク 10 本，β は真値）", fontsize=12); a0.legend(fontsize=9, loc="upper left", ncol=2)
print(f"M 10: fit {c0:.1f} + {c1:.1f} log10(eps/lambda), n {n}, rms {rms:.1f} dB; mean offset from the 2-D law {np.mean(Y[(X > 3e-3) & (X < 0.15)] - 13 - 17*np.log10(X[(X > 3e-3) & (X < 0.15)])):.1f} dB")
print("exact", np.round(ex, 1), "nogeo", np.round(ng, 1))

# (b) number of microphones
MC = {10: "#1f4e8c", 20: "#2e8b57", 40: "#c05621"}
for M in (10, 20, 40):
    Ym = np.array([med(f, "shift", e, M) for f in F for e in EPS]); (d0, d1), n, rms = fit(X, Ym); a1.plot(X, Ym, "o", color=MC[M], ms=5, alpha=0.6, mec="none")
    a1.plot(xx, d0 + d1*np.log10(xx), "-", color=MC[M], lw=1.5, label=f"マイク {M} 本：{d0:.0f} + {d1:.0f} log10(ε/λ)"); print(f"M {M}: fit {d0:.1f} + {d1:.1f}, n {n}, rms {rms:.1f} dB")
    print("   M", M, "exact", np.round([med(f, "exact", M=M) for f in F], 1), "nogeo", np.round([med(f, "nogeo", M=M) for f in F], 1))
a1.plot(xx, 13 + 17*np.log10(xx), "k--", lw=1.2, label="2 次元の法則（マイク 10 本）"); a1.set_title("(b) マイクの本数による違い", fontsize=12); a1.legend(fontsize=9.5, loc="upper left")
for a in (a0, a1):
    a.set_xscale("log"); a.set_xlim(4e-4, 0.5); a.set_ylim(-47, 3); a.set_xlabel("壁の位置誤差 / 波長　ε / λ"); a.set_ylabel("再構成誤差 NMSE [dB]"); a.grid(alpha=0.3)
    for g, lab in ((1/100, "λ/100"), (1/30, "λ/30"), (1/10, "λ/10")): a.axvline(g, color="0.5", lw=0.8, ls=":"); a.text(g*1.06, -46, lab, fontsize=9, color="0.35")

# (c) admittance error, true walls
bc = plt.get_cmap("plasma")
for i, d in enumerate(DB): a2.plot(F, [med(f, "dbeta", d) for f in F], "-o", color=bc(i/len(DB)*0.9), label=f"β の誤差 {d:g}")
a2.plot(F, [med(f, "betamean") for f in F], "--s", color="0.35", label="全面に同じ β（6 面の平均）"); a2.plot(F, [med(f, "rigid") for f in F], ":^", color="0.35", label="剛壁（β = 0）")
a2.plot(F, ex, "k-", lw=2, label="β も真値"); a2.set_title("(c) β の誤差と再構成誤差（マイク 10 本，壁は真値）", fontsize=12); a2.legend(fontsize=9, ncol=4, loc="upper center")
for d in DB: print(f"dbeta {d:g}:", np.round([med(f, 'dbeta', d) for f in F], 1))
print("betamean", np.round([med(f, "betamean") for f in F], 1), "rigid", np.round([med(f, "rigid") for f in F], 1))

# (d) the identified models of 09
for kind, lab, st in (("ident", "同定した壁 ＋ 同定した β", dict(color="#1f4e8c", marker="o", ls="-", lw=2)), ("identbeta", "真の壁 ＋ 同定した β", dict(color="#c05621", marker="s", ls="--")),
                      ("identwalls", "同定した壁 ＋ 真の β", dict(color="#2e8b57", marker="^", ls="--")), ("exact", "真の壁 ＋ 真の β", dict(color="k", marker="D", ls="-", lw=2))):
    a3.plot(F, [med(f, kind) for f in F], label=lab, **st); print(f"{kind:10s}", np.round([med(f, kind) for f in F], 1), "| fixed weight:", np.round([med(f, kind, key='nmse_w1') for f in F], 1), "| all points, fixed weight:", np.round([med(f, kind, key='nmse_all_w1') for f in F], 1))
a3.set_title("(d) 09 で同定した 4 つのモデルの誤差の内訳（マイク 10 本）", fontsize=12); a3.legend(fontsize=10, ncol=2, loc="upper center")
for a in (a2, a3): a.set_xticks(F); a.set_xlabel("周波数 [Hz]"); a.set_ylabel("再構成誤差 NMSE [dB]"); a.grid(alpha=0.3); a.set_ylim(-47, 9); a.set_yticks(range(-40, 1, 10))
fig.suptitle("3 次元の直方体 5 × 4 × 3 m：モデルの壁と β の誤差が音場の再構成に与える影響（真値は 3 次元 FEM，SNR 30 dB，壁から 0.5 m 以上内側の 2 993 点で評価）", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(HERE/"fig_tolerance_3d.png", dpi=110); print("saved fig_tolerance_3d.png; frequencies", F)
print("weights chosen (exact, M 10):", sorted(r["w"] for r in R if r["kind"] == "exact" and r["M"] == 10)); print("ident eps rms [mm]:", sorted({round(1e3*r['param'], 1) for r in R if r['kind'] == 'ident'}))

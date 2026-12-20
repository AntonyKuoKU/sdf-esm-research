# Tables and figure of the 3-D end-to-end evaluation.  closed_loop_3d_{box,l}.json -> fig_closed_loop_3d.png, closed_loop_3d_summary.json, stdout
# Prediction of the reconstruction error of an identified model (linear power sum of three terms):
#   wall term    a_M + b_M log10(eps / lambda)      eps = RMS error of the identified wall coordinates;  law fitted on the shifted-wall models
#   beta term    c_M + d_M log10(dbeta)             dbeta = RMS over the faces of |beta_identified - beta_true|;  fitted on the dbeta models
#   floor        the exact model with the same microphones
# The laws are fitted per number of microphones M on the medians over the three sign patterns / draws and the three microphone sets.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; C0 = 343.0; CM = {5: "#7b3294", 10: "#1f4e8c", 20: "#c05621", 40: "#2e8b57"}; ROOMS = [("box", "直方体"), ("l", "L 形")]
pw = lambda db: 10**(np.asarray(db, float)/10); dB = lambda p: 10*np.log10(p)


def line_fit(x, y):
    A = np.vstack([np.ones(len(x)), np.log10(x)]).T; a = np.linalg.lstsq(A, y, rcond=None)[0]; return a, float(np.sqrt(np.mean((y - A @ a)**2)))


def analyse(room, tag=""):
    J = json.loads((HERE/f"closed_loop_3d_{room}{tag}.json").read_text()); rows, F, MS = J["rows"], J["freqs"], sorted({r["M"] for r in J["rows"]}); out = dict(room=room, freqs=F, laws={}, runs=[], pts={})
    for M in MS:
        g = {}
        for r in rows:
            if r["M"] == M and r["kind"] in ("shift", "dbeta"): g.setdefault((r["kind"], r["param"], r["f"]), []).append(r["nmse"])
        xs = np.array([e*f/C0 for (k, e, f) in g if k == "shift"]); ys = np.array([np.median(v) for (k, e, f), v in g.items() if k == "shift"]); s = (xs > 3e-3) & (xs < 0.15)   # range of 10_3d_tolerance
        xb = np.array([d for (k, d, f) in g if k == "dbeta"]); yb = np.array([np.median(v) for (k, d, f), v in g.items() if k == "dbeta"])
        (a, rms), (b, rmsb) = line_fit(xs[s], ys[s]), line_fit(xb, yb); ex = [float(np.median([r["nmse"] for r in rows if r["kind"] == "exact" and r["M"] == M and r["f"] == f])) for f in F]
        out["laws"][M] = dict(wall=a.tolist(), wall_rms=rms, wall_n=int(s.sum()), beta=b.tolist(), beta_rms=rmsb, exact=ex); out["pts"][M] = (xs, ys, xb, yb)
    for R in sorted(J["runs"], key=lambda R: (R["M"], R["seed"])):
        own = lambda kind: np.array([next(r["nmse"] for r in rows if r["model"] == f"{kind}_{R['run']}" and r["own"] and r["f"] == f) for f in F])
        fl = np.array([next(r["nmse"] for r in rows if r["kind"] == "exact" and r["M"] == R["M"] and r["seed"] == R["seed"] and r["f"] == f) for f in F])
        L = out["laws"][R["M"]]; eps = R["wall_rms_mm"]*1e-3; pw_ = np.array([L["wall"][0] + L["wall"][1]*np.log10(eps*f/C0) for f in F]); pb = np.full(len(F), L["beta"][0] + L["beta"][1]*np.log10(R["dbeta_rms"]))
        tot = dB(pw(pw_) + pw(pb) + pw(fl)); m = dict(ident=own("ident"), walls=own("identwalls"), beta=own("identbeta"), start=own("start"), exact=fl, pred_wall=pw_, pred_beta=pb, pred=tot, pred_walls_floor=dB(pw(pw_) + pw(fl)), pred_beta_floor=dB(pw(pb) + pw(fl)))
        # the same identified model reconstructed from the other microphone sets of the same M (not used in its identification)
        m["ident_other"] = np.array([np.mean([r["nmse"] for r in rows if r["model"] == f"ident_{R['run']}" and r["M"] == R["M"] and not r["own"] and r["f"] == f]) for f in F])
        out["runs"].append(dict(run=R["run"], M=R["M"], seed=R["seed"], wall_rms_mm=R["wall_rms_mm"], wall_max_mm=R["wall_max_mm"], wall_err_mm=R["wall_err_mm"], dbeta_rms=R["dbeta_rms"], dbeta_max=R["dbeta_max"], **{k: v.tolist() for k, v in m.items()}))
    return out


res = {room: analyse(room) for room, _ in ROOMS}; f1 = lambda v: " / ".join(f"{x:.0f}" for x in v)
for room, ja in ROOMS:
    A = res[room]; print(f"\n===== {ja}，周波数 {A['freqs']} Hz")
    for M, L in A["laws"].items(): print(f"  M {M:2d}: 壁 {L['wall'][0]:5.1f} + {L['wall'][1]:4.1f} log10(eps/lambda) (rms {L['wall_rms']:.1f} dB, n {L['wall_n']}) | beta {L['beta'][0]:5.1f} + {L['beta'][1]:4.1f} log10(dbeta) (rms {L['beta_rms']:.1f}) | 真のモデル {f1(L['exact'])}")
    for R in A["runs"]:
        d = np.array(R["ident"]) - np.array(R["pred"]); dw = np.array(R["ident"]) - np.array(R["pred_walls_floor"])
        print(f"  {R['run']:6s} 壁 {R['wall_rms_mm']:5.1f} mm，dbeta {R['dbeta_rms']:.3f} | 実測 {f1(R['ident'])} | 予測 {f1(R['pred'])} | 実測 − 予測 {d.min():+.1f}〜{d.max():+.1f}（平均絶対 {np.abs(d).mean():.1f}）| 壁だけの予測との差 {dw.min():+.1f}〜{dw.max():+.1f}（{np.abs(dw).mean():.1f}）"
              f" | 壁だけ同定値 {f1(R['walls'])} | beta だけ同定値 {f1(R['beta'])} | 初期値 {f1(R['start'])} | 真 {f1(R['exact'])}")
    ok = [R for R in A["runs"] if R["wall_rms_mm"] < 20]; d = np.concatenate([np.array(R["ident"]) - np.array(R["pred"]) for R in ok]); dw = np.concatenate([np.array(R["ident"]) - np.array(R["pred_walls_floor"]) for R in ok])
    print(f"  収束した {len(ok)} 試行：実測 − 予測（壁 + beta + 床）{d.min():+.1f}〜{d.max():+.1f} dB，平均絶対 {np.abs(d).mean():.1f}，偏り {d.mean():+.1f} | 壁 + 床だけ {dw.min():+.1f}〜{dw.max():+.1f}，平均絶対 {np.abs(dw).mean():.1f}，偏り {dw.mean():+.1f}")
    T = lambda a, b: np.array([np.array(R[a]) - (np.array(R[b]) if isinstance(b, str) else b(R)) for R in ok]); st = lambda d: f"{d.min():+.1f}〜{d.max():+.1f}，平均絶対 {np.abs(d).mean():.1f}，偏り {d.mean():+.1f}"
    print(f"  単独の要因：壁だけ同定値 − (壁の法則 + 床) {st(T('walls', 'pred_walls_floor'))}；周波数ごとの偏り {np.round(T('walls', 'pred_walls_floor').mean(0), 1)}")
    print(f"              beta だけ同定値 − (beta の法則 + 床) {st(T('beta', 'pred_beta_floor'))}；周波数ごとの偏り {np.round(T('beta', 'pred_beta_floor').mean(0), 1)}")
    print(f"  ほかの予測：beta の法則 + 床だけ {st(T('ident', 'pred_beta_floor'))} | 壁と beta の大きいほう {st(T('ident', lambda R: np.maximum(R['pred_wall'], R['pred_beta'])))}；実測 − 予測の周波数ごとの偏り {np.round(T('ident', 'pred').mean(0), 1)}")
    print(f"  同定に使ったマイク {np.mean([R['ident'] for R in ok]):.1f} dB，同じ本数の別のマイク配置 {np.mean([R['ident_other'] for R in ok]):.1f} dB（差 {st(T('ident', 'ident_other'))}）；壁だけ {np.mean([R['walls'] for R in ok]):.1f}，beta だけ {np.mean([R['beta'] for R in ok]):.1f}，真 {np.mean([R['exact'] for R in ok]):.1f}，初期値 {np.mean([R['start'] for R in ok]):.1f}")
    if room == "box":
        idf = [i for i, f in enumerate(A["freqs"]) if f in (100, 200, 300, 500)]; new = [i for i in range(len(A["freqs"])) if i not in idf]; I = np.array([R["ident"] for R in ok]); print(f"  同定に使った周波数 {I[:, idf].mean():.1f} dB（{I[:, idf].max():.1f}〜{I[:, idf].min():.1f}），使っていない 150・250・400 Hz {I[:, new].mean():.1f} dB（{I[:, new].max():.1f}〜{I[:, new].min():.1f}）")
# the same comparison for the models identified with the boundary weight 10 (09_3d_shoebox/README.md, addendum of 12/20); the laws are the same
res10 = {room: analyse(room, "_w10") for room, _ in ROOMS if (HERE/f"closed_loop_3d_{room}_w10.json").exists()}
for room, ja in ROOMS:
    if room not in res10: continue
    print(f"\n===== {ja}，同定の境界条件の重み 10")
    same = {R["run"] for R in res[room]["runs"] if R["wall_rms_mm"] < 20}   # the runs that had converged with weight 1, for a like-for-like comparison
    for tag, A in (("重み  1", res[room]), ("重み 10", res10[room])):
        ok = [R for R in A["runs"] if R["run"] in same]; D = lambda b: np.concatenate([np.array(R["ident"]) - np.array(R[b]) for R in ok]); d, dw, db = D("pred"), D("pred_walls_floor"), D("pred_beta_floor")
        print(f"  {tag}：収束した {len(ok)} 試行 実測 {np.mean([R['ident'] for R in ok]):.1f} dB（壁だけ同定値 {np.mean([R['walls'] for R in ok]):.1f}，beta だけ同定値 {np.mean([R['beta'] for R in ok]):.1f}，真 {np.mean([R['exact'] for R in ok]):.1f}）| 実測 − 予測 {d.min():+.1f}〜{d.max():+.1f}，平均絶対 {np.abs(d).mean():.1f}，偏り {d.mean():+.1f}"
              f" | 壁 + 床だけ 平均絶対 {np.abs(dw).mean():.1f}，偏り {dw.mean():+.1f} | beta + 床だけ 平均絶対 {np.abs(db).mean():.1f}，偏り {db.mean():+.1f} | 別のマイク配置 {np.mean([R['ident_other'] for R in ok]):.1f}")
    for R in res10[room]["runs"]:
        d = np.array(R["ident"]) - np.array(R["pred"]); print(f"    {R['run']:6s} 壁 {R['wall_rms_mm']:5.1f} mm，dbeta {R['dbeta_rms']:.3f} | 実測 {f1(R['ident'])} | 予測 {f1(R['pred'])} | 差の平均絶対 {np.abs(d).mean():.1f}，偏り {d.mean():+.1f}")
(HERE/"closed_loop_3d_summary.json").write_text(json.dumps({**{room: dict(freqs=A["freqs"], laws=A["laws"], runs=A["runs"]) for room, A in res.items()}, **{room + "_w10": dict(freqs=A["freqs"], laws=A["laws"], runs=A["runs"]) for room, A in res10.items()}}, indent=1) + "\n")

fig, axs = plt.subplots(2, 4, figsize=(23, 11))
for i, (room, ja) in enumerate(ROOMS):
    A = res[room]; F = A["freqs"]; a0, a1, a2, a3 = axs[i]
    for M, (xs, ys, xb, yb) in A["pts"].items():
        L = A["laws"][M]; o = np.argsort(xs); a0.semilogx(xs[o], ys[o], "o", color=CM[M], ms=4, alpha=0.7); xx = np.array([3e-3, 0.15]); a0.semilogx(xx, L["wall"][0] + L["wall"][1]*np.log10(xx), "-", color=CM[M], label=f"マイク {M} 本：{L['wall'][0]:.1f} + {L['wall'][1]:.1f} log₁₀(ε/λ)")
        a1.semilogx(xb, yb, "o", color=CM[M], ms=4, alpha=0.7); xx = np.array([0.008, 0.12]); a1.semilogx(xx, L["beta"][0] + L["beta"][1]*np.log10(xx), "-", color=CM[M], label=f"マイク {M} 本：{L['beta'][0]:.1f} + {L['beta'][1]:.1f} log₁₀|Δβ|")
    a0.set_xlabel("壁の位置誤差 ε / λ"); a0.set_ylabel("再構成 NMSE [dB]"); a0.set_title(f"({'ae'[i]}) {ja}：壁をわざと ε ずらしたモデル（β は真値）", fontsize=12); a0.grid(alpha=0.3, which="both"); a0.legend(fontsize=9, loc="lower right"); a0.set_ylim(-50, 3)
    a1.set_xlabel("β の誤差 |Δβ|（全面同じ大きさ）"); a1.set_ylabel("再構成 NMSE [dB]"); a1.set_title(f"({'bf'[i]}) {ja}：β をわざとずらしたモデル（壁は真値）", fontsize=12); a1.grid(alpha=0.3, which="both"); a1.legend(fontsize=9, loc="lower right"); a1.set_ylim(-50, 3)
    seen = set()
    for R in A["runs"]:
        c = CM[R["M"]]; lab = None if R["M"] in seen else f"マイク {R['M']} 本"; seen.add(R["M"]); a2.plot(F, R["ident"], "o-", color=c, label=lab, alpha=0.9); a2.plot(F, R["pred"], "--", color=c, alpha=0.9)
    a2.plot([], [], "k--", label="予測（壁 ＋ β ＋ 真のモデルの値）"); R0 = next(R for R in A["runs"] if R["M"] == 10); a2.plot(F, R0["start"], "x:", color="0.5", label="初期値のモデル（10 本，試行 1）"); a2.plot(F, R0["exact"], "k^-", lw=1, ms=4, label="真のモデル（10 本，試行 1）")
    a2.set_xticks(F); a2.set_xticklabels([f"{f:.0f}" for f in F]); a2.set_xlabel("周波数 [Hz]"); a2.set_ylabel("再構成 NMSE [dB]"); a2.set_ylim(-72, 0); a2.grid(alpha=0.3); a2.legend(fontsize=9, loc="lower center", ncol=2)
    a2.set_title(f"({'cg'[i]}) {ja}：同定したモデルでの再構成（実線）と予測（破線）", fontsize=12)
    for R in A["runs"]:
        c = CM[R["M"]]; a3.plot(R["pred"], R["ident"], "o", color=c, ms=6, alpha=0.85); a3.plot(R["pred_walls_floor"], R["walls"], "s", color=c, ms=5, mfc="none"); a3.plot(R["pred_beta_floor"], R["beta"], "^", color=c, ms=5, mfc="none")
    lo, hi = -45, -5; a3.plot([lo, hi], [lo, hi], "k-", lw=0.8); a3.fill_between([lo, hi], [lo - 3, hi - 3], [lo + 3, hi + 3], color="0.85", zorder=0, label="±3 dB")
    for mk, lab, kw in (("o", "壁も β も同定値", {}), ("s", "壁だけ同定値", dict(mfc="none")), ("^", "β だけ同定値", dict(mfc="none"))): a3.plot([], [], mk, color="0.3", label=lab, **kw)
    a3.set_xlim(lo, hi); a3.set_ylim(lo, hi); a3.set_aspect("equal"); a3.set_xlabel("予測 NMSE [dB]"); a3.set_ylabel("実測 NMSE [dB]"); a3.grid(alpha=0.3); a3.legend(fontsize=9, loc="upper left"); a3.set_title(f"({'dh'[i]}) {ja}：予測と実測（全試行・全周波数）", fontsize=12)
fig.tight_layout(); fig.savefig(HERE/"fig_closed_loop_3d.png", dpi=130); print("saved fig_closed_loop_3d.png")

# How rough may the given rough shape be?  Start error of the four walls +-10 cm ... +-1 m (queue_start_err.sh).
# 5-3d_likelihood/ident_lik_start_{P0,P1}_e{1.0,0.5,0.2,0.1}_M{10,40}.json -> fig_start_err.png, stdout
#   P0 : the stages of all earlier runs (100,200 ; +300,500 ; +700,1000 Hz)      P1 : one more stage at 100 Hz in front, wall step of that stage = start error / 10
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
H = Path(__file__).resolve().parent; D = H/"5-3d_likelihood"; OK = 10.0   # success: final wall RMS below 10 mm (successes are <= 4.5 mm, failures >= 111 mm)
CASES = [("P0", "0.2"), ("P0", "0.5"), ("P1", "0.1"), ("P1", "0.2"), ("P1", "0.5"), ("P1", "1.0")]; NAME = {"P0": "従来の段階", "P1": "100 Hz の段階を追加"}; COL = {"P0": "#d62728", "P1": "#1f4e8c"}; MK = {10: "o", 40: "s"}
def rows(P, e, M):
    out = []
    for r in sorted(json.loads((D/f"ident_lik_start_{P}_e{e}_M{M}.json").read_text())["runs"], key=lambda r: r["seed"]):
        th0, th, we = np.array(r["theta0"]), np.array(r["theta"]), np.array(r["wall_err_mm"]); s0 = 1e3*(th0 - (th - we/1e3)); rec = r["recon_dB"]
        out.append(dict(seed=r["seed"], J=r["stages"][-1]["obj"], s_rms=float(np.sqrt(np.mean(s0**2))), s_max=float(np.abs(s0).max()), w=r["wall_rms_mm"], n_ok=int((np.abs(we) < OK).sum()), stage=[s["wall_rms_mm"] for s in r["stages"]],
                        est=None if rec["est"][0] is None else float(np.mean(rec["est"])), est1k=None if rec["est"][0] is None else rec["est"][-1], start=None if rec["start"][0] is None else float(np.mean(rec["start"])), true=float(np.mean(rec["true"]))))
    return out
R = {(P, e, M): rows(P, e, M) for P, e in CASES for M in (10, 40)}
for (P, e, M), rr in R.items():
    ok = [r for r in rr if r["w"] < OK]; ng = [r for r in rr if r["w"] >= OK]
    print(f"{NAME[P]}，開始 ±{float(e)*100:.0f} cm，マイク {M} 本：成功 {len(ok)}/{len(rr)} | 開始 RMS {min(r['s_rms'] for r in rr):.0f}〜{max(r['s_rms'] for r in rr):.0f} mm（最大の壁 {min(r['s_max'] for r in rr):.0f}〜{max(r['s_max'] for r in rr):.0f}）"
          + (f" | 成功：壁 {np.mean([r['w'] for r in ok]):.2f} mm（{min(r['w'] for r in ok):.1f}〜{max(r['w'] for r in ok):.1f}），再構成 {np.mean([r['est'] for r in ok]):.1f} dB（1 kHz {np.mean([r['est1k'] for r in ok]):.1f}），開始の形状のまま {np.mean([r['start'] for r in ok]):.1f} dB，真値 {np.mean([r['true'] for r in ok]):.1f} dB" if ok else "")
          + (f" | 失敗：壁 {[round(r['w']) for r in ng]} mm，10 mm 以内の壁の数 {[r['n_ok'] for r in ng]}，開始 RMS {[round(r['s_rms']) for r in ng]}，再構成 {[None if r['est'] is None else round(r['est'], 1) for r in ng]} dB" if ng else ""))
    print("    段階ごとの壁 RMS mm：" + " / ".join(f"試行 {r['seed'] + 1} " + "→".join(f"{v:.0f}" if v >= 10 else f"{v:.1f}" for v in [r["s_rms"]] + r["stage"]) for r in rr))
for M in (10, 40):
    for P in ("P0", "P1"):
        a = [r for (p, e, m), rr in R.items() if p == P and m == M for r in rr]; ok = [r["s_rms"] for r in a if r["w"] < OK]; ng = [r["s_rms"] for r in a if r["w"] >= OK]
        print(f"マイク {M} 本，{NAME[P]}：成功した開始 RMS の最大 {max(ok):.0f} mm，失敗した開始 RMS の最小 {min(ng) if ng else float('nan'):.0f} mm")
for M in (10, 40):   # can a failure be seen without the truth?  final objective (negative log marginal likelihood, all six frequencies; same data for all starts of a trial)
    a = [r for (p, e, m), rr in R.items() if m == M for r in rr]; ok = [r["J"] for r in a if r["w"] < OK]; ng = [r["J"] for r in a if r["w"] >= OK]
    print(f"マイク {M} 本：最終段階の目的関数 成功 {min(ok):.0f}〜{max(ok):.0f}（{len(ok)} 回），失敗 {min(ng):.0f}〜{max(ng):.0f}（{len(ng)} 回）")
fig, ax = plt.subplots(1, 3, figsize=(18, 5.3))
for P, ms in (("P1", 10), ("P0", 5)):   # the two protocols often end at the same point: the earlier protocol is drawn smaller, on top
    for M in (10, 40):
        a = [r for (p, e, m), rr in R.items() if p == P and m == M for r in rr]
        ax[0].plot([r["s_rms"]/10 for r in a], [r["w"] for r in a], color=COL[P], marker=MK[M], mfc="none" if M == 10 else COL[P], mew=1.6, ms=ms, ls="", alpha=0.9, label=f"{NAME[P]}，マイク {M} 本")
        b = [r for r in a if r["est"] is not None]; ax[2].plot([r["s_rms"]/10 for r in b], [r["est"] for r in b], color=COL[P], marker=MK[M], mfc="none" if M == 10 else COL[P], mew=1.6, ms=ms, ls="", alpha=0.9, label=f"同定後：{NAME[P]}，{M} 本")
a = [r for (p, e, m), rr in R.items() if p == "P1" for r in rr if r["start"] is not None]; ax[2].plot([r["s_rms"]/10 for r in a], [r["start"] for r in a], "x", color="0.45", ms=7, mew=1.5, label="開始の形状のまま（同定なし）")
ax[0].axhline(OK, color="k", lw=1, ls=":"); ax[0].set_yscale("log")
for a_ in (ax[0], ax[2]): a_.set_xscale("log"); a_.set_xticks([7, 10, 20, 30, 50, 70]); a_.set_xticklabels(["7", "10", "20", "30", "50", "70"]); a_.minorticks_off()
ax[0].set_xlabel("開始時の壁の誤差 [cm]（4 壁の RMS）"); ax[0].set_ylabel("同定後の壁の誤差 [mm]（4 壁の RMS）"); ax[0].set_title("(a) 同定後の壁の誤差（1 点 = 1 試行，点線 = 成功の基準 10 mm）"); ax[0].legend(fontsize=9, loc="upper left")
x = np.arange(len(CASES)); wd = 0.36
for k, M in enumerate((10, 40)):
    n = [sum(r["w"] < OK for r in R[(P, e, M)]) for P, e in CASES]; ax[1].bar(x + (k - 0.5)*wd, n, wd, color=[COL[P] for P, _ in CASES], alpha=0.45 if M == 10 else 0.95, edgecolor="k", lw=0.6)
    for xi, ni in zip(x, n): ax[1].text(xi + (k - 0.5)*wd, ni + 0.08, f"{ni}/5", ha="center", fontsize=10)
ax[1].set_xticks(x); ax[1].set_xticklabels([f"{'従来' if P == 'P0' else '追加'}\n±{float(e)*100:.0f} cm" for P, e in CASES]); ax[1].set_xlabel("段階（従来 = 赤，100 Hz の段階を追加 = 青）と 開始時の壁の誤差の指定値"); ax[1].set_ylim(0, 5.9); ax[1].set_ylabel("成功した試行の数（5 試行中）"); ax[1].set_title("(b) 成功の数（淡い棒 = マイク 10 本，濃い棒 = 40 本）")
ax[2].set_xlabel("開始時の壁の誤差 [cm]（4 壁の RMS）"); ax[2].set_ylabel("音場の再構成誤差 [dB]（100〜1000 Hz の平均）"); ax[2].set_title("(c) 音場の再構成：開始の形状のまま と 同定後"); ax[2].legend(fontsize=9, loc="center left")
for a_ in ax: a_.grid(alpha=0.3, which="both")
fig.suptitle("与える概略形状はどこまで粗くてよいか：矩形 5 × 4 m（真の壁に ±1 cm の起伏），物体なし，開始時の壁の誤差 ±10 cm〜±1 m，各 5 試行", fontsize=12)
fig.tight_layout(); fig.savefig(H/"fig_start_err.png", dpi=120); print("saved fig_start_err.png")

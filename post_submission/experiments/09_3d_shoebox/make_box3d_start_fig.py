# How rough may the given rough shape be in 3-D?  Start error of the six walls +-10 cm ... +-1 m (queue_start_err.sh).
# ident_box3d_M{10,40}_s{0,1,2}_f500_w10{,_startP0_e0.2,_startP0_e0.5,_startP1_e0.5,_startP1_e1.0}.json -> fig_box3d_start.png, stdout
#   P0 : the stages of all earlier runs (100,200 ; 300 ; 500 Hz)      P1 : one more stage at 100 Hz in front, wall step of that stage = start error / 10
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
H = Path(__file__).resolve().parent; OK = 10.0; TH = np.array([0, 0, 0, 5, 4, 3.0])
CASES = [("P0", "0.1", ""), ("P0", "0.2", "_startP0_e0.2"), ("P0", "0.5", "_startP0_e0.5"), ("P1", "0.5", "_startP1_e0.5"), ("P1", "1.0", "_startP1_e1.0")]
NAME = {"P0": "従来の段階", "P1": "100 Hz の段階を追加"}; COL = {"P0": "#d62728", "P1": "#1f4e8c"}; MK = {10: "o", 40: "s"}
def rows(tag, M):
    out = []
    for s in range(3):
        d = json.loads((H/f"ident_box3d_M{M}_s{s}_f500_w10{tag}.json").read_text()); rec = d["recon_dB"]
        out.append(dict(seed=s, s_rms=float(1e3*np.sqrt(np.mean((np.array(d["theta0"]) - TH)**2))), w=d["wall_rms_mm"], J=d["J_est"], Jt=d["J_true"], stage=[x["wall_rms_mm"] for x in d["stages"]],
                        est=float(np.mean(rec["est"])), start=float(np.mean(rec["start"])), true=float(np.mean(rec["true"]))))
    return out
R = {(P, e, M): rows(tag, M) for P, e, tag in CASES for M in (10, 40)}
for (P, e, M), rr in R.items():
    ok = [r for r in rr if r["w"] < OK]; ng = [r for r in rr if r["w"] >= OK]
    print(f"{NAME[P]}，開始 ±{float(e)*100:.0f} cm，マイク {M} 本：成功 {len(ok)}/3 | 開始 RMS {min(r['s_rms'] for r in rr):.0f}〜{max(r['s_rms'] for r in rr):.0f} mm"
          + (f" | 成功：壁 {[round(r['w'], 1) for r in ok]} mm，再構成 {np.mean([r['est'] for r in ok]):.1f} dB（開始の形状のまま {np.mean([r['start'] for r in ok]):.1f}，真の形状 {np.mean([r['true'] for r in ok]):.1f}），目的関数 {[round(r['J'], 1) for r in ok]}" if ok else "")
          + (f" | 失敗：壁 {[round(r['w']) for r in ng]} mm，再構成 {[round(r['est'], 1) for r in ng]} dB，目的関数 {[round(r['J'], 1) for r in ng]}" if ng else ""))
    print("    段階ごとの壁 RMS mm：" + " / ".join(f"試行 {r['seed'] + 1} " + "→".join(f"{v:.0f}" if v >= 10 else f"{v:.1f}" for v in [r["s_rms"]] + r["stage"]) for r in rr))
for M in (10, 40):
    a = [r for (p, e, m), rr in R.items() if m == M for r in rr]; ok = [r for r in a if r["w"] < OK]; ng = [r for r in a if r["w"] >= OK]
    print(f"マイク {M} 本：目的関数 成功 {min(r['J'] for r in ok):.1f}〜{max(r['J'] for r in ok):.1f}（{len(ok)} 回），失敗 {min(r['J'] for r in ng):.1f}〜{max(r['J'] for r in ng):.1f}（{len(ng)} 回），真の形状での値 {min(r['Jt'] for r in a):.1f}〜{max(r['Jt'] for r in a):.1f}")
fig, ax = plt.subplots(1, 3, figsize=(18, 5.3))
for P, ms in (("P1", 10), ("P0", 5.5)):
    for M in (10, 40):
        a = [r for (p, e, m), rr in R.items() if p == P and m == M for r in rr]; kw = dict(color=COL[P], marker=MK[M], mfc="none" if M == 10 else COL[P], mew=1.6, ms=ms, ls="", alpha=0.9)
        ax[0].plot([r["s_rms"]/10 for r in a], [r["w"] for r in a], label=f"{NAME[P]}，マイク {M} 本", **kw); ax[2].plot([r["s_rms"]/10 for r in a], [r["est"] for r in a], label=f"同定後：{NAME[P]}，{M} 本", **kw)
a = [r for (p, e, m), rr in R.items() if (p, e) != ("P1", "0.5") for r in rr]; ax[2].plot([r["s_rms"]/10 for r in a], [r["start"] for r in a], "x", color="0.45", ms=7, mew=1.5, label="開始の形状のまま（同定なし）")
ax[0].axhline(OK, color="k", lw=1, ls=":"); ax[0].set_yscale("log")
for a_ in (ax[0], ax[2]): a_.set_xscale("log"); a_.set_xticks([7, 10, 20, 30, 50, 70]); a_.set_xticklabels(["7", "10", "20", "30", "50", "70"]); a_.minorticks_off()
ax[0].set_xlabel("開始時の壁の誤差 [cm]（6 面の RMS）"); ax[0].set_ylabel("同定後の壁の誤差 [mm]（6 面の RMS）"); ax[0].set_title("(a) 同定後の壁の誤差（1 点 = 1 試行，点線 = 成功の基準 10 mm）"); ax[0].legend(fontsize=9, loc="upper left")
x = np.arange(len(CASES)); wd = 0.36
for k, M in enumerate((10, 40)):
    n = [sum(r["w"] < OK for r in R[(P, e, M)]) for P, e, _ in CASES]; ax[1].bar(x + (k - 0.5)*wd, n, wd, color=[COL[P] for P, _, _ in CASES], alpha=0.45 if M == 10 else 0.95, edgecolor="k", lw=0.6)
    for xi, ni in zip(x, n): ax[1].text(xi + (k - 0.5)*wd, ni + 0.05, f"{ni}/3", ha="center", fontsize=10)
ax[1].set_xticks(x); ax[1].set_xticklabels([f"{'従来' if P == 'P0' else '追加'}\n±{float(e)*100:.0f} cm" for P, e, _ in CASES]); ax[1].set_xlabel("段階（従来 = 赤，100 Hz の段階を追加 = 青）と 開始時の壁の誤差の指定値"); ax[1].set_ylim(0, 3.6); ax[1].set_ylabel("成功した試行の数（3 試行中）"); ax[1].set_title("(b) 成功の数（淡い棒 = マイク 10 本，濃い棒 = 40 本）")
ax[2].set_xlabel("開始時の壁の誤差 [cm]（6 面の RMS）"); ax[2].set_ylabel("音場の再構成誤差 [dB]（100〜500 Hz の平均）"); ax[2].set_title("(c) 音場の再構成：開始の形状のまま と 同定後"); ax[2].legend(fontsize=9, loc="center", bbox_to_anchor=(0.47, 0.42))
for a_ in ax: a_.grid(alpha=0.3, which="both")
fig.suptitle("与える概略形状はどこまで粗くてよいか（3 次元）：直方体 5 × 4 × 3 m（平らな壁），開始時の壁の誤差 ±10 cm〜±1 m，各 3 試行", fontsize=12)
fig.tight_layout(); fig.savefig(H/"fig_box3d_start.png", dpi=120); print("saved fig_box3d_start.png")

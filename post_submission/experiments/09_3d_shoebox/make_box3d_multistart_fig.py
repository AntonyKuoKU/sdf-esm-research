# Multi-start in 3-D: five start boxes per trial, keep the one with the smallest final objective (queue_multistart.sh).
# ident_box3d_M{10,40}_s{0,1,2}_f500_w10_startP1_e{0.5,1.0}{,_k1,_k2,_k3,_k4}.json -> fig_box3d_multistart.png, stdout
#   start 0 (no suffix) : the given rough shape (run of queue_start_err.sh)      starts 1..4 (_k*) : the given shape with every wall shifted by start error x U(-1, 1)
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
H = Path(__file__).resolve().parent; LAB = {"0.5": "±50 cm", "1.0": "±1 m"}; OK = 10.0; K = 5; ES = ("0.5", "1.0"); MS = (10, 40); NS = 3
def load(e, M, s, k):
    d = json.loads((H/f"ident_box3d_M{M}_s{s}_f500_w10_startP1_e{e}{f'_k{k}' if k else ''}.json").read_text()); th = np.array(d["theta_true"])
    return dict(w=d["wall_rms_mm"], J=d["J_est"], Jt=d["J_true"], s_rms=float(1e3*np.sqrt(np.mean((np.array(d["theta0"]) - th)**2))), err=np.array(d["wall_err_mm"]), est=float(np.mean(d["recon_dB"]["est"])))
R = {(e, M, s): [load(e, M, s, k) for k in range(K)] for e in ES for M in MS for s in range(NS)}
SEL = {key: int(np.argmin([r["J"] for r in rr])) for key, rr in R.items()}
for e in ES:
    for M in MS:
        keys = [(e, M, s) for s in range(NS)]; n0 = sum(R[k][0]["w"] < OK for k in keys); nx = sum(r["w"] < OK for k in keys for r in R[k][1:]); ns = sum(R[k][SEL[k]]["w"] < OK for k in keys); na = sum(any(r["w"] < OK for r in R[k]) for k in keys)
        print(f"開始 {LAB[e]}，マイク {M} 本：開始値 0 だけ {n0}/{NS} | 追加の開始値 {nx}/{NS*(K - 1)} | 目的関数で選んだ解 {ns}/{NS} | 5 つのどれかが成功 {na}/{NS}"
              f" | 開始時の RMS：開始値 0 {min(R[k][0]['s_rms'] for k in keys):.0f}〜{max(R[k][0]['s_rms'] for k in keys):.0f} mm，追加 {min(r['s_rms'] for k in keys for r in R[k][1:]):.0f}〜{max(r['s_rms'] for k in keys for r in R[k][1:]):.0f} mm")
        for k in keys:
            rr = R[k]; print(f"    試行 {k[2] + 1}：壁 RMS mm " + " / ".join(f"{r['w']:.1f}" if r["w"] < OK else f"{r['w']:.0f}" for r in rr) + " | 目的関数 " + " / ".join(f"{r['J']:.1f}" for r in rr) + f" | 選択 = 開始値 {SEL[k]}（壁 {rr[SEL[k]]['w']:.1f} mm，再構成 {rr[SEL[k]]['est']:.1f} dB）")
for M in MS:
    a = [r for (e, m, s), rr in R.items() if m == M for r in rr]; ok = [r for r in a if r["w"] < OK]; ng = [r for r in a if r["w"] >= OK]
    print(f"マイク {M} 本：目的関数 成功 {min(r['J'] for r in ok):.1f}〜{max(r['J'] for r in ok):.1f}（{len(ok)} 回），失敗 {min(r['J'] for r in ng):.1f}〜{max(r['J'] for r in ng):.1f}（{len(ng)} 回）| マイク 1 本あたり 成功 {min(r['J'] for r in ok)/M:.1f}〜{max(r['J'] for r in ok)/M:.1f}，失敗 {min(r['J'] for r in ng)/M:.1f}〜{max(r['J'] for r in ng)/M:.1f} | 真の形状での値 {min(r['Jt'] for r in a):.1f}〜{max(r['Jt'] for r in a):.1f}")
ng = [r for rr in R.values() for r in rr if r["w"] >= OK]; far = [np.sort(np.abs(r["err"]))[::-1] for r in ng]
one = [f for f in far if f[0] > 1000 and f[1] < 100]; print(f"失敗 {len(ng)} 回のうち，1 面だけが 1 m 以上ずれ，残りの 5 面が 10 cm 未満のもの：{len(one)} 回（ずれ {min(f[0] for f in one):.0f}〜{max(f[0] for f in one):.0f} mm，残りの面の最大 {max(f[1] for f in one):.0f} mm）")
print("成功した解どうしの差（同じ試行）：壁 RMS の最大差 " + f"{max(max(r['w'] for r in rr if r['w'] < OK) - min(r['w'] for r in rr if r['w'] < OK) for rr in R.values() if any(r['w'] < OK for r in rr)):.2f} mm")

fig, ax = plt.subplots(1, 3, figsize=(18, 5.4)); C0, CX, CS = "#1f4e8c", "#e08214", "#d62728"
for j, e in enumerate(ES):
    a_ = ax[j]; x = 0
    for M in MS:
        for s in range(NS):
            rr = R[(e, M, s)]; sel = SEL[(e, M, s)]
            for k, r in enumerate(rr):
                xx = x + (k - 2)*0.13
                a_.plot(xx, r["w"], marker="o" if k == 0 else "D", color=C0 if k == 0 else CX, mfc=C0 if k == 0 else "none", ms=9 if k == 0 else 7, mew=1.6, ls="", zorder=3)
                if k == sel: a_.plot(xx, r["w"], marker="o", color=CS, mfc="none", ms=17, mew=2.0, ls="", zorder=4)
            x += 1
    a_.axhline(OK, color="k", lw=1, ls=":"); a_.axvline(NS - 0.5, color="0.6", lw=0.8); a_.set_yscale("log"); a_.set_ylim(0.3, 4000)
    a_.set_xticks(range(2*NS)); a_.set_xticklabels([f"{M} 本\n試行 {s + 1}" for M in MS for s in range(NS)]); a_.set_ylabel("同定後の壁の誤差 [mm]（6 面の RMS）")
    n0 = [sum(R[(e, M, s)][0]["w"] < OK for s in range(NS)) for M in MS]; ns = [sum(R[(e, M, s)][SEL[(e, M, s)]]["w"] < OK for s in range(NS)) for M in MS]
    a_.set_title(f"({'ab'[j]}) 開始 {LAB[e]}：成功は 開始値 0 だけ {n0[0]}/{NS}・{n0[1]}/{NS} → 選んだ解 {ns[0]}/{NS}・{ns[1]}/{NS}", fontsize=11)
ax[0].plot([], [], marker="o", color=C0, ls="", ms=9, label="開始値 0（与えた概略形状）"); ax[0].plot([], [], marker="D", color=CX, mfc="none", mew=1.6, ls="", ms=7, label="開始値 1〜4（各面を無作為にずらした形状）")
ax[0].plot([], [], marker="o", color=CS, mfc="none", mew=2.0, ls="", ms=14, label="目的関数が最小の解（選んだ解）"); ax[0].plot([], [], color="k", lw=1, ls=":", label="成功の基準 10 mm"); ax[0].legend(fontsize=9, loc="center left", bbox_to_anchor=(0.0, 0.42))
for M, mk in ((10, "o"), (40, "s")):
    a = [r for (e, m, s), rr in R.items() if m == M for r in rr]
    ax[2].plot([r["J"]/M for r in a], [r["w"] for r in a], marker=mk, color="0.25", mfc="none" if M == 10 else "0.25", ms=7, mew=1.4, ls="", alpha=0.8, label=f"マイク {M} 本（{len(a)} 回）")
ax[2].axhline(OK, color="k", lw=1, ls=":"); ax[2].set_yscale("log"); ax[2].set_ylim(0.3, 4000); ax[2].set_xlabel("最終段階の目的関数（負の対数周辺尤度）÷ マイクの本数"); ax[2].set_ylabel("同定後の壁の誤差 [mm]（6 面の RMS）")
ax[2].set_title("(c) 目的関数と壁の誤差（全 60 回）", fontsize=11); ax[2].legend(fontsize=9, loc="center left")
for a_ in ax: a_.grid(alpha=0.3, which="both")
fig.suptitle("複数の開始値から始めて目的関数が最小の解を選ぶ（3 次元）：直方体 5 × 4 × 3 m（平らな壁），開始値 5 個 × 各 3 試行（左 3 つ = マイク 10 本，右 3 つ = 40 本）", fontsize=12)
fig.tight_layout(); fig.savefig(H/"fig_box3d_multistart.png", dpi=120); print("saved fig_box3d_multistart.png")

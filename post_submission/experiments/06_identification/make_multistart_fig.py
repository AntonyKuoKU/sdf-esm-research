# 5-3 (d): multi-start.  Five start rooms per trial, keep the one with the smallest final objective (queue_multistart.sh).
# 5-3d_likelihood/ident_lik_msd_e{0.5,1.0}_M{10,40}_s{0..4}_k{0..4}.json -> fig_multistart.png, stdout
#   k = 0 : the given rough shape      k = 1..4 : the given shape with every wall shifted by start error x U(-1, 1)
# python make_multistart_fig.py first : summary of the first attempt (tag _ms_, grid = true bounding box + 0.5 m) -> multistart_first_attempt.json (no figure)
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
H = Path(__file__).resolve().parent; D = H/"5-3d_likelihood"; LAB = {"0.5": "±50 cm", "1.0": "±1 m"}; OK = 10.0; K = 5; ES = ("0.5", "1.0"); MS = (10, 40); NS = 5
TH = np.array([0, 0, 5, 4.0]); BB = (-0.06, -0.0571, 5.0527, 4.06)             # nominal walls; bounding box of the true (wobbly) room
FIRST = len(sys.argv) > 1 and sys.argv[1] == "first"; TAG = "_ms_" if FIRST else "_msd_"
def corner_out(th0, m=0.5):   # a corner of the start room outside the grid "true bounding box + m"
    o = [th0[0] < BB[0] - m, th0[1] < BB[1] - m, th0[2] > BB[2] + m, th0[3] > BB[3] + m]; return bool((o[0] or o[2]) and (o[1] or o[3]))
def load(tag, e, M, s, k):
    f = D/f"ident_lik{tag}e{e}_M{M}_s{s}_k{k}.json"
    if not f.exists(): return dict(w=np.inf, J=np.inf, s_rms=np.nan, est=np.nan, th0=None, err=None, out=None)          # the run stopped at the first iteration
    r = json.loads(f.read_text())["runs"][0]; th0 = np.array(r["theta0"]); est = [v for v in r["recon_dB"]["est"] if v is not None]
    return dict(w=r["wall_rms_mm"], J=r["stages"][-1]["obj"], s_rms=float(1e3*np.sqrt(np.mean((th0 - TH)**2))), est=float(np.mean(est)) if est else np.nan, th0=th0, err=np.array(r["wall_err_mm"]), out=corner_out(th0))
R = {(e, M, s): [load(TAG, e, M, s, k) for k in range(K)] for e in ES for M in MS for s in range(NS)}
if FIRST:
    out = [dict(start_err=float(e), M=M, trial=s, start=k, theta0=None if r["th0"] is None else np.round(r["th0"], 4).tolist(), corner_outside_grid=r["out"], objective=None if not np.isfinite(r["J"]) else round(r["J"], 2),
                wall_rms_mm=None if not np.isfinite(r["w"]) else round(r["w"], 2)) for (e, M, s), rr in R.items() for k, r in enumerate(rr)]
    a = [o for o in out if o["corner_outside_grid"] or o["theta0"] is None]; print(f"first attempt: {len(a)} of {len(out)} start rooms with a corner outside the grid (or stopped at once), of which {sum(o['wall_rms_mm'] is not None and o['wall_rms_mm'] < OK for o in a)} succeeded; "
                                                                                    f"the others: {sum(o['wall_rms_mm'] < OK for o in out if o not in a)} of {len(out) - len(a)} succeeded")
    (H/"multistart_first_attempt.json").write_text(json.dumps(dict(note="first attempt of the multi-start (tag _ms_): the boundary was extracted on a grid covering the bounding box of the TRUE room + 0.5 m; start rooms with a corner outside that grid were sampled wrongly. theta0 = start walls x0, y0, x1, y1 [m]; objective and wall_rms_mm = null: the run stopped at the first iteration.", runs=out), indent=1) + "\n"); sys.exit()
SEL = {key: int(np.argmin([r["J"] for r in rr])) for key, rr in R.items()}
for e in ES:
    old = {M: {r["seed"]: r for r in json.loads((D/f"ident_lik_start_P1_e{e}_M{M}.json").read_text())["runs"]} for M in MS}
    for M in MS:
        keys = [(e, M, s) for s in range(NS)]; n0 = sum(R[k][0]["w"] < OK for k in keys); nx = sum(r["w"] < OK for k in keys for r in R[k][1:]); ns = sum(R[k][SEL[k]]["w"] < OK for k in keys); na = sum(any(r["w"] < OK for r in R[k]) for k in keys)
        print(f"開始 {LAB[e]}，マイク {M} 本：開始値 0 だけ {n0}/{NS}（追記 12/24 の実行 {sum(o['wall_rms_mm'] < OK for o in old[M].values())}/{NS}）| 追加の開始値 {nx}/{NS*(K - 1)} | 目的関数で選んだ解 {ns}/{NS} | 5 つのどれかが成功 {na}/{NS}"
              f" | 開始時の RMS：開始値 0 {min(R[k][0]['s_rms'] for k in keys):.0f}〜{max(R[k][0]['s_rms'] for k in keys):.0f} mm，追加 {np.nanmin([r['s_rms'] for k in keys for r in R[k][1:]]):.0f}〜{np.nanmax([r['s_rms'] for k in keys for r in R[k][1:]]):.0f} mm")
        for k in keys:
            rr = R[k]; o = old[M][k[2]]; print(f"    試行 {k[2] + 1}：壁 RMS mm " + " / ".join(f"{r['w']:.1f}" if r["w"] < OK else f"{r['w']:.0f}" for r in rr) + " | 目的関数 " + " / ".join(f"{r['J']:.1f}" for r in rr)
                                              + f" | 選択 = 開始値 {SEL[k]}（壁 {rr[SEL[k]]['w']:.1f} mm，再構成 {rr[SEL[k]]['est']:.1f} dB）| 追記 12/24 の実行：壁 {o['wall_rms_mm']:.1f} mm，目的関数 {o['stages'][-1]['obj']:.1f}")
A = [dict(r, M=M) for (e, M, s), rr in R.items() for r in rr if np.isfinite(r["J"])]
for M in MS:
    a = [r for r in A if r["M"] == M]; ok = [r for r in a if r["w"] < OK]; ng = [r for r in a if r["w"] >= OK]
    print(f"マイク {M} 本：目的関数 成功 {min(r['J'] for r in ok):.1f}〜{max(r['J'] for r in ok):.1f}（{len(ok)} 回），失敗 {min(r['J'] for r in ng):.1f}〜{max(r['J'] for r in ng):.1f}（{len(ng)} 回）| マイク 1 本あたり 成功 {min(r['J'] for r in ok)/M:.1f}〜{max(r['J'] for r in ok)/M:.1f}，失敗 {min(r['J'] for r in ng)/M:.1f}〜{max(r['J'] for r in ng)/M:.1f}")
    for lo, hi in ((0, 400), (400, 600), (600, 9999)):
        b = [r for r in a if lo <= r["s_rms"] < hi]; print(f"    開始時の RMS {lo}〜{hi} mm：成功 {sum(r['w'] < OK for r in b)}/{len(b)}")
ng = [r for r in A if r["w"] >= OK]; far = [np.sort(np.abs(r["err"]))[::-1] for r in ng]; one = [f for f in far if f[0] > 1000 and f[1] < 100]
print(f"失敗 {len(ng)} 回のうち，1 面だけが 1 m 以上ずれ，残りの 3 面が 10 cm 未満のもの：{len(one)} 回" + (f"（ずれ {min(f[0] for f in one):.0f}〜{max(f[0] for f in one):.0f} mm，残りの面の最大 {max(f[1] for f in one):.0f} mm）" if one else ""))
print(f"開始時に部屋の角が「真の形状の外接矩形 + 0.5 m」の外にある開始値：{sum(bool(r['out']) for r in A)} 個，うち成功 {sum(r['w'] < OK for r in A if r['out'])} 個 | 途中で止まった実行 {sum(not np.isfinite(r['J']) for rr in R.values() for r in rr)} 個")
d = [max(r["w"] for r in rr if r["w"] < OK) - min(r["w"] for r in rr if r["w"] < OK) for rr in R.values() if any(r["w"] < OK for r in rr)]; print(f"成功した解どうしの差（同じ試行）：壁 RMS の最大差 {max(d):.2f} mm")

fig, ax = plt.subplots(1, 3, figsize=(20, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1])); C0, CX, CS = "#1f4e8c", "#e08214", "#d62728"
for j, e in enumerate(ES):
    a_ = ax[j]; x = 0
    for M in MS:
        for s in range(NS):
            rr = R[(e, M, s)]; sel = SEL[(e, M, s)]
            for k, r in enumerate(rr):
                if not np.isfinite(r["w"]): continue
                xx = x + (k - 2)*0.14
                a_.plot(xx, r["w"], marker="o" if k == 0 else "D", color=C0 if k == 0 else CX, mfc=C0 if k == 0 else "none", ms=8 if k == 0 else 6, mew=1.5, ls="", zorder=3)
                if k == sel: a_.plot(xx, r["w"], marker="o", color=CS, mfc="none", ms=15, mew=1.9, ls="", zorder=4)
            x += 1
    a_.axhline(OK, color="k", lw=1, ls=":"); a_.axvline(NS - 0.5, color="0.6", lw=0.8); a_.set_yscale("log"); a_.set_ylim(0.8, 4000)
    a_.set_xticks(range(2*NS)); a_.set_xticklabels([f"{M} 本\n試行 {s + 1}" for M in MS for s in range(NS)], fontsize=9); a_.set_ylabel("同定後の壁の誤差 [mm]（4 面の RMS）")
    n0 = [sum(R[(e, M, s)][0]["w"] < OK for s in range(NS)) for M in MS]; ns = [sum(R[(e, M, s)][SEL[(e, M, s)]]["w"] < OK for s in range(NS)) for M in MS]
    a_.set_title(f"({'ab'[j]}) 開始 {LAB[e]}：成功は 開始値 0 だけ {n0[0]}/{NS}・{n0[1]}/{NS} → 選んだ解 {ns[0]}/{NS}・{ns[1]}/{NS}", fontsize=11)
ax[0].plot([], [], marker="o", color=C0, ls="", ms=8, label="開始値 0（与えた概略形状）"); ax[0].plot([], [], marker="D", color=CX, mfc="none", mew=1.5, ls="", ms=6, label="開始値 1〜4（各面を無作為にずらした形状）")
ax[0].plot([], [], marker="o", color=CS, mfc="none", mew=1.9, ls="", ms=13, label="目的関数が最小の解（選んだ解）"); ax[0].plot([], [], color="k", lw=1, ls=":", label="成功の基準 10 mm"); ax[0].legend(fontsize=9, loc="center left", bbox_to_anchor=(0.0, 0.45))
for M, mk in ((10, "o"), (40, "s")):
    a = [r for r in A if r["M"] == M]; ax[2].plot([r["J"]/M for r in a], [r["w"] for r in a], marker=mk, color="0.25", mfc="none" if M == 10 else "0.25", ms=7, mew=1.4, ls="", alpha=0.8, label=f"マイク {M} 本（{len(a)} 回）")
ax[2].axhline(OK, color="k", lw=1, ls=":"); ax[2].set_yscale("log"); ax[2].set_ylim(0.8, 4000); ax[2].set_xlabel("最終段階の目的関数（負の対数周辺尤度）÷ マイクの本数"); ax[2].set_ylabel("同定後の壁の誤差 [mm]（4 面の RMS）")
ax[2].set_title(f"(c) 目的関数と壁の誤差（全 {len(A)} 回）", fontsize=11); ax[2].legend(fontsize=9, loc="center left")
for a_ in ax: a_.grid(alpha=0.3, which="both")
fig.suptitle("複数の開始値から始めて目的関数が最小の解を選ぶ（2 次元）：矩形 5 × 4 m（真の壁に ±1 cm の起伏），開始値 5 個 × 各 5 試行（左 5 つ = マイク 10 本，右 5 つ = 40 本）", fontsize=12)
fig.tight_layout(); fig.savefig(H/"fig_multistart.png", dpi=120); print("saved fig_multistart.png")

# Size and shape of the wobble of the TRUE walls (flat-wall model, boundary weight 10): 3-D counterpart of ../06_identification/make_wobble_amp_fig.py.
# ident_box3d_M*_s*_f500_w10{,_wob5s0,_wob10s0,_wob20s0,_wob10s1,_wob10s2}.json, fem_box_f*_h*{...}.npz, ../14_3d_crb/crb_3d_box.json -> fig_box3d_wobble_amp.png, stdout
# (a) wall error against the RMS of the wobble;  (b) ratio to the Cramer-Rao bound of the flat-wall model, all conditions;
# (c) reconstruction error at each frequency against the change of the field caused by the wobble.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; RUNS = [(5, 0), (10, 0), (10, 1), (10, 2), (20, 0), (40, 0)]; MS = [5, 10, 20, 40]
CASES = [("", "平ら", 0), ("_wob5s0", "形 1，±5 mm", 5), ("_wob10s0", "形 1，±10 mm", 10), ("_wob20s0", "形 1，±20 mm", 20), ("_wob10s1", "形 2，±10 mm", 10), ("_wob10s2", "形 3，±10 mm", 10)]
C = json.loads((HERE.parent/"14_3d_crb/crb_3d_box.json").read_text()); F = C["freqs"]; HS = ("0.1", "0.1", "0.0625", "0.0625")
def load(M, s, t): return json.loads((HERE/f"ident_box3d_M{M}_s{s}_f500_w10{t}.json").read_text())
def crb(M, s): return [x for x in C["rows"] if x["fset"] == F and x["variant"] == "all" and x["M"] == M and x["seed"] == s][0]["wall_rms_mm"]
K = np.array([crb(*r) for r in RUNS]); big = [i for i, (M, s) in enumerate(RUNS) if M >= 10]; R = {}
for t, name, amp in CASES:
    d = dict(name=name, amp=amp, rms=0.0, mean=0.0, eff=[np.nan]*4, plane=np.zeros(6))
    if t:
        W = np.load(HERE/f"fem_box_f100_h0.1{t}.npz"); m = 1e3*W["wobble_mean"]; d["plane"] = np.array([m[0], m[2], m[4], -m[1], -m[3], -m[5]])
        d["rms"] = float(np.sqrt(np.mean((1e3*W["wobble_rms"])**2))); d["mean"] = float(np.sqrt(np.mean(m**2))); d["eff"] = []
        for f, h in zip(F, HS):
            a, b = [np.load(HERE/f"fem_box_f{f:.0f}_h{h}{u}.npz")["p_ev"] for u in (t, "")]; d["eff"].append(10*np.log10((abs(a - b)**2).sum()/(abs(b)**2).sum()))
    J = [load(*r, t) for r in RUNS]; d["wall"] = np.array([j["wall_rms_mm"] for j in J]); d["rec"] = np.array([j["recon_dB"]["est"] for j in J])
    d["wall_mean"] = np.array([np.sqrt(np.mean((np.array(j["wall_err_mm"]) - d["plane"])**2)) for j in J]); R[t] = d
    print(f"{name:12s} 起伏 RMS {d['rms']:.2f} mm（面の平均変位の RMS {d['mean']:.2f}）| 音場の変化 dB {np.round(d['eff'], 1)} | 壁 RMS mm {np.round(d['wall'], 2)} 平均 {d['wall'].mean():.2f} | 下限との比 {np.round(d['wall']/K, 1)} 平均 {(d['wall']/K).mean():.2f} | "
          f"平均面から {d['wall_mean'].mean():.2f} | 再構成 4 周波数平均（10 本以上）{d['rec'][big].mean():.1f}，500 Hz {d['rec'][big, 3].mean():.1f} dB")
def perM(d, M): return float(np.mean([d["wall"][i] for i, (m, s) in enumerate(RUNS) if m == M]))
print("\n形 1：起伏による増分 sqrt(err^2 - err_平ら^2) / 起伏 RMS")
for M in MS: print(f"  M{M:2d}: 壁 RMS " + " → ".join(f"{perM(R[t], M):.2f}" for t in ("", "_wob5s0", "_wob10s0", "_wob20s0")) + " mm | 係数 " + "，".join(f"{np.sqrt(max(perM(R[t], M)**2 - perM(R[''], M)**2, 0))/R[t]['rms']:.2f}" for t in ("_wob5s0", "_wob10s0", "_wob20s0")))

fig, ax = plt.subplots(1, 3, figsize=(18.5, 5.5)); col = {5: "#7f7f7f", 10: "#1f4e8c", 20: "#2ca02c", 40: "#d62728"}; S1 = ("", "_wob5s0", "_wob10s0", "_wob20s0")
a = ax[0]
for M in MS:
    a.plot([R[t]["rms"] for t in S1], [perM(R[t], M) for t in S1], "o-", color=col[M], label=f"形 1，{M} 本" + ("（3 試行の平均）" if M == 10 else ""))
    for t, mk in (("_wob10s1", "^"), ("_wob10s2", "s")): a.plot(R[t]["rms"], perM(R[t], M), mk, color=col[M], mfc="none", mew=1.8, ms=9)
a.plot([], [], "^", color="k", mfc="none", mew=1.8, ms=9, label="形 2（±10 mm）"); a.plot([], [], "s", color="k", mfc="none", mew=1.8, ms=9, label="形 3（±10 mm）")
a.set_xlabel("真の壁の起伏の RMS [mm]（形 1 は最大 ±0，5，10，20 mm）"); a.set_ylabel("壁の位置誤差 RMS [mm]"); a.set_ylim(0, None); a.set_xlim(-0.2, None); a.grid(alpha=0.3); a.legend(fontsize=9.5); a.set_title("(a) 起伏の大きさと壁の位置誤差", fontsize=12)
a = ax[1]; x = np.arange(len(RUNS)); cc = ["k", "#9ecae1", "#4292c6", "#08519c", "#e6550d", "#31a354"]; mk = ["_", "o", "o", "o", "^", "s"]
for j, (t, name, amp) in enumerate(CASES): a.plot(x + 0.11*(j - 2.5), R[t]["wall"]/K, mk[j], color=cc[j], ms=13 if j == 0 else 8, mew=2.2 if j == 0 else 1.2, label=name)
a.axhline(1, color="k", lw=1); a.set_xticks(x); a.set_xticklabels([f"{M} 本\n試行 {s + 1}" for M, s in RUNS]); a.set_ylabel("壁の位置誤差 / Cramér–Rao 下限（平らな壁のモデル）"); a.set_ylim(0, None); a.grid(alpha=0.3, axis="y"); a.legend(fontsize=9.5, ncol=2); a.set_title("(b) 下限との比", fontsize=12)
a = ax[2]
for j, (t, name, amp) in enumerate(CASES):
    a.plot(F, R[t]["rec"][big].mean(0), "o-" if j < 4 else ("^-" if j == 4 else "s-"), color=cc[j], label=f"再構成：{name}")
    if t in S1[1:]: a.plot(F, R[t]["eff"], "--", color=cc[j], lw=1.3)
a.plot([], [], "--", color="0.3", lw=1.3, label="起伏による音場の変化（形 1，同じ色）"); a.axhline(-30, color="0.5", ls=":", label="観測の雑音（SNR 30 dB）")
a.set_xticks(F); a.set_xlabel("周波数 [Hz]"); a.set_ylabel("NMSE [dB]"); a.grid(alpha=0.3); a.legend(fontsize=8.5); a.set_title("(c) 再構成の誤差（10 本以上の 5 試行の平均）", fontsize=12)
fig.tight_layout(); fig.savefig(HERE/"fig_box3d_wobble_amp.png", dpi=120); print("saved fig_box3d_wobble_amp.png")

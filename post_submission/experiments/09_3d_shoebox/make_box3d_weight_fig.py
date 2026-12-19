# Why the identification of the shoebox did not reach the Cramer-Rao bound, and what the weight of the boundary-condition rows changes.
# ident_box3d_M*_s*_f500{,_esm,_esm_snr50,_esm_snr80,_fem_it300,_esm_it300,_w10,_w100,_w1000,_esm_w100}.json, ../14_3d_crb/crb_3d_box.json,
# ../13_3d_closed_loop/closed_loop_3d_box{,_w10,_w100}.json -> fig_box3d_weight.png, stdout (numbers quoted in README.md)
# (a) wall error vs number of microphones for the weights 1 / 10 / 100 and the bound;  (b) the same for the admittances;
# (c) reconstruction NMSE at unobserved points;  (d) wall error vs noise level with model-generated observations (weight 1).
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; X = HERE.parent; RUNS = [(5, 0), (10, 0), (10, 1), (10, 2), (20, 0), (40, 0)]; MS = [5, 10, 20, 40]
C = json.loads((X/"14_3d_crb/crb_3d_box.json").read_text()); F4 = C["freqs"]
CL = {w: json.loads((X/f"13_3d_closed_loop/closed_loop_3d_box{t}.json").read_text()) for w, t in ((1, ""), (10, "_w10"), (100, "_w100"))}
def load(M, s, tag):
    f = HERE/f"ident_box3d_M{M}_s{s}_f500{tag}.json"
    if not f.exists(): return None
    r = json.loads(f.read_text()); r["beta_rms"] = float(np.sqrt(np.mean(np.sum((np.array(r["betas"]) - np.array(r["beta_true"]))**2, 1)))); return r
def bound(M, s): return [x for x in C["rows"] if x["fset"] == F4 and x["variant"] == "all" and x["M"] == M and x["seed"] == s][0]
def recon(w, M, s, kind="ident"):
    J = CL[w]; name = "exact" if kind == "exact" else f"{kind}_M{M}s{s}"
    return np.array([[r["nmse"] for r in J["rows"] if r["model"] == name and r["M"] == M and r["seed"] == s and r["f"] == f][0] for f in J["freqs"]])


TAG = {1: "", 10: "_w10", 100: "_w100"}; print("マイク 試行 | 下限 壁 mm / beta | 重み 1 / 10 / 100：壁 RMS mm（下限との比），beta RMS（比），再構成 NMSE の平均 dB（7 周波数） | 真のモデル")
for M, s in RUNS:
    b = bound(M, s); out = []
    for w in (1, 10, 100):
        r = load(M, s, TAG[w]); out.append(f"{r['wall_rms_mm']:.1f} ({r['wall_rms_mm']/b['wall_rms_mm']:.1f}), {r['beta_rms']:.4f} ({r['beta_rms']/b['beta_rms']:.1f}), {recon(w, M, s).mean():.1f}")
    print(f" M{M:2d} {s + 1} | {b['wall_rms_mm']:.1f} / {b['beta_rms']:.4f} | " + " | ".join(out) + f" | {recon(1, M, s, 'exact').mean():.1f}")
for w in (1, 10, 100):
    print(f" 重み {w:3d}：全 6 試行の平均 壁 {np.mean([load(M, s, TAG[w])['wall_rms_mm'] for M, s in RUNS]):.1f} mm，再構成 {np.mean([recon(w, M, s) for M, s in RUNS]):.1f} dB；本数ごとの再構成 "
          + " / ".join(f"{np.mean([recon(w, M, s) for (M_, s) in RUNS if M_ == M]):.1f}" for M in MS) + f"；壁だけ同定値 {np.mean([recon(w, M, s, 'identwalls') for M, s in RUNS]):.1f}，beta だけ同定値 {np.mean([recon(w, M, s, 'identbeta') for M, s in RUNS]):.1f}")
print(f" 真のモデルの平均 {np.mean([recon(1, M, s, 'exact') for M, s in RUNS]):.1f} dB；本数ごと " + " / ".join(f"{np.mean([recon(1, M, s, 'exact') for (M_, s) in RUNS if M_ == M]):.1f}" for M in MS))
print("対照（重み 1）：")
for tag, lab in (("_esm", "モデル自身で作った観測"), ("_fem_it300", "FEM，反復 3 倍"), ("_esm_it300", "モデルの観測，反復 3 倍"), ("_esm_snr50", "モデルの観測，SNR 50 dB"), ("_esm_snr80", "モデルの観測，SNR 80 dB"), ("_w1000", "FEM，重み 1000"), ("_esm_w100", "モデルの観測，重み 100")):
    for M, s in RUNS:
        r = load(M, s, tag)
        if r: print(f"  {lab:24s} M{M:2d} 試行 {s + 1}: 壁 {r['wall_rms_mm']:.2f} mm，beta {r['beta_rms']:.4f}，目的関数 推定値 {r['J_est']:.1f} / 真値 {r['J_true']:.1f}，壁ごとの誤差 mm {np.round(r['wall_err_mm'], 1)}")
print("  FEM，重み 1 の壁ごとの誤差:", {f"M{M}s{s}": np.round(load(M, s, "")["wall_err_mm"], 1).tolist() for M, s in RUNS})

fig, ax = plt.subplots(1, 4, figsize=(23, 5.6)); ST = {1: ("#d62728", "o", "重み 1（これまで）"), 10: ("#1f4e8c", "s", "重み 10"), 100: ("#2e8b57", "D", "重み 100")}
for j, (key, lab) in enumerate((("wall_rms_mm", "壁の位置誤差 RMS [mm]"), ("beta_rms", "β の誤差 RMS"))):
    a = ax[j]; a.loglog(MS, [np.median([bound(M, s)[key] for s in range(3)]) for M in MS], "k-", lw=2.2, label="Cramér–Rao 下限")
    for w, (c, m, l) in ST.items():
        a.loglog([M*(1 + 0.04*(w > 1) + 0.04*(w > 10)) for M, s in RUNS], [load(M, s, TAG[w])[key] for M, s in RUNS], m, color=c, ms=8, mfc="none", mew=1.8, label=l)
    a.loglog([M*0.95 for M, s in RUNS], [load(M, s, "_esm")[key] for M, s in RUNS], "x", color="#d62728", ms=7, label="重み 1，モデル自身で作った観測")
    a.set_xticks(MS); a.set_xticklabels([str(M) for M in MS]); a.minorticks_off(); yt = [0.5, 1, 2, 5] if j == 0 else [0.002, 0.005, 0.01, 0.02]; a.set_yticks(yt); a.set_yticklabels([f"{v:g}" for v in yt])
    a.set_xlabel("マイクの本数"); a.set_ylabel(lab); a.grid(alpha=0.3, which="both"); a.legend(fontsize=9, loc="lower left")
    a.set_title(f"({'ab'[j]}) 同定の誤差：{lab.split(' RMS')[0]}", fontsize=12)
a = ax[2]
for w, (c, m, l) in ST.items(): a.semilogx([M*(1 + 0.04*(w > 1) + 0.04*(w > 10)) for M, s in RUNS], [recon(w, M, s).mean() for M, s in RUNS], m, color=c, ms=8, mfc="none", mew=1.8, label="同定したモデル，" + l)
a.semilogx(MS, [np.mean([recon(1, M, s, "exact") for (M_, s) in RUNS if M_ == M]) for M in MS], "k^-", label="真の壁と β")
a.semilogx(MS, [np.mean([recon(1, M, s, "start") for (M_, s) in RUNS if M_ == M]) for M in MS], "x:", color="0.5", label="初期値のモデル")
a.set_xticks(MS); a.set_xticklabels([str(M) for M in MS]); a.minorticks_off(); a.set_xlabel("マイクの本数"); a.set_ylabel("再構成 NMSE [dB]（100〜500 Hz の 7 周波数の平均）"); a.grid(alpha=0.3); a.set_ylim(-46, 12); a.legend(fontsize=9, loc="upper center", ncol=2)
a.set_title("(c) 未観測点での音場の再構成", fontsize=12)
a = ax[3]; SN = [30, 50, 80]
for M, c in ((10, "#1f4e8c"), (40, "#2e8b57")):
    a.semilogy(SN, [load(M, 0, t)["wall_rms_mm"] for t in ("_esm", "_esm_snr50", "_esm_snr80")], "o-", color=c, mfc="none", mew=1.8, ms=8, label=f"マイク {M} 本（重み 1，モデル自身で作った観測）")
    a.semilogy(SN, [bound(M, 0)["wall_rms_mm"]*10**(-(sn - 30)/20) for sn in SN], "--", color=c, lw=1, label=f"下限，{M} 本（雑音に比例）")
a.set_xticks(SN); a.set_xlabel("SNR [dB]"); a.set_ylabel("壁の位置誤差 RMS [mm]"); a.grid(alpha=0.3, which="both"); a.legend(fontsize=9, loc="upper right"); a.set_title("(d) 雑音を下げたときの誤差（重み 1）", fontsize=12)
fig.tight_layout(); fig.savefig(HERE/"fig_box3d_weight.png", dpi=130); print("saved fig_box3d_weight.png")

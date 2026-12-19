# Tables and figure of the 3-D Cramer-Rao bounds.  crb_3d_{box,l,bump,bump_A}.json + the identification results of 09 / 11 / 12 and the
# reconstruction results of 13 -> fig_crb_3d.png, stdout (numbers quoted in README.md)
# (a)(b) shoebox: bound and actual error of the walls / admittances after each stage;  (d)(e) the same for the L-room;
# (c) L-room, 10 microphones: bound and actual error of each wall;  (f) bound of the bump height vs number of microphones.
import json, glob
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; X = HERE.parent; CM = {5: "#7b3294", 10: "#1f4e8c", 20: "#c05621", 40: "#2e8b57"}
J = {r: json.loads((HERE/f"crb_3d_{r}.json").read_text()) for r in ("box", "l", "bump", "bump_A")}
def rows(room, fs, var="all", **kw): return [r for r in J[room]["rows"] if r["fset"] == fs and r["variant"] == var and r["ok"] and all(r[k] == v for k, v in kw.items())]
def med(room, fs, key, M, var="all"):
    v = [key(r) for r in rows(room, fs, var, M=M)]; return float(np.median(v)) if v else np.nan
SETS = [[100.0, 200.0], [100.0, 200.0, 300.0], [100.0, 200.0, 300.0, 500.0]]; SLAB = ["100・200 Hz", "＋ 300 Hz", "＋ 500 Hz"]
IDENT = {"box": sorted(glob.glob(str(X/"09_3d_shoebox/ident_box3d_M*_s*_f500.json"))), "l": sorted(glob.glob(str(X/"11_3d_lroom/ident_l3d_M*_s*_w4.json")))}


def actual(room):
    """identification runs: errors after each stage -> list of dict(M, seed, wall_rms_mm [3], beta_rms [3], wall_err_mm (final))"""
    out = []; tt, bt = np.array(J[room]["theta"]), np.array(J[room]["betas"])
    for f in IDENT[room]:
        r = json.loads(Path(f).read_text()); st = r["stages"]; assert [s["freqs"] for s in st] == SETS
        out.append(dict(M=r["args"]["M"], seed=r["args"]["seed"], wall_rms_mm=[1e3*np.sqrt(np.mean((np.array(s["theta"]) - tt)**2)) for s in st],
                        beta_rms=[np.sqrt(np.mean(np.sum((np.array(s["betas"]) - bt)**2, 1))) for s in st], wall_err_mm=(1e3*(np.array(r["theta"]) - tt)).tolist()))
    return sorted(out, key=lambda a: (a["M"], a["seed"]))


ACT = {room: actual(room) for room in ("box", "l")}; CL = json.loads((X/"13_3d_closed_loop/closed_loop_3d_summary.json").read_text())
for room, ja in (("box", "直方体"), ("l", "L 形")):
    print(f"\n===== {ja}：下限（マイク配置 3 通りの中央値）")
    for fs in [[f] for f in J[room]["freqs"]] + SETS:
        print(f"  {str([int(f) for f in fs]):22s} 壁 RMS [mm] " + " ".join(f"M{M} {med(room, fs, lambda r: r['wall_rms_mm'], M):6.1f}" for M in J[room]["Ms"]) + " | beta RMS " + " ".join(f"M{M} {med(room, fs, lambda r: r['beta_rms'], M):.4f}" for M in J[room]["Ms"]))
    print("  壁だけ未知 / beta だけ未知（全周波数）: " + " ".join(f"M{M} {med(room, SETS[-1], lambda r: r['wall_rms_mm'], M, 'walls'):.2f} mm / {med(room, SETS[-1], lambda r: r['beta_rms'], M, 'beta'):.4f}" for M in J[room]["Ms"]))
    print("  実際の同定（同じマイク配置の下限との比）")
    for a in ACT[room]:
        c = [rows(room, fs, M=a["M"], seed=a["seed"]) for fs in SETS]; cw = [x[0]["wall_rms_mm"] if x else np.nan for x in c]; cb = [x[0]["beta_rms"] if x else np.nan for x in c]
        print(f"   M{a['M']:2d} 試行 {a['seed'] + 1}: 壁 {' → '.join(f'{v:5.1f}' for v in a['wall_rms_mm'])} mm（下限 {' → '.join(f'{v:5.1f}' for v in cw)}；比 {' / '.join(f'{v/w:.1f}' for v, w in zip(a['wall_rms_mm'], cw))}）| "
              f"beta {' → '.join(f'{v:.4f}' for v in a['beta_rms'])}（下限 {' → '.join(f'{v:.4f}' for v in cb)}；比 {' / '.join(f'{v/w:.1f}' for v, w in zip(a['beta_rms'], cb))}）")
    print("  下限を音場に伝播した NMSE [dB]（全周波数で同定した場合，周波数ごと；全体 | 壁の共分散だけ | beta の共分散だけ）と 13 の実測")
    for M in J[room]["Ms"]:
        rr = rows(room, SETS[-1], M=M)
        if not rr: continue
        g = lambda k: " / ".join(f"{np.median([r['pred_db'][f'{f:.0f}'][k] for r in rr]):.0f}" for f in J[room]["freqs"])
        ms = [R for R in CL[room]["runs"] if R["M"] == M]; fi = [CL[room]["freqs"].index(f) for f in J[room]["freqs"]]
        print(f"   M{M:2d}: {g('full')} | {g('walls')} | {g('beta')} | 実測 " + "; ".join(" / ".join(f"{R['ident'][i]:.0f}" for i in fi) for R in ms))
    names = J[room]["names"]; nw = len(J[room]["theta"])
    for M in J[room]["Ms"]: print(f"   M{M:2d} 壁ごとの下限 [mm] " + " ".join(f"{n} {1e3*med(room, SETS[-1], lambda r, n=n: r['std'][n], M):.1f}" for n in names[:nw]))
for room in ("bump", "bump_A"):
    ft = J[room]["feat"]; print(f"\n===== 凸部（面 {ft[0]:.0f}，W {ft[3]} m，a {ft[4]} m）：下限（中央値）")
    for fs in [[f] for f in J[room]["freqs"]] + SETS:
        print(f"  {str([int(f) for f in fs]):22s} 高さ a [mm] " + " ".join(f"M{M} {1e3*med(room, fs, lambda r: r['std']['a'], M):7.1f}" for M in J[room]["Ms"]) + " | 中心 c1 " + " ".join(f"{1e3*med(room, fs, lambda r: r['std']['c1'], M):6.1f}" for M in J[room]["Ms"])
              + " | 半径 W " + " ".join(f"{1e3*med(room, fs, lambda r: r['std']['W'], M):6.1f}" for M in J[room]["Ms"]))
    print("  全周波数：凸部を既知とした壁 RMS / beta RMS " + " ".join(f"M{M} {med(room, SETS[-1], lambda r: r['wall_rms_mm'], M, 'nofeat'):.2f} / {med(room, SETS[-1], lambda r: r['beta_rms'], M, 'nofeat'):.4f}" for M in J[room]["Ms"])
          + " ；凸部も未知 " + " ".join(f"M{M} {med(room, SETS[-1], lambda r: r['wall_rms_mm'], M):.2f} / {med(room, SETS[-1], lambda r: r['beta_rms'], M):.4f}" for M in J[room]["Ms"]))
BUMP = {}
for f in sorted(glob.glob(str(X/"12_3d_bump/ident_bump3d_*_res_M*_dsigl1_s*.json"))):
    r = json.loads(Path(f).read_text()); BUMP.setdefault("bump" if r["args"]["name"].startswith("f0") else "bump_A", []).append((r["args"]["M"], abs(r["feat_peak_est_mm"] - r["feat_peak_true_mm"])))
print("\n12 のニューラル残差（上限つき ＋ Laplace）の頂点の誤差 [mm]:", {k: sorted(v) for k, v in BUMP.items()})

fig, axs = plt.subplots(2, 3, figsize=(20, 11)); x = np.arange(3)
for i, (room, ja) in enumerate((("box", "直方体"), ("l", "L 形"))):
    for j, (key, lab, unit) in enumerate((("wall_rms_mm", "壁の位置誤差 RMS", "[mm]"), ("beta_rms", "β の誤差 RMS", ""))):
        a = axs[i, j]
        for M in J[room]["Ms"]:
            a.semilogy(x, [med(room, fs, lambda r: r[key], M) for fs in SETS], "-", color=CM[M], lw=2, label=f"下限，マイク {M} 本")
            for k, r in enumerate([q for q in ACT[room] if q["M"] == M]): a.semilogy(x + 0.04*(k - 1), r[key], "o--", color=CM[M], lw=0.8, ms=7, mfc="none", mew=1.6, label=f"同定の実際の誤差，{M} 本" if k == 0 else None)
        a.set_xticks(x); a.set_xticklabels(SLAB); a.set_xlabel("同定に使った周波数（段階）"); a.set_ylabel(f"{lab} {unit}"); a.grid(alpha=0.3, which="both"); a.set_ylim(top=a.get_ylim()[1]*5); a.legend(fontsize=8.5, ncol=2, loc="upper right")
        a.set_title(f"({'abde'[2*i + j]}) {ja}：{lab}（実線＝下限，丸＝同定結果）", fontsize=12)
a = axs[0, 2]; names = J["l"]["names"][:8]; lab = ["x = 0", "y = 0", "x = 4", "y = 6", "x = 2\n（凹部）", "y = 3\n（凹部）", "床", "天井"]; xx = np.arange(8)
a.bar(xx, [1e3*med("l", SETS[-1], lambda r, n=n: r["std"][n], 10) for n in names], 0.6, color="#9ecae1", label="下限（標準偏差），マイク 10 本")
for k, r in enumerate([q for q in ACT["l"] if q["M"] == 10]): a.plot(xx + 0.12*(k - 1), np.abs(r["wall_err_mm"]), "o", color=CM[10], ms=7, mfc="none", mew=1.6, label="同定の実際の誤差（10 本，3 試行）" if k == 0 else None)
a.set_xticks(xx); a.set_xticklabels(lab); a.set_ylabel("壁の位置誤差 [mm]"); a.grid(alpha=0.3, axis="y"); a.legend(fontsize=9, loc="upper left"); a.set_title("(c) L 形：壁ごとの下限と実際の誤差（マイク 10 本，全周波数）", fontsize=12)
a = axs[1, 2]; Ms = J["bump"]["Ms"]
for room, ls, nm in (("bump", "-", "凸部 1（半径 0.7 m，高さ 0.30 m）"), ("bump_A", "--", "凸部 2（半径 0.5 m，高さ 0.20 m）")):
    for fs, c, sl in zip(SETS, ("#bdbdbd", "#737373", "#000000"), ("100・200 Hz", "〜300 Hz", "〜500 Hz")): a.loglog(Ms, [1e3*med(room, fs, lambda r: r["std"]["a"], M) for M in Ms], ls, marker="s", color=c, label=f"下限：{nm}，{sl}")
    if room in BUMP: a.loglog(*zip(*BUMP[room]), "o" if room == "bump" else "^", color="#d62728", ms=8, mfc="none", mew=1.6, ls="", label=f"ニューラル残差の頂点の誤差：{nm.split('（')[0]}")
a.set_xticks(Ms); a.set_xticklabels([str(M) for M in Ms]); a.minorticks_off(); a.set_xlabel("マイクの本数"); a.set_ylabel("凸部の高さの誤差 [mm]"); a.grid(alpha=0.3, which="both"); a.set_ylim(0.004, 500); a.legend(fontsize=8, loc="lower left", ncol=1)
a.set_title("(f) 凸部の高さ：形と壁を既知とした場合の下限と，12 の同定結果", fontsize=12)
fig.tight_layout(); fig.savefig(HERE/"fig_crb_3d.png", dpi=130); print("saved fig_crb_3d.png")

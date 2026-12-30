# Figure and table for the all-at-once identification in 3-D (run_ident_all3d.py, queue_all.sh).  -> fig_all3d.png, stdout
# (a) displacement of the wall x = 0: truth and one estimate; (b) cut through the centre of the bump for every trial of the full model;
# (c) errors of walls / bump / object for every trial and model; (d) reconstruction error at points that were not observed, per frequency.
import json, glob
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; R = {}
for f in sorted(glob.glob(str(HERE/"ident_all3d_*_M*_s?.json"))):
    d = json.loads(Path(f).read_text()); a = d["args"]; R[(a["model"], a["M"], a["seed"])] = d
GROUPS = [("full", 40, "提案（残差 ＋ 球），40 本", "#c53030", "D"), ("full", 10, "提案（残差 ＋ 球），10 本", "#dd8a2b", "D"), ("noobj", 40, "球なし（残差のみ），40 本", "#2b6cb0", "o"),
          ("nores", 40, "残差なし（直方体 ＋ 球），40 本", "#2e8b57", "s"), ("box", 40, "直方体のみ，40 本", "0.45", "v")]
runs = lambda m, M: [R[k] for k in sorted(R) if k[0] == m and k[1] == M]
def face0(d, m, M, s):
    z = np.load(HERE/f"ident_all3d_{m}_M{M}_s{s}_surface.npz"); k = z["fid"] == 0; P = z["P"][k]; ys, zs = np.unique(P[:, 1]), np.unique(P[:, 2])
    o = np.lexsort((P[:, 1], P[:, 2])); return ys, zs, 1e3*z["h_true"][k][o].reshape(len(zs), len(ys)), 1e3*z["h_est"][k][o].reshape(len(zs), len(ys))

# ---------------------------------------------------------------- table
print("model M seed | 壁 RMS mm (初期) | max|Δβ| | 凸部 峰 mm / 形 RMS mm | 平らな部分 RMS mm | 球 中心 mm / 半径 mm | J(推定) J(真) | 再構成 dB @100, 200, 300, 500 Hz：推定 | 初期値 | 真のモデル")
for m, M, lab, _, _ in GROUPS:
    for d in runs(m, M):
        th0, tht = np.array(d["theta0"]), np.array(d["theta_true"]); fe = d["feat_each"][0]; r = d["recon_dB"]; o = d.get("obj_centre_err_mm")
        print(f"{m:5s} {M:2d} {d['args']['seed']} | {d['wall_rms_mm']:5.1f} ({1e3*np.sqrt(np.mean((th0 - tht)**2)):3.0f}) | {d['beta_err']:.3f} | {fe['peak_est_mm']:+4.0f} / {fe['rms_mm']:5.1f} | {d['flat_rms_mm']:5.1f} | "
              + (f"{o:5.0f} / {d['obj_radius_err_mm']:+4.0f}" if o is not None else "    — /    —") + f" | {d['J_est']:7.1f} {d['J_true']:7.1f} | {np.round(r['est']['inner'], 1)} | {np.round(r['start']['inner'], 1)} | {np.round(r['true']['inner'], 1)}")
print("\n再構成 NMSE [dB]（壁から 0.5 m 以上），40 本，試行平均：100 / 200 / 300 / 500 Hz / 4 周波数平均")
d40 = runs("full", 40); refs = [("start", "初期値"), ("true_box_only", "真の直方体のみ"), ("true_no_feature", "真値（凸部を無視）"), ("true_no_object", "真値（球を無視）"), ("true", "真のモデル")]
for k, lab in refs: v = np.mean([d["recon_dB"][k]["inner"] for d in d40], 0); print(f"  {lab:12s} {np.round(v, 1)}  平均 {v.mean():.1f}")
for m, M, lab, _, _ in GROUPS:
    if runs(m, M): v = np.mean([d["recon_dB"]["est"]["inner"] for d in runs(m, M)], 0); print(f"  同定：{lab:20s} {np.round(v, 1)}  平均 {v.mean():.1f}  ({len(runs(m, M))} 試行)")

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(21, 10.4)); gs = fig.add_gridspec(2, 4, hspace=0.36, wspace=0.3)
fig.suptitle("3 次元：壁の凸部と室内の物体を同時に同定（直方体 5 × 4 × 3 m，壁 x = 0 に ＋30 cm の凸部，半径 0.4 m の剛体球，100〜500 Hz，SNR 30 dB）\n"
             "モデルに与える：直方体に近いこと，球が 1 個あること，球のおよその位置と大きさ（中心 20 cm・半径 5 cm ずれ），音源の位置　／　"
             "与えない：壁の位置（初期誤差 5〜10 cm），β，凸部の有無・位置・形，球の正確な中心と半径", fontsize=13)
d = R[("full", 40, 0)]; ys, zs, ht, he = face0(d, "full", 40, 0); ext = [ys[0], ys[-1], zs[0], zs[-1]]; kw = dict(origin="lower", extent=ext, vmin=-50, vmax=300, cmap="viridis", aspect="equal")
for c, (h, ttl) in enumerate(((ht, "(a) 壁 x = 0 の変位：真値"), (he, "(a') 同：同定結果（40 本）"))):
    ax = fig.add_subplot(gs[0, c]); im = ax.imshow(h, **kw); ax.set_title(ttl, fontsize=12); ax.set_xlabel("y [m]"); ax.set_ylabel("z [m]"); fig.colorbar(im, ax=ax, shrink=0.6, pad=0.03, label="室内側への変位 [mm]")
ax = fig.add_subplot(gs[0, 2]); iz = int(np.argmin(np.abs(zs - d["feats"][0][2]))); ax.plot(ys, ht[iz], "k", lw=2.4, label="真値")
for m, M, lab, col, _ in GROUPS[:2]:
    for i, dd in enumerate(runs(m, M)): ax.plot(ys, face0(dd, m, M, dd["args"]["seed"])[3][iz], color=col, lw=1.4, alpha=0.9, label=lab if i == 0 else None)
for m, M, lab, col, _ in GROUPS[3:]:
    for i, dd in enumerate(runs(m, M)): ax.plot(ys, face0(dd, m, M, dd["args"]["seed"])[3][iz], color=col, lw=1.0, ls="--", label=lab if i == 0 else None)
ax.set_title(f"(b) 凸部の中心を通る断面（z = {zs[iz]:.2f} m），全試行", fontsize=12); ax.set_xlabel("y [m]"); ax.set_ylabel("室内側への変位 [mm]"); ax.grid(alpha=0.3); ax.set_ylim(-30, 440); ax.legend(fontsize=8, loc="upper left")

ax = fig.add_subplot(gs[0, 3]); CAT = [("壁の位置\n(6 面 RMS)", lambda d: d["wall_rms_mm"]), ("凸部の形\n(RMS)", lambda d: d["feat_rms_mm"]), ("平らな部分\n(RMS)", lambda d: d["flat_rms_mm"]),
                                       ("球の中心", lambda d: d.get("obj_centre_err_mm")), ("球の半径\n(絶対値)", lambda d: None if d.get("obj_radius_err_mm") is None else abs(d["obj_radius_err_mm"]))]
for g, (m, M, lab, col, mk) in enumerate(GROUPS):
    for c, (_, fn) in enumerate(CAT):
        v = [fn(d) for d in runs(m, M)]; v = [x for x in v if x is not None]
        if v: ax.plot(c + 0.14*(g - 2) + 0*np.array(v), v, mk, color=col, ms=7, alpha=0.85, mec="none", label=lab if c == 0 else None)
ax.set_yscale("log"); ax.set_xticks(range(len(CAT))); ax.set_xticklabels([c[0] for c in CAT], fontsize=9.5); ax.set_ylabel("誤差 [mm]"); ax.grid(alpha=0.3, which="both"); ax.axhline(10, color="k", lw=0.8, ls=":")
ax.set_ylim(0.02, 400); ax.set_title("(c) 形状の誤差（点は各試行）", fontsize=12); ax.legend(fontsize=8.5, loc="lower left")

F = d["freqs"]; x = np.arange(len(F))
for c, (M, ttl) in enumerate(((40, "(d) 観測していない点での再構成誤差：40 本"), (10, "(d') 同：10 本"))):
    ax = fig.add_subplot(gs[1, 2*c:2*c + 2]); dd = runs("full", M)
    if not dd: continue
    for k, lab, st in (("start", "初期値のモデル", dict(color="k", ls=":", marker="x")), ("true_box_only", "真の直方体のみ（凸部も球も無視）", dict(color="0.6", ls="--", marker="v")),
                       ("true_no_feature", "真値で凸部だけ無視", dict(color="#805ad5", ls="--", marker="^")), ("true_no_object", "真値で球だけ無視", dict(color="#319795", ls="--", marker="<")),
                       ("true", "真のモデル（到達できる下限の目安）", dict(color="k", ls="-", marker="*", ms=10))):
        ax.plot(x, np.mean([q["recon_dB"][k]["inner"] for q in dd], 0), lw=1.5, label=lab, **st)
    for m, M_, lab, col, mk in GROUPS:
        if M_ != M or not runs(m, M): continue
        for q in runs(m, M): ax.plot(x, q["recon_dB"]["est"]["inner"], mk, color=col, ms=4, alpha=0.4, mec="none")
        ax.plot(x, np.mean([q["recon_dB"]["est"]["inner"] for q in runs(m, M)], 0), mk + "-", color=col, lw=2.2, ms=8, label="同定：" + lab.split("，")[0])
    ax.set_xticks(x); ax.set_xticklabels([f"{f:.0f}" for f in F]); ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("NMSE [dB]（壁から 0.5 m 以上の評価点）"); ax.grid(alpha=0.3); ax.set_ylim(-52, 2)
    ax.set_title(ttl + "（太線は試行平均，薄い点は各試行）", fontsize=12); ax.legend(fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
fig.savefig(HERE/"fig_all3d.png", dpi=110, bbox_inches="tight"); print("\nsaved fig_all3d.png")

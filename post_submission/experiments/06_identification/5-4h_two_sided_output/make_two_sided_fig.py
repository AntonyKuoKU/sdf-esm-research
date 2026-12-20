# Figure and table for 5-4 (h): two-sided bounded residual output without the corner gate, on four truths (bump / dent, touching a
# corner / in the middle of the bottom wall), plus seeds 0-2 of the headline comparison of 5-4 (g).
# Reads the runs of this folder and the reference runs of 5-4 (e) / (f) / (g).  -> fig_two_sided.png, fig_seeds.png
# Top row: inward displacement of the bottom wall, one panel per truth.  Bottom row: outline error (distance from the identified outline
# to the true one, RMS) on the feature, within 10 cm of the corners, over the whole outline; reconstruction NMSE at 1 kHz.
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; E = HERE.parent/"5-4e_dent_multiwall"; F = HERE.parent/"5-4f_bounded_residual"; G = HERE.parent/"5-4g_corner_feature"
CORN = np.array([[0, 0], [5, 0], [5, 4], [0, 4]], float)
# setting -> (label, colour, line style)
CFG = dict(lin_gate=("制限なし，ゲートあり（従来）", "#2b6cb0", "-"), lin_nogate=("制限なし，ゲートなし", "#2b6cb0", "--"),
           sig_nogate=("片側 0〜+40 cm，ゲートなし", "#2e8b57", "--"),
           sig2_nogate=("両側 −20〜+40 cm（sigmoid 1 本），ゲートなし", "#c05621", "--"), dsig_nogate=("両側 −20〜+40 cm（凸用 − 凹用），ゲートなし", "#805ad5", "--"))
ORDER = ["lin_gate", "lin_nogate", "sig_nogate", "sig2_nogate", "dsig_nogate"]
# truth -> (title, feature range on the bottom wall [m], files per setting)
CASES = [("c20", "角に接する凸 20 cm", (0.0, 0.8), dict(lin_gate=G/"ident_feat_lin_gate_c20.json", lin_nogate=G/"ident_feat_lin_nogate_c20.json", sig_nogate=G/"ident_feat_sig_nogate_c20.json")),
         ("cdent10", "角に接する凹 10 cm", (0.0, 0.8), {}),
         ("a30", "壁中央の凸 30 cm", (2.1, 3.1), dict(lin_gate=F/"ident_feat_lin_cap_a30.json", lin_nogate=F/"ident_feat_lin_cap_a30_nogate.json", sig_nogate=F/"ident_feat_sig_cap_a30_nogate.json")),
         ("dent10", "壁中央の凹 10 cm", (2.1, 3.1), dict(lin_gate=E/"ident_feat_dent10.json"))]
def load(f): return json.loads(Path(f).read_text()) if Path(f).exists() else None
def seg_dist(P, V):
    V = np.asarray(V); d = np.full(len(P), np.inf)
    for a, b in zip(V, np.roll(V, -1, axis=0)):
        ab = b - a; t = np.clip(((P - a) @ ab)/(ab @ ab), 0, 1); d = np.minimum(d, np.linalg.norm(P - (a + t[:, None]*ab), axis=1))
    return d
def bottom_profile(o):
    """inward displacement y(x) of the bottom wall from an outline (points nearer to the line y = 0 than to the other three wall lines)"""
    o = np.asarray(o); d = np.stack([np.abs(o[:, 1]), np.abs(o[:, 0] - 5), np.abs(o[:, 1] - 4), np.abs(o[:, 0])], 1); m = np.argmin(d, 1) == 0
    x, y = o[m, 0], o[m, 1]; k = np.argsort(x); return x[k], y[k]
def metrics(r, rng, corners=None):
    corners = (CORN[:1] if rng[0] == 0 else CORN) if corners is None else corners      # feature at the corner (0, 0): that corner only (as 5-4 (g)); else all four
    """outline error [mm] (rms of the distance from the identified outline to the true one): on the feature, within 10 cm of the corners,
    whole outline; signed peak of the feature [cm]; NMSE at 1 kHz [dB]"""
    Eo = np.asarray(r["outline_est"]); d = seg_dist(Eo, np.asarray(r["outline_true"])); dc = np.linalg.norm(Eo[:, None] - corners[None], axis=-1).min(1)
    mf = (Eo[:, 0] >= rng[0]) & (Eo[:, 0] <= rng[1]) & (Eo[:, 1] < 1.0); rms = lambda m: float(1e3*np.sqrt(np.mean(d[m]**2)))
    x, y = bottom_profile(Eo); a = r["feats"][0][3]; mm = (x >= rng[0]) & (x <= rng[1]); pk = 100*(y[mm].max() if a > 0 else y[mm].min())
    return dict(feat=rms(mf), corner=rms(dc < 0.10), all=rms(np.ones(len(d), bool)), peak=pk, nmse=r["recon_dB"]["est"][r["eval_freqs"].index(1000.0)], th=np.round(r["wall_err_mm"], 0))

fig, axes = plt.subplots(2, 4, figsize=(22, 10.5)); rows = []; M = {}
fig.suptitle("凸と凹，角の付近と壁中央を 1 つの設定で同定できるか（下の壁に凹凸 1 つ，位置も形状も符号も与えない，M = 10，各 1 試行）\n"
             "ゲート = 角から 10 cm 以内で残差を 0 にする処理，制限なし／片側／両側 = 残差の出力範囲", fontsize=13)
for c, (key, title, rng, files) in enumerate(CASES):
    ax = axes[0, c]; first = True
    for cfg in ORDER:
        lab, col, ls = CFG[cfg]; r = load(files.get(cfg, HERE/f"ident_feat_{cfg}_{key}.json"))
        if r is None:
            if not (cfg == "sig_nogate" and key in ("cdent10", "dent10")): rows.append((title, lab, None))
            continue
        if first:
            x, y = bottom_profile(r["outline_true"]); ax.plot(x, 100*y, "k-", lw=2.4, label="真値"); first = False
        x, y = bottom_profile(r["outline_est"]); ax.plot(x, 100*y, ls, color=col, lw=1.6, label=lab)
        M[(key, cfg)] = metrics(r, rng); rows.append((title, lab, M[(key, cfg)]))
    pad = 0.7; ax.set_xlim(max(0, rng[0] - pad), rng[1] + pad); ax.axhline(0, color="0.6", lw=0.7); ax.grid(alpha=0.25)
    if rng[0] == 0: ax.axvspan(0, 0.10, color="0.82", alpha=0.6, lw=0)
    ax.set_xlabel("下の壁に沿った位置 x [m]" + ("（濃い灰 = ゲートありで残差が 0 になる範囲）" if rng[0] == 0 else "")); ax.set_ylabel("室内側への変位 [cm]")
    ax.set_title(f"真値：{title}", fontsize=12)
xb = np.arange(len(CASES)); wbar = 0.16
for ax, (k, ylab, ttl) in zip(axes[1], (("feat", "真の外周までの距離の RMS [mm]", "凹凸の区間での外周の誤差"), ("corner", "真の外周までの距離の RMS [mm]", "角から 10 cm 以内での外周の誤差\n（角に接する場合は左下の角，壁中央の場合は 4 つの角）"),
                                       ("all", "真の外周までの距離の RMS [mm]", "外周全体の誤差"), ("nmse", "NMSE [dB]", "非観測点での音場の再構成誤差（1 kHz，低いほど良い）"))):
    for i, cfg in enumerate(ORDER):
        lab, col, ls = CFG[cfg]; v = [M[(key, cfg)][k] if (key, cfg) in M else np.nan for key, *_ in CASES]
        ax.bar(xb + (i - 2)*wbar, v, wbar, color=col if ls == "-" else "white", edgecolor=col, hatch=None if ls == "-" else "///", label=lab)
    ax.set_xticks(xb); ax.set_xticklabels([t.replace("凸", "\n凸").replace("凹", "\n凹") for _, t, *_ in CASES], fontsize=10); ax.set_ylabel(ylab); ax.set_title(ttl, fontsize=12); ax.grid(alpha=0.25, axis="y")
H, L = axes[0, 0].get_legend_handles_labels(); fig.legend(H, L, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=6, fontsize=11, frameon=False)
fig.text(0.5, 0.875, "下段の棒：塗りつぶし = ゲートあり，斜線 = ゲートなし（色は上段と同じ）", ha="center", fontsize=10.5, color="0.3")
fig.tight_layout(rect=(0, 0, 1, 0.87)); fig.subplots_adjust(top=0.83); fig.savefig(HERE/"fig_two_sided.png", dpi=110); print("saved fig_two_sided.png")
print("\ntruth | setting | peak cm | outline error rms mm: feature | within 10 cm of corners | whole | NMSE 1 kHz dB | wall err mm")
for title, lab, d in rows:
    print(f"{title} | {lab} | " + ("no result" if d is None else f"{d['peak']:+.1f} | {d['feat']:.1f} | {d['corner']:.1f} | {d['all']:.1f} | {d['nmse']:.0f} | {d['th']}"))

# ---------------------------------------------------------------- seeds 0-2 of the 5-4 (g) headline comparison (corner bump 20 cm)
print("\nseeds, corner bump 20 cm:  setting | seed | peak | feature | corner 0-10 cm | whole | NMSE 1 kHz")
figS, axS = plt.subplots(1, 3, figsize=(15, 4.6)); S = {}
SEEDS = (0, 2, 3); SCFG = ("lin_gate", "sig_nogate", "dsig_nogate")     # seed 1: set-up failure (evaluation grid point outside the FEM mesh), see queue2.sh
for cfg in SCFG:
    for s in SEEDS:
        r = load((HERE if cfg == "dsig_nogate" else G)/f"ident_feat_{cfg}_c20.json" if s == 0 else HERE/f"ident_feat_{cfg}_c20_s{s}.json")
        if r is None: print(f"{CFG[cfg][0]} | {s} | no result"); continue
        d = S[(cfg, s)] = metrics(r, (0.0, 0.8)); print(f"{CFG[cfg][0]} | {s} | {d['peak']:+.1f} | {d['feat']:.1f} | {d['corner']:.1f} | {d['all']:.1f} | {d['nmse']:.0f}")
for ax, (k, ylab, ttl) in zip(axS, (("corner", "真の外周までの距離の RMS [mm]", "角 (0, 0) から 10 cm 以内での外周の誤差"), ("feat", "真の外周までの距離の RMS [mm]", "凸部の区間での外周の誤差"), ("nmse", "NMSE [dB]", "音場の再構成誤差（1 kHz）"))):
    for i, cfg in enumerate(SCFG):
        lab, col, ls = CFG[cfg]; ss = [j for j, s in enumerate(SEEDS) if (cfg, s) in S]; v = [S[(cfg, SEEDS[j])][k] for j in ss]
        ax.bar(np.array(ss) + (i - 1)*0.27, v, 0.27, color=col if ls == "-" else "white", edgecolor=col, hatch=None if ls == "-" else "///", label=lab)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["試行 1", "試行 2", "試行 3"]); ax.set_ylabel(ylab); ax.set_title(ttl, fontsize=11.5); ax.grid(alpha=0.25, axis="y")
H, L = axS[0].get_legend_handles_labels(); figS.legend(H, L, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, fontsize=10, frameon=False)
figS.suptitle("角に接する凸 20 cm の同定を 3 試行（壁の起伏・マイク位置・雑音・初期値・ネットワークの初期値を変更，M = 10）", fontsize=12.5)
figS.tight_layout(rect=(0, 0, 1, 0.88)); figS.savefig(HERE/"fig_seeds.png", dpi=110); print("saved fig_seeds.png")

# ---------------------------------------------------------------- 3 trials x 4 truths: conventional (unbounded + gate) vs two-sided (bump - dent) without gate (queue3.sh)
print("\n3 trials x 4 truths:  truth | setting | seed | peak | feature | corner 0-10 cm | whole | NMSE 1 kHz | max wall err mm")
SEED0 = {("lin_gate", "c20"): G/"ident_feat_lin_gate_c20.json", ("lin_gate", "a30"): F/"ident_feat_lin_cap_a30.json", ("lin_gate", "dent10"): E/"ident_feat_dent10.json"}
TCFG = ("lin_gate", "dsig_nogate"); T = {}
for key, title, rng, _ in CASES:
    for cfg in TCFG:
        for s in SEEDS:
            r = load(SEED0.get((cfg, key), HERE/f"ident_feat_{cfg}_{key}.json") if s == 0 else HERE/f"ident_feat_{cfg}_{key}_s{s}.json")
            if r is None: print(f"{title} | {CFG[cfg][0]} | {s} | no result"); continue
            d = T[(key, cfg, s)] = metrics(r, rng); d["wmax"] = float(np.abs(r["wall_err_mm"]).max())
            print(f"{title} | {CFG[cfg][0]} | {s} | {d['peak']:+.1f} | {d['feat']:.1f} | {d['corner']:.1f} | {d['all']:.1f} | {d['nmse']:.1f} | {d['wmax']:.0f}")
print("\nmedian / mean over the 3 trials:  truth | setting | feature | corner | whole | NMSE 1 kHz")
for key, title, rng, _ in CASES:
    for cfg in TCFG:
        v = {k: [T[(key, cfg, s)][k] for s in SEEDS if (key, cfg, s) in T] for k in ("feat", "corner", "all", "nmse")}
        print(f"{title} | {CFG[cfg][0]} | " + " | ".join(f"{np.median(v[k]):.1f} / {np.mean(v[k]):.1f}" for k in v))
figT, axT = plt.subplots(1, 4, figsize=(21, 5.4)); xb = np.arange(len(CASES)); wb = 0.36
YMAX = dict(feat=40.0, corner=25.0, all=20.0)
for ax, (k, ylab, ttl) in zip(axT, (("feat", "真の外周までの距離の RMS [mm]", "凹凸の区間での外周の誤差"), ("corner", "真の外周までの距離の RMS [mm]", "角から 10 cm 以内での外周の誤差\n（角に接する場合は左下の角，壁中央の場合は 4 つの角）"),
                                    ("all", "真の外周までの距離の RMS [mm]", "外周全体の誤差"), ("nmse", "NMSE [dB]", "非観測点での音場の再構成誤差（1 kHz，低いほど良い）"))):
    for i, cfg in enumerate(TCFG):
        lab, col, ls = CFG[cfg]
        for c, (key, *_r) in enumerate(CASES):
            v = [T[(key, cfg, s)][k] for s in SEEDS if (key, cfg, s) in T]; x0 = c + (i - 0.5)*wb
            ax.bar(x0, np.median(v), wb*0.92, color=col if ls == "-" else "white", edgecolor=col, hatch=None if ls == "-" else "///", alpha=0.85, label=lab if c == 0 else None)
            top = YMAX.get(k)                                  # a trial beyond the axis range is drawn at the top edge with its value
            for xx, vv in zip(x0 + np.linspace(-0.09, 0.09, len(v)), v):
                if top is not None and vv > top:
                    ax.plot(xx, top*0.965, "^", color="crimson", ms=8, zorder=4); ax.annotate(f"{vv:.0f}", (xx, top*0.965), xytext=(7, -4), textcoords="offset points", color="crimson", fontsize=10.5)
                else: ax.plot(xx, vv, "o", color="k", ms=5.5, mfc="white", mew=1.3, zorder=3)
    ax.plot([], [], "o", color="k", ms=5.5, mfc="white", mew=1.3, label="各試行"); ax.plot([], [], "^", color="crimson", ms=8, label="軸の範囲外の試行（数値を併記）")
    if k in YMAX: ax.set_ylim(0, YMAX[k])
    ax.set_xticks(xb); ax.set_xticklabels([t.replace("凸", "\n凸").replace("凹", "\n凹") for _, t, *_ in CASES], fontsize=10); ax.set_ylabel(ylab); ax.set_title(ttl, fontsize=12); ax.grid(alpha=0.25, axis="y")
H, L = axT[0].get_legend_handles_labels(); figT.legend(H, L, loc="upper center", bbox_to_anchor=(0.5, 0.905), ncol=4, fontsize=11, frameon=False)
figT.suptitle("従来（制限なし ＋ ゲートあり）と 両側出力（凸用 − 凹用）＋ ゲートなし の比較：4 種類の真値 × 3 試行（M = 10，棒 = 3 試行の中央値）", fontsize=13)
figT.tight_layout(rect=(0, 0, 1, 0.86)); figT.savefig(HERE/"fig_trials.png", dpi=110); print("saved fig_trials.png")

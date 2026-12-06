# Figure for 5-3 (f): likelihood landscapes (wall x1) under sound-speed mismatch and wall fluctuation.
# rows = perturbation type (c fixed / c random per frequency / wall jitter), cols = bands; solid = marginal (coherent) likelihood,
# dashed = dephased band-energy likelihood; y = NLL(dx) - NLL(0) so the bias of the minimum shows as negative values.
# One figure per M.  Also prints the summary table (depth at +-10 cm, argmin) used in the README.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS", "sans-serif"]; plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent; R = json.loads((HERE/"landscape_robust.json").read_text())
DX = np.array(R["dx_cm"]); BANDS = list(R["bands"]); keys = [f"{d:.0f}" for d in DX]
scans = R["scans"]; models = R["models"]
BLAB = {"100_300": "100〜300 Hz", "300_500": "300〜500 Hz", "700_1000": "700〜1000 Hz"}

def curve(mname, dname, M, obj, band):
    s = scans[mname]; ks = [k for k in keys if k in s]
    v = np.array([s[k][f"M{M}"][dname][f"{obj}_{band}"] for k in ks]); x = np.array([float(k) for k in ks])
    i0 = np.argmin(np.abs(x)); return x, v - v[i0]

def summarise(x, v):
    """depth at +-10 cm (mean of both sides, nat) and argmin (cm)"""
    d = np.mean([v[np.argmin(np.abs(x - 10))], v[np.argmin(np.abs(x + 10))]]); return d, x[np.argmin(v)]

ROWS = [("音速の偏り（固定）", [("base", "base", "基準", "k"), ("c0.3pct", "base", "Δc/c 0.3 %", "#2a6f8f"), ("c1.0pct", "base", "1 %", "#d08a2e"), ("c2.0pct", "base", "2 %", "#a1352d")]),
        ("音速の揺らぎ（周波数ごと乱数）", [("base", "base", "基準", "k")] + [(f"cjit0.3pct_r{r}", "base", "σ 0.3 %" if r == 0 else None, "#2a6f8f") for r in range(3)] + [(f"cjit1.0pct_r{r}", "base", "σ 1 %" if r == 0 else None, "#d08a2e") for r in range(3)]),
        ("壁の揺らぎ（周波数ごと，壁ごと乱数）", [("base", "base", "基準", "k")] + [("base", f"wall0.5cm_r{r}", "σ 0.5 cm" if r == 0 else None, "#2a6f8f") for r in range(5)] + [("base", f"wall1.0cm_r{r}", "σ 1 cm" if r == 0 else None, "#d08a2e") for r in range(5)] + [("base", f"wall2.0cm_r{r}", "σ 2 cm" if r == 0 else None, "#a1352d") for r in range(5)])]
table = []
for M in (10, 40):
    fig, axes = plt.subplots(3, 3, figsize=(14, 10.5), sharex=True)
    for ri, (rlab, items) in enumerate(ROWS):
        for ci, band in enumerate(BANDS):
            ax = axes[ri, ci]
            for mname, dname, lab, col in items:
                if mname not in scans or dname not in scans[mname].get(keys[0], {}).get(f"M{M}", {}): continue
                for obj, ls in (("low", "-"), ("high", "--")):
                    x, v = curve(mname, dname, M, obj, band)
                    ax.plot(x, v, ls, color=col, lw=1.6 if mname == "base" and dname == "base" else 1.1, alpha=1.0 if lab else 0.55,
                            label=(f"{lab}" + ("（位相あり）" if obj == "low" else "（脱位相）")) if lab else None)
                    if obj == "low" or (mname == "base" and dname == "base"):
                        d, am = summarise(x, v); table.append((M, rlab, band, lab or f"{mname}/{dname}", obj, d, am))
            ax.axhline(0, color="0.7", lw=0.6); ax.axvline(0, color="0.7", lw=0.6)
            ax.set_yscale("symlog", linthresh=5.0); ax.grid(alpha=0.25)
            if ri == 0: ax.set_title(BLAB[band])
            if ci == 0: ax.set_ylabel(f"{rlab}\nNLL − NLL(真値)  [nat]", fontsize=9.5)
            if ri == 2: ax.set_xlabel("右壁 x₁ のずれ [cm]")
            if ci == 2: ax.legend(fontsize=7.5, loc="upper right", ncol=1)
    fig.suptitle(f"尤度地形の頑健性（M = {M}，真値 = 起伏 ±1 cm・壁ごと β の矩形 FEM，SNR 30 dB）：実線 = 周辺尤度（位相あり），破線 = 脱位相尤度", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(HERE/f"fig_landscape_robust_M{M}.png", dpi=130); print("saved", f"fig_landscape_robust_M{M}.png")
# summary table: depth at +-10 cm and argmin, aggregated over realisations (mean +- std where several)
import collections
agg = collections.defaultdict(list)
for M, rlab, band, lab, obj, d, am in table:
    lab2 = lab.split("/")[0] if "/" not in lab else None
    agg[(M, rlab, band, lab if "/" not in lab else lab.split("/")[0].rstrip("_r0123456789").replace("cjit", "σ c ").replace("pct", " %") if lab.startswith("cjit") else lab.split("/")[1].rstrip("_r0123456789").replace("wall", "σ w "), obj)].append((d, am))
print("\nM | 行 | 帯域 | 擾動 | 目的 | 深さ(±10 cm) nat | argmin cm")
for (M, rlab, band, lab, obj), vals in sorted(agg.items(), key=lambda t: (t[0][0], ROWS.index(next(r for r in ROWS if r[0] == t[0][1])), BANDS.index(t[0][2]))):
    d = np.array([v[0] for v in vals]); am = np.array([v[1] for v in vals])
    ds = f"{d.mean():8.1f}" + (f" ± {d.std():5.1f}" if len(d) > 1 else "        "); ams = f"{am.mean():+5.1f}" + (f" ± {am.std():4.1f}" if len(am) > 1 else "")
    print(f"{M:2d} | {rlab} | {band} | {lab} | {obj} | {ds} | {ams}")

# 5-3 (e) figure: identification with objects, least squares vs marginal likelihood, global (5-3 (c)) vs per-loop sampling.
# Sets are loaded if present: ident_staged_objs_c0_lo200_fd.json (LS, global), ident_lik_objs_low_s*.json (lik, global),
# ident_staged_objs_c0_lo200_ad_s*.json (LS, per-loop), ident_lik_objs_low_ad_s*.json (lik, per-loop).  Output fig_ident_lik_objs.png
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import json, glob
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ("Hiragino Sans", "Hiragino Maru Gothic Pro", "Arial Unicode MS", "Noto Sans CJK JP"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
def load(pattern):
    runs = []
    for p in (sorted(glob.glob(str(HERE/pattern))) or sorted(map(str, EXP.rglob(pattern)))): runs += json.loads(Path(p).read_text())["runs"]
    return sorted(runs, key=lambda r: r["seed"])
SETS = [("最小二乗・従来サンプリング（5-3 (c)）", "ident_staged_objs_c0_lo200_fd.json", "tab:gray", "--"),
        ("周辺尤度・従来サンプリング", "ident_lik_objs_low_s?.json", "tab:blue", "--"),
        ("最小二乗・ループ別サンプリング", "ident_staged_objs_c0_lo200_ad_s?.json", "tab:gray", "-"),
        ("周辺尤度・ループ別サンプリング", "ident_lik_objs_low_ad_s?.json", "tab:blue", "-")]
data = [(name, load(pat), col, ls) for name, pat, col, ls in SETS]; data = [d for d in data if d[1]]
wall = lambda h: 1e3*0 + np.sqrt(np.mean(np.square(h["wall_err_mm"])))
fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
for a, key, ttl in zip(ax[0], ("wall", "disc_c_mm", "rbox_c_mm"), ("壁 rms 誤差 [mm]", "円柱の中心誤差 [mm]", "箱の中心誤差 [mm]")):
    for name, runs, col, ls in data:
        for r in runs:
            y = [wall(h) if key == "wall" else h[key] for h in r["hist"]]
            a.semilogy(np.arange(len(y)), y, color=col, ls=ls, lw=1.2, alpha=0.85, label=name if r is runs[0] else None)
    for x in (100, 200): a.axvline(x, color="k", lw=0.6, alpha=0.4)
    a.set_xlabel("反復（段階 0：200+300 Hz，1：+500，2：+700+1000）"); a.set_ylabel(ttl); a.grid(alpha=.3, which="both")
ax[0][0].set_title("(a) 壁（seed 3 本ずつ）"); ax[0][1].set_title("(b) 円柱"); ax[0][2].set_title("(c) 箱"); ax[0][0].legend(fontsize=8)
ax[0][0].axhline(11, color="r", lw=0.8, ls=":"); ax[0][0].text(2, 11.5, "λ/30 @1 kHz", color="r", fontsize=8)
# bars: final per seed
w = 0.8/max(1, len(data))
for a, key, ttl in zip(ax[1], ("wall_rms_mm", "disc_c_mm", "rbox_c_mm"), ("壁 rms 誤差 [mm]", "円柱中心誤差 [mm]", "箱中心誤差 [mm]")):
    for j, (name, runs, col, ls) in enumerate(data):
        xs = [r["seed"] + (j - (len(data) - 1)/2)*w for r in runs]; ys = [r[key] for r in runs]
        a.bar(xs, ys, w, color=col, alpha=0.9 if ls == "-" else 0.45, edgecolor="k", lw=0.5, label=name)
    a.set_xticks([0, 1, 2]); a.set_xticklabels([f"seed {s}" for s in (0, 1, 2)]); a.set_ylabel(ttl); a.set_yscale("log"); a.grid(alpha=.3, axis="y", which="both")
ax[1][0].set_title("(d) 最終の壁誤差"); ax[1][1].set_title("(e) 最終の円柱中心誤差（開始 ≈ 190 mm）"); ax[1][2].set_title("(f) 最終の箱中心誤差（開始 ≈ 190 mm）")
ax[1][0].legend(fontsize=7)
# closed loop text
txt = []
for name, runs, col, ls in data:
    est = np.median([np.median(r["recon_dB"]["est"]) for r in runs]); txt.append(f"{name}: 閉ループ中央値 {est:.1f} dB")
r0 = data[0][1][0]; txt.append(f"参考：平ら壁＋真の物体 {np.median(r0['recon_dB']['flat_trueobj']):.1f} dB，巻尺 {np.median(r0['recon_dB']['tape']):.1f} dB")
fig.suptitle("5-3 (e) 物体込み同定：目的関数（最小二乗 / 周辺尤度）× サンプリング（従来 / ループ別）　壁 ±10 cm・物体 20 cm ずれから，M 10\n" + "　｜　".join(txt[:2]) + "\n" + "　｜　".join(txt[2:]), fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(HERE/"fig_ident_lik_objs.png", dpi=130); print("saved", [d[0] for d in data])

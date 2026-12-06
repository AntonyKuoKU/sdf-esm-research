# figure: 1 kHz-only identification (800-1200 Hz, start +-15 cm): dephased band-energy stage -> coherent marginal likelihood
# ('high;low') vs coherent only ('low;low'), M 10 and 40.  Inputs ident_lik_{hi1k_M10,co1k_M10,hi1k_M40}_s*.json -> fig_ident_lik_1k.png
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, glob
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ("Hiragino Sans", "Hiragino Maru Gothic Pro", "Noto Sans CJK JP", "IPAexGothic"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
def load(tag):
    runs = []
    for f in sorted(glob.glob(str(HERE/f"ident_lik_{tag}_s*.json"))): runs += json.loads(Path(f).read_text())["runs"]
    return sorted(runs, key=lambda r: r["seed"])
sets = {"hi1k_M10": ("脱位相 → 位相あり，M = 10", "tab:red"), "co1k_M10": ("位相ありだけ，M = 10", "gray"), "hi1k_M40": ("脱位相 → 位相あり，M = 40", "tab:blue")}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
a = ax[0]
for tag, (lab, col) in sets.items():
    for r in load(tag):
        h = r["hist"]; a.plot(range(len(h)), [np.sqrt(np.mean(np.square(x["wall_err_mm"]))) for x in h], color=col, lw=1.3, label=lab if r["seed"] == 0 else None)
a.axvline(60, color="k", lw=.5, ls=":"); a.set_yscale("log"); a.set_ylim(1, 400); a.set_xlabel("反復（段階 0: 0〜59，段階 1: 60〜119；どちらも 800〜1200 Hz）"); a.set_ylabel("壁の rms 誤差 [mm]")
a.set_title("(a) 1 kHz 帯域だけ，開始 ±15 cm：壁の誤差の推移（seed 3）"); a.grid(alpha=.3, which="both"); a.legend(fontsize=8)
a = ax[1]; w = 0.25; x = np.arange(3)
for j, (tag, (lab, col)) in enumerate(sets.items()):
    R = load(tag); st = np.array([[1e3*np.sqrt(np.mean(np.square(np.array(r["theta0"]) - np.array([0, 0, 5, 4]))))] + [s["wall_rms_mm"] for s in r["stages"]] for r in R])
    a.bar(x + (j - 1)*w, st.mean(0), w, yerr=[st.mean(0) - st.min(0), st.max(0) - st.mean(0)], color=col, capsize=3, label=lab)
a.set_xticks(x); a.set_xticklabels(["開始", "段階 0 終了", "段階 1 終了"]); a.set_ylabel("壁 rms 誤差 [mm]（平均と範囲）"); a.set_title("(b) 段階ごとの壁誤差"); a.grid(alpha=.3, axis="y"); a.legend(fontsize=8)
fig.suptitle("5-3 (d) 1 kHz 帯域限定の同定：脱位相の帯域エネルギー尤度で谷に入れてから位相ありの尤度で詰められるか", fontsize=11)
fig.tight_layout(); fig.savefig(HERE/"fig_ident_lik_1k.png", dpi=150); print("saved")

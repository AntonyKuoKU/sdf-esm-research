# S2 figure: joint object search (DE) with the room known / from S1: truth vs estimate, DE convergence, errors.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, glob, sys, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); from scene import room_outline, obj_outline, SRC, TRUE
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_T, C_E, C_L, C_U, C_D = "#1baf7a", "#e34948", "#9a9892", "#2a78d6", "#eb6834"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
mode = sys.argv[1] if len(sys.argv) > 1 else "true"
runs = {int(Path(f).stem.split("seed")[1].split("_")[0]): json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(HERE/f"s2_seed[0-9]_{mode}.json")))}
seeds = sorted(runs); n = len(seeds)
def draw(ax, sc, color, lw, ls="-", label=None, fill=False):
    o = room_outline(sc["room"], sc.get("feats", [])); ax.plot(*np.vstack([o, o[:1]]).T, color=color, lw=lw, ls=ls, label=label)
    for k, p in sc.get("objs", []):
        h = obj_outline(k, p); ax.plot(*np.vstack([h, h[:1]]).T, color=color, lw=lw, ls=ls)
        if fill: ax.fill(h[:, 0], h[:, 1], color=color, alpha=0.08)
fig = plt.figure(figsize=(6.2*n + 5.5, 10.5), facecolor=BG); gs = fig.add_gridspec(2, n + 1, height_ratios=[1.3, 1], width_ratios=[1]*n + [0.95], hspace=0.3, wspace=0.22)
for j, s in enumerate(seeds):
    R = runs[s]; st = R["stages"]; final = R.get("final") or st[-1]["scene"]; de = st[0]["scene"]
    ax = fig.add_subplot(gs[0, j]); ax.set_facecolor(BG); ax.set_aspect("equal")
    draw(ax, TRUE, C_T, 3.0, label="真のシーン", fill=True)
    draw(ax, de, C_D, 1.2, "--", label=f"差分進化の結果（{'+'.join(str(int(f)) for f in R['args']['de_freqs'])} Hz，円柱 3 個）"); draw(ax, final, C_E, 1.6, label="最終（NM 階段 500/700/1000，箱への昇格判定）")
    ax.plot(*SRC, marker="*", color=C_U, ms=13, ls="none", label="音源"); ax.set_xlim(-0.4, 5.4); ax.set_ylim(-0.4, 4.4); ax.set_xlabel("x (m)")
    ax.set_title(f"(a) 配置 {s}：部屋{'既知' if mode == 'true' else '＝S1 の A 段階（3〜10 cm ずれ）'}，物体 3 個を同時探索", loc="left")
    if j == 0: ax.set_ylabel("y (m)"); ax.legend(loc="upper left", fontsize=8.5, frameon=False, bbox_to_anchor=(0, -0.12), ncol=2)
    ax = fig.add_subplot(gs[1, j]); ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True)
    h = R.get("de_hist", []); ax.plot([e["gen"] for e in h], [e["J_dB"] for e in h], color=C_D, lw=1.8, label=f"差分進化：世代ごとの最良 J（{'+'.join(str(int(f)) for f in R['args']['de_freqs'])} Hz）")
    import re
    lg = HERE/f"s2_seed{s}_{mode}.log"
    if lg.exists():
        m = re.search(r"J_DE\(true objs[^)]*\) (-?\d+\.\d) dB", lg.read_text())
        if m: ax.axhline(float(m.group(1)), color=C_T, lw=2, label=f"真の物体 3 個（凹凸なし）の J = {m.group(1)} dB")
    if h: ax.set_ylim(min([e["J_dB"] for e in h] + ([float(m.group(1))] if lg.exists() and m else [])) - 1, h[0]["J_dB"] + 1)
    ax.set_xlabel("世代"); ax.set_ylabel("あてはめ残差 J (dB)"); ax.set_title("(b) 探索の収束", loc="left"); ax.legend(frameon=False, fontsize=9)
ax = fig.add_subplot(gs[:, n]); ax.set_facecolor(BG); ax.axis("off"); lines = ["(c) 真の物体に対する誤差（最終）", ""]
for s in seeds:
    R = runs[s]; st = R["stages"]
    lines.append(f"配置 {s}  補完 {st[-1]['completion_mean_dB']:.1f} dB（上限 {R['upper']['mean_dB']:.1f}，部屋のみ {R['room_only']['mean_dB']:.1f}）")
    for m in st[-1]["match"]:
        k, p = m["true"]; lines.append(f"   {k} ({p[0]}, {p[1]})：中心 {m['center_mm']:.0f} mm，寸法 {m['size_mm']:+.0f} mm，種別 {m['kind']}")
    lines.append(f"   差分進化直後の補完 {st[0]['completion_mean_dB']:.1f} dB，評価 {st[-1]['n_eval']} 回，{st[-1]['time_s']/60:.0f} 分"); lines.append("")
ax.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=9.5, transform=ax.transAxes)
fig.suptitle("S2：部屋を先に決め，物体 3 個（個数既知，種別未知）を差分進化で同時に探索 → 500/700/1000 Hz の階段で精緻化（M = 10，SNR 30 dB，凹凸はモデルに含めない）", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.savefig(HERE/f"fig_s2_{mode}.png", dpi=150, bbox_inches="tight", facecolor=BG); print(f"saved fig_s2_{mode}.png")

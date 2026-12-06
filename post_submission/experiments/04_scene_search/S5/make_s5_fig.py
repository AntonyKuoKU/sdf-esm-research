# S5 figure: top row = TD map at every iteration (objects modelled so far drawn in red, chosen candidate marked),
# bottom-left = truth vs final, bottom-right = per-iteration hits / n_obj / completion
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, sys, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); from scene import room_outline, obj_outline, TRUE
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_T, C_E, C_P, C_U, C_D = "#1baf7a", "#e34948", "#eb6834", "#2a78d6", "#9a9892"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
tag = sys.argv[1] if len(sys.argv) > 1 else ""
R = json.loads((HERE/f"s5{tag}.json").read_text()); st = R["stages"]; its = R["iters"]; SRCS = [(1.1, 1.4), (4.3, 3.3), (2.4, 1.9), (0.8, 3.2), (4.4, 0.6), (0.7, 0.7), (2.6, 3.5), (4.5, 2.0)]
def draw(ax, sc, color, lw, ls="-", label=None, fill=False):
    o = room_outline(sc["room"], sc.get("feats", [])); ax.plot(*np.vstack([o, o[:1]]).T, color=color, lw=lw, ls=ls, label=label)
    for k, p in sc.get("objs", []):
        h = obj_outline(k, p); ax.plot(*np.vstack([h, h[:1]]).T, color=color, lw=lw, ls=ls)
        if fill: ax.fill(h[:, 0], h[:, 1], color=color, alpha=0.08)
n_it = len(its); ncol = max(n_it, 3)
fig = plt.figure(figsize=(5.0*ncol, 11.5), facecolor=BG); gs = fig.add_gridspec(2, ncol, height_ratios=[1, 1.05], hspace=0.35, wspace=0.18)
for k, ent in enumerate(its):
    D = np.load(HERE/f"s5_tdmap{tag}_it{k}.npz"); I = D["total"].reshape(tuple(D["shape"])); sc_k = json.loads(str(D["scene"]))
    ax = fig.add_subplot(gs[0, k]); ax.set_facecolor(BG); ax.set_aspect("equal"); vm = np.max(np.abs(I))
    ax.pcolormesh(D["xs"], D["ys"], I, cmap="RdBu_r", vmin=-vm, vmax=vm, shading="auto"); ax.contour(D["xs"], D["ys"], I, levels=[0.35*I.max()], colors=[C_P], linewidths=1.0)
    draw(ax, TRUE, C_T, 2.0); draw(ax, sc_k, C_E, 1.8)
    for c in ent["centroids"]: ax.plot(c[0], c[1], "x", color=INK, ms=9, mew=2)
    if "added" in ent: a = ent["added"][1]; ax.plot(a[0], a[1], "o", mfc="none", mec=C_E, ms=14, mew=2.2)
    for s in SRCS: ax.plot(*s, marker="*", color=C_U, ms=7, ls="none")
    gains = [c["gain"] for c in ent["cands"] if c.get("gain") is not None]; gtxt = f"最良の利得 {max(gains):.1f} dB" if gains else "候補なし"
    ttl = f"反復 {k+1}：既知 {ent['n_obj_before']} 個を入れて再計算\n{gtxt}" + ("，1 個追加" if "added" in ent else "，停止")
    ax.set_title(ttl, loc="left", fontsize=10); ax.set_xlim(-0.3, 5.3); ax.set_ylim(-0.3, 4.3); ax.set_xlabel("x (m)")
    if k == 0: ax.set_ylabel("y (m)")
ax = fig.add_subplot(gs[0, 0]) if n_it == 0 else None
# bottom-left: truth vs final
ax = fig.add_subplot(gs[1, :(ncol+1)//2]); ax.set_facecolor(BG); ax.set_aspect("equal")
draw(ax, TRUE, C_T, 3.0, label="真のシーン", fill=True)
pre = [e for e in st if e["tag"].startswith("iter")]
if pre: draw(ax, pre[-1]["scene"], C_D, 1.0, ":", label="反復終了時（消去前）")
final_done = st[-1]["tag"].startswith("final"); draw(ax, st[-1]["scene"], C_E, 1.8, label="最終（マップによる消去 → 同時 NM 500/700/1000）" if final_done else "現在（反復 4 終了時，消去前）")
for s in SRCS: ax.plot(*s, marker="*", color=C_U, ms=9, ls="none")
ax.plot([], [], marker="*", color=C_U, ms=9, ls="none", label="音源 8 か所（マイク 10 本は共通）")
ax.set_xlim(-0.3, 5.3); ax.set_ylim(-0.3, 4.3); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.set_title(f"{'最終' if final_done else '途中'}：一致 {st[-1]['hits']}/3，物体数 {st[-1]['n_obj']}，補完 {st[-1]['completion_mean_dB']:.1f} dB（上限 {R['upper']:.1f}，物体なし {R['room_only']:.1f}）", loc="left", fontsize=11)
ax.legend(loc="upper left", fontsize=9, frameon=False, bbox_to_anchor=(0, -0.14), ncol=2)
# bottom-right: per-stage hits / n_obj / completion
ax = fig.add_subplot(gs[1, (ncol+1)//2:]); ax.set_facecolor(BG); ax.grid(True, axis="y", color=GRID); ax.set_axisbelow(True)
def lab(e):
    t = e["tag"]
    if t.startswith("iter"): return f"反復 {int(t.split()[1].rstrip(':'))+1}\n追加後"
    if t.startswith("after"): return "マップ\n消去後"
    return "最終\n同時 NM"
labels = [lab(e) for e in st]; x = np.arange(len(st))
ax.bar(x - 0.2, [e["hits"] for e in st], 0.4, color=C_T, label="一致した真の物体数（中心 < 10 cm，寸法 < 5 cm）"); ax.bar(x + 0.2, [e["n_obj"] for e in st], 0.4, color=C_D, label="推定した物体の数")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9); ax.set_ylim(0, 6); ax.set_ylabel("個数")
ax2 = ax.twinx(); ax2.plot(x, [e["completion_mean_dB"] for e in st], "o-", color=C_E, label="補完 NMSE (dB)"); ax2.axhline(R["upper"], color=C_E, ls="--", lw=1); ax2.set_ylabel("補完 NMSE (dB)", color=C_E); ax2.set_ylim(R["upper"] - 4, 3)
ax.set_title("段階ごとの一致数と補完", loc="left", fontsize=11)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9, frameon=False, bbox_to_anchor=(0, -0.16))
fig.suptitle("S5：反復型の位相微分 — マップ → 重心候補 → 局所格子＋NM → 最良の 1 個を追加 → 既知物体込みでマップを再計算（部屋＋凹凸既知，音源 8 × マイク 10）", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.savefig(HERE/f"fig_s5{tag}.png", dpi=150, bbox_inches="tight", facecolor=BG); print(f"saved fig_s5{tag}.png")

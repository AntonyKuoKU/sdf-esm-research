# S1 figure: truth vs estimated scene per seed, stage-wise completion, and structure/parameter errors.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, glob, sys, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); from scene import room_outline, obj_outline, SRC, TRUE
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_T, C_E, C_L, C_U, C_R = "#1baf7a", "#e34948", "#9a9892", "#2a78d6", "#eb6834"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
runs = {int(Path(f).stem.split("seed")[1].split("_")[0]): json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(HERE/"s1_seed[0-9].json")))}
seeds = sorted(runs); n = len(seeds)
def draw_scene(ax, sc, color, lw, ls="-", label=None, fill=False):
    o = room_outline(sc["room"], sc.get("feats", [])); ax.plot(*np.vstack([o, o[:1]]).T, color=color, lw=lw, ls=ls, label=label)
    for k, p in sc.get("objs", []):
        h = obj_outline(k, p); ax.plot(*np.vstack([h, h[:1]]).T, color=color, lw=lw, ls=ls)
        if fill: ax.fill(h[:, 0], h[:, 1], color=color, alpha=0.08)
fig = plt.figure(figsize=(6.2*n + 5.5, 11), facecolor=BG); gs = fig.add_gridspec(2, n + 1, height_ratios=[1.35, 1], width_ratios=[1]*n + [0.95], hspace=0.3, wspace=0.22)
for j, s in enumerate(seeds):
    R = runs[s]; final = R.get("final") or R["stages"][-1]["scene"]; st = R["stages"]
    ax = fig.add_subplot(gs[0, j]); ax.set_facecolor(BG); ax.set_aspect("equal")
    draw_scene(ax, R["stages"][0]["scene"], C_L, 1.2, "--", label="初期値（壁 15〜40 cm ずれ，物体・凹凸なし）")
    draw_scene(ax, TRUE, C_T, 3.0, label="真のシーン", fill=True); draw_scene(ax, final, C_E, 1.5, label="推定（最終）")
    ax.plot(*SRC, marker="*", color=C_U, ms=13, ls="none", label="音源")
    mics = np.array(R.get("mics", [])) if "mics" in R else None
    ax.set_xlim(-0.5, 5.9); ax.set_ylim(-0.5, 4.8); ax.set_xlabel("x (m)"); ax.set_title(f"(a) 配置 {s}：真のシーン vs 推定", loc="left")
    if j == 0: ax.set_ylabel("y (m)"); ax.legend(loc="upper left", fontsize=8.5, frameon=False, bbox_to_anchor=(0, -0.13), ncol=2)
    # stage-wise completion
    ax = fig.add_subplot(gs[1, j]); ax.set_facecolor(BG); ax.grid(True, axis="y", color=GRID); ax.set_axisbelow(True)
    labels = ["初期" if e["tag"].startswith("rough") else e["tag"].split(":")[0] for e in st]; vals = [e["completion_mean_dB"] for e in st]
    ax.bar(range(len(st)), vals, color=[C_L] + [C_E]*(len(st) - 1), width=0.65)
    ax.axhline(R["upper"]["mean_dB"], color=C_T, lw=2, label=f"上限：真のシーン {R['upper']['mean_dB']:.1f}")
    ax.axhline(R["true_room_only"]["mean_dB"], color=INK2, lw=1, ls=":", label=f"真の部屋のみ {R['true_room_only']['mean_dB']:.1f}")
    ax.axhline(R["true_room_objs"]["mean_dB"], color=INK2, lw=1, ls="--", label=f"真の部屋＋物体（凹凸なし） {R['true_room_objs']['mean_dB']:.1f}")
    for i, v in enumerate(vals): ax.text(i, v - 0.8 if v < 0 else v + 0.3, f"{v:.1f}", ha="center", va="top" if v < 0 else "bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(st))); ax.set_xticklabels(labels, rotation=0, fontsize=9); ax.set_ylabel("補完 NMSE (dB)，500/700/1000 Hz 平均"); ax.set_title("(b) 段階ごとの補完精度", loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower right"); ax.set_ylim(min(vals + [R["upper"]["mean_dB"]]) - 4, 3)
# right column: errors table as text
ax = fig.add_subplot(gs[:, n]); ax.set_facecolor(BG); ax.axis("off")
lines = ["(c) 構造と誤差（最終）", ""]
for s in seeds:
    R = runs[s]; final = R.get("final") or R["stages"][-1]["scene"]
    we = [1e3*(final["room"][i] - TRUE["room"][i]) for i in range(4)]
    lines.append(f"配置 {s}  壁 (xl,yb,xr,yt) 誤差 mm: {[int(round(v)) for v in we]}")
    lines.append(f"   物体 真 {len(TRUE['objs'])} → 推定 {len(final['objs'])}（{', '.join(k for k, _ in final['objs']) or 'なし'}）")
    for k, p in TRUE["objs"]:
        best = None
        for k2, p2 in final["objs"]:
            d = np.hypot(p2[0] - p[0], p2[1] - p[1]); sz = (p2[2] if k2 == "disc" else (p2[2] + p2[3])/2) - (p[2] if k == "disc" else (p[2] + p[3])/2)
            if best is None or d < best[0]: best = (d, sz, k2)
        lines.append(f"      {k} ({p[0]},{p[1]}): " + ("未検出" if best is None or best[0] > 0.3 else f"中心 {1e3*best[0]:.0f} mm，寸法 {1e3*best[1]:+.0f} mm，種別 {best[2]}"))
    lines.append(f"   凹凸 真 {len(TRUE['feats'])} → 推定 {len(final['feats'])}")
    for w, (t0, a, W) in TRUE["feats"]:
        best = None
        for w2, (t2, a2, W2) in final["feats"]:
            if w2 == w and (best is None or abs(t2 - t0) < best[0]): best = (abs(t2 - t0), a2 - a, W2 - W)
        lines.append(f"      壁 {w} t0 {t0} a {a*100:+.0f} cm: " + ("未検出" if best is None or best[0] > 0.3 else f"位置 {1e3*best[0]:.0f} mm，高さ {1e3*best[1]:+.0f} mm，半幅 {1e3*best[2]:+.0f} mm"))
    lines.append(f"   補完 {R['stages'][-1]['completion_mean_dB']:.1f} dB（上限 {R['upper']['mean_dB']:.1f}），評価回数 {R.get('evals', 0)}，{R['stages'][-1]['time_s']/60:.0f} 分"); lines.append("")
ax.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=9.3, family=plt.rcParams["font.family"], transform=ax.transAxes)
fig.suptitle("S1：矩形の部屋（壁 4 枚の位置が未知）＋ 個数未知の物体（円柱・角丸の箱）＋ 個数未知の壁面凹凸 を M = 10 のマイク観測から段階的に推定\n"
             "A 部屋 @100〜300 Hz 格子 → B 物体を 1 個ずつ貪欲に追加 @500/700 Hz → C 凹凸を 1 個ずつ追加 → D 全ブロック精緻化 @500/700/1000 Hz（内側は閉形式 ESM，外側は Nelder–Mead）", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.savefig(HERE/"fig_s1.png", dpi=150, bbox_inches="tight", facecolor=BG); print("saved fig_s1.png")

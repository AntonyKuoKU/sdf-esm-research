# X3 figure: theta (room dimensions) over the optimisation phases, wall error and completion; theta-only vs joint.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, glob, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
HERE = Path(__file__).resolve().parent
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C = {"thetaonly": "#2a78d6", "joint": "#e34948", "staged": "#1baf7a"}
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
runs = {}
for f in glob.glob(str(HERE/"x3_err*_seed*_*ladder.json")):
    J = json.loads(Path(f).read_text()); runs["thetaonly" if J["args"]["no_psi"] else ("staged" if J["args"].get("psi_from_joint") else "joint")] = J
TRUE = np.array([4.0, 6.0, 2.0, 3.0]); names = ["Lx", "Ly", "cx", "cy"]
fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), facecolor=BG)
for ax in axes: ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax = axes[0]
for key, J in runs.items():
    h = J["hist"]; th = np.array([r["theta"] for r in h]); st = [r["step"] for r in h]
    for i in range(4): ax.plot(st, (th[:, i] - TRUE[i])*100, "-", color=C[key], lw=1.5, alpha=0.5 + 0.12*i, label=f"{ {'thetaonly': 'θ のみ', 'joint': 'θ + ψ（最初から）', 'staged': 'θ → θ + ψ（段階的）'}[key] }：{names[i]}" if i in (0, 2) else None)
ax.axhline(0, color=INK2, lw=0.8); ax.set_xlabel("勾配ステップ（θ 階段 300→1000 Hz 各 60 歩，その後 θ+ψ 同時 150 歩）"); ax.set_ylabel("寸法の誤差 (cm)"); ax.set_title("(a) 部屋の寸法 θ の収束（4 成分）", loc="left"); ax.legend(frameon=False, fontsize=9)
ax = axes[1]; labels = []
for k, (key, J) in enumerate(runs.items()):
    ev = J["evals"]; x = np.arange(len(ev)) + k*0.0
    ax.plot(x, [e["zero_rms_mm"] for e in ev], "-o", color=C[key], ms=8, mec=BG, lw=1.8, label={'thetaonly': 'θ のみ', 'joint': 'θ + ψ（最初から）', 'staged': 'θ → θ + ψ（段階的）'}[key])
    labels = max(labels, [e["tag"] for e in ev], key=len)
ax.set_yscale("log"); ax.set_xticks(range(len(labels))); ax.set_xticklabels(["初期\n(+10 %)", "大域初期化\n(100 Hz 格子)", "θ 勾配\n(300→1000 Hz)", "θ+ψ\n同時"][:len(labels)]); ax.set_ylabel("壁面誤差 RMS (mm)"); ax.set_title("(b) 壁面誤差", loc="left"); ax.legend(frameon=False, fontsize=10)
ax = axes[2]
for key, J in runs.items():
    ev = J["evals"]; ax.plot(range(len(ev)), [e["completion_mean_dB"] for e in ev], "-o", color=C[key], ms=8, mec=BG, lw=1.8, label={'thetaonly': 'θ のみ', 'joint': 'θ + ψ（最初から）', 'staged': 'θ → θ + ψ（段階的）'}[key])
ax.set_xticks(range(len(labels))); ax.set_xticklabels(["初期\n(+10 %)", "大域初期化\n(100 Hz 格子)", "θ 勾配\n(300→1000 Hz)", "θ+ψ\n同時"][:len(labels)]); ax.set_ylabel("補完 NMSE (dB)，500/700/1000 Hz 平均"); ax.set_title("(c) 補完精度", loc="left"); ax.legend(frameon=False, fontsize=10)
fig.suptitle("X3：寸法が 10 % 誤った L 字室で，部屋のパラメータ θ = (Lx, Ly, cx, cy) と神経残差 ψ を観測から同時推定（M = 10，SNR 30 dB）", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(HERE/"fig_x3.png", dpi=160); print("saved", list(runs))

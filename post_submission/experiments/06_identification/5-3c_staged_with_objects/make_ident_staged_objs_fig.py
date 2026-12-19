# Figure for 5-3 (c): frequency staging on the realistic rectangle WITH objects (19 unknowns), start walls +-10 cm, objects 20 cm off.
# (a) wall rms vs iteration for the variants; (b) object centre errors vs iteration; (c) per-stage end errors of the adopted variant;
# (d) closed-loop reconstruction.  Reads ident_staged_objs_*.json (+ ident_staged_st3.json, ident_rect_objs.json as references).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
C = 343.0
def load(tag):
    p = HERE/f"ident_staged_objs{tag}.json"; return json.loads(p.read_text()) if p.exists() else None
V = [  # tag, label, colour, linestyle, short label
    ("_c0_lo200_fd_ls", "正確な勾配（サンプリング写像の FD）＋直線探索（採用）", "#2a78d6", "-", "正確な勾配＋直線探索"),
    ("_c0_lo200_fd", "正確な勾配，Adam のみ（保護なし）", "#2a9d8f", "-", "正確な勾配，Adam のみ"),
    ("_c0_lo200_ls", "従来の勾配（直通射影）＋直線探索", "#8e5bd6", "-", "従来の勾配＋直線探索"),
    ("_c0_lo200_g", "従来の勾配＋単調保護（11-25 の採用）", "#b08968", "-", "従来の勾配＋単調保護"),
    ("_c0_lo200", "従来の勾配，Adam のみ（5-3 (a) と同じ）", "#e34948", "--", "従来の勾配，Adam のみ（発散）"),
]
D = {t: load(t) for t, *_ in V}; MAIN = D["_c0_lo200_fd_ls"]
S = json.loads((EXP/"06_identification"/"5-3a_freq_staging"/"ident_staged_st3.json").read_text()); O52 = json.loads((EXP/"06_identification"/"5-2_rect_with_objects"/"ident_rect_objs.json").read_text())
rms = lambda h: np.sqrt(np.mean(np.array([x["wall_err_mm"] for x in h])**2, 1))
fig, axs = plt.subplots(2, 2, figsize=(15, 10.5), facecolor=BG); plt.subplots_adjust(left=0.06, right=0.985, top=0.9, bottom=0.07, wspace=0.22, hspace=0.5); axs = axs.ravel()
for ax in axs: ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
n_per = MAIN["args"]["iters_per"]; bands = MAIN["stages"]
# ---- (a) walls
ax = axs[0]
for s in range(1, len(bands)): ax.axvline(s*n_per, color="#999", ls=":", lw=0.9)
for tag, lab, col, ls, short in V:
    d = D[tag]
    if d is None: continue
    for r in d["runs"]: ax.plot(rms(r["hist"]), ls, color=col, lw=1.6 if ls == "-" else 1.2, alpha=0.85, label=lab if r["seed"] == d["runs"][0]["seed"] else None)
for r in S["runs"]: ax.plot(rms(r["hist"]), "-", color="#bbb", lw=1.1, label="参考：物体なし 5-3 (a)（100〜200 Hz から）" if r["seed"] == 0 else None)
ax.axhline(C/1000/30*1e3, color="#555", ls=":", lw=0.9); ax.text(3*n_per, C/1000/30*1e3*1.15, "1 kHz の λ/30", fontsize=8.5, color="#555", ha="right")
ax.set_yscale("log"); ax.set_ylim(1, 1.5e3); ax.set_xlabel("反復（100 反復ごとに帯域を追加，Adam 再開）"); ax.set_ylabel("壁位置の誤差 rms (mm)")
ax.set_title("(a) 壁：開始 ±10 cm からの収束（すべて 200〜300 Hz から，中心のみ→全部）", loc="left", fontsize=11); ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0))
# ---- (b) objects
ax = axs[1]
for s in range(1, len(bands)): ax.axvline(s*n_per, color="#999", ls=":", lw=0.9)
for tag, lab, col, ls, short in V:
    d = D[tag]
    if d is None or tag in ("_c0_lo200_g",): continue
    for r in d["runs"]:
        ax.plot([x["disc_c_mm"] for x in r["hist"]], ls, color=col, lw=1.5, alpha=0.85, label=(short + "：円柱") if r["seed"] == d["runs"][0]["seed"] else None)
        ax.plot([x["rbox_c_mm"] for x in r["hist"]], ls, color=col, lw=0.9, alpha=0.5, label=("　同：箱（細線）") if r["seed"] == d["runs"][0]["seed"] else None)
for r in O52["runs"]:
    ax.plot([x["disc_c_mm"] for x in r["hist"]], "-", color="#bbb", lw=1.1, label="参考：5-2（壁 ±3 cm から，変数の段階化）円柱" if r["seed"] == 0 else None)
    ax.plot([x["rbox_c_mm"] for x in r["hist"]], "-", color="#bbb", lw=0.6, alpha=0.7, label="　同：箱" if r["seed"] == 0 else None)
ax.set_yscale("log"); ax.set_ylim(5, 1.5e3); ax.set_xlabel("反復"); ax.set_ylabel("物体中心の誤差 (mm)")
ax.set_title("(b) 物体：開始 20 cm ずれからの収束（太線 = 円柱，細線 = 箱）", loc="left", fontsize=11); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, columnspacing=0.8, fontsize=7.5)
# ---- (c) per-stage errors of MAIN
ax = axs[2]; xs = np.arange(len(bands)); labs = []
for s, bnd in enumerate(bands):
    fmax = max(bnd); labs.append(("" if s == 0 else "+") + (f"{int(min(bnd))}〜{int(fmax)} Hz" if min(bnd) != fmax else f"{int(fmax)} Hz"))
    ax.hlines(C/fmax/30*1e3, s - 0.35, s + 0.35, color="#555", ls=":", lw=1.2)
    for key, col, mk, dx in (("wall_rms_mm", "#2a78d6", "o", -0.18), ("disc_c_mm", "#2a9d8f", "s", 0.0), ("rbox_c_mm", "#e34948", "^", 0.18)):
        vals = [r["stages"][s][key] for r in MAIN["runs"] if len(r["stages"]) > s]
        ax.plot(np.full(len(vals), s + dx) + np.linspace(-0.04, 0.04, len(vals)), vals, mk, color=col, ms=7, alpha=0.8, label={"wall_rms_mm": "壁 rms", "disc_c_mm": "円柱の中心", "rbox_c_mm": "箱の中心"}[key] if s == 0 else None)
        ax.plot([s + dx - 0.08, s + dx + 0.08], [np.median(vals)]*2, "-", color=col, lw=2)
st = MAIN["runs"][0]
ax.plot([-0.45]*3, [np.median([1e3*np.sqrt(np.mean((np.array(r["theta0"]) - np.array([0, 0, 5, 4]))**2)) for r in MAIN["runs"]]), np.median([1e3*np.linalg.norm(np.array(r["disc0"][:2]) - np.array(r["disc_true"][:2])) for r in MAIN["runs"]]), np.median([1e3*np.linalg.norm(np.array(r["rbox0"][:2]) - np.array(r["rbox_true"][:2])) for r in MAIN["runs"]])], "k_", ms=10)
ax.text(-0.45, 420, "開始", ha="center", fontsize=8.5)
ax.text(len(bands) - 0.65, C/max(bands[-1])/30*1e3*0.7, "帯域上端の λ/30", fontsize=8.5, color="#555")
ax.set_xticks(xs); ax.set_xticklabels(labs); ax.set_yscale("log"); ax.set_ylim(1, 2.5e3); ax.set_xlim(-0.7, len(bands) - 0.5); ax.set_ylabel("段階終了時の誤差 (mm)")
ax.set_title("(c) 採用変種：各段階の終わりの誤差（点 = seed，横線 = 中央値）", loc="left", fontsize=11); ax.legend(fontsize=8.5, frameon=False, loc="upper right")
# ---- (d) recon
ax = axs[3]; F = MAIN["freqs"]
for key, lab, col, ls, mk in (("true", "真の部屋", "#333", "-", "o"), ("flat_trueobj", "平ら壁＋真の物体（到達可能な上限）", "#777", "-.", "d"), ("est", "推定した部屋（採用変種）", "#2a78d6", "-", "s"),
                              ("tape", "巻尺モデル（物体なし，剛壁）", "#888", "--", "^"), ("start", "開始値の部屋（壁 ±10 cm，物体 20 cm ずれ）", "#e34948", ":", "x")):
    v = np.nanmedian(np.array([r["recon_dB"][key] for r in MAIN["runs"]], float), 0); ax.plot(F, v, ls, color=col, marker=mk, lw=1.6, ms=6, label=lab)
if D["_c0_lo200"] is not None:
    v = np.nanmedian(np.array([r["recon_dB"]["est"] for r in D["_c0_lo200"]["runs"]], float), 0); ax.plot(F, v, "--", color="#e34948", marker="s", lw=1.2, ms=5, alpha=0.8, label="推定した部屋（従来の勾配，Adam のみ，発散）")
if D["_c0_lo200_g"] is not None:
    v = np.nanmedian(np.array([r["recon_dB"]["est"] for r in D["_c0_lo200_g"]["runs"]], float), 0); ax.plot(F, v, "-", color="#b08968", marker="s", lw=1.2, ms=5, alpha=0.8, label="推定した部屋（従来の勾配＋単調保護）")
ax.set_xscale("log"); ax.set_xticks(F); ax.set_xticklabels([str(int(f)) for f in F]); ax.set_xlabel("周波数 (Hz)"); ax.set_ylabel("再構成 NMSE (dB)，中央値"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylim(-50, 20); ax.set_title("(d) 閉ループ再構成（leave-one-out，M = 10）", loc="left", fontsize=11); ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2, columnspacing=0.8)
fig.suptitle("5-3 (c)：物体込み（未知数 19）の周波数段階化 — 壁 ±10 cm，物体 20 cm ずれ，M = 10，SNR 30 dB，seed 3（11-26 更新：正確な勾配）", fontsize=12.5, y=0.965)
fig.savefig(HERE/"fig_ident_staged_objs.png", dpi=150); print("saved", HERE/"fig_ident_staged_objs.png")

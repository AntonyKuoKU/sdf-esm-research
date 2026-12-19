# Figure for 5-3 (b): band-energy (frequency-averaged, phase-less) loss.
# Row 0: residual landscape along x1 for bands centred at 1 kHz (Df = 0 / 200 / 400 / 800 Hz), M = 40: per-frequency complex
# residual summed over the band, per-frequency |p| summed, band-energy (one real number per mic).  Row 1: (e) same, M = 10,
# Df = 800; (f) basin half-width vs Df against c/(4 Df); (g) identification with an energy-only coarse stage (100-200 Hz) from
# +-10 cm, beta free / frozen, M 10 / 40, then complex stages; (h) errors after each stage.
# Reads landscape_band{,_M40}.json, ident_band_{M10,M40,M10_fb,M40_fb}.json, ident_staged_st3.json -> fig_ident_band.png
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import matplotlib.ticker
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG, GRID = "#fcfcfb", "#e6e5e1"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
C = 343.0; COL = dict(complex="#2a78d6", mag="#e34948", energy="#2a9d5c"); LAB = dict(complex="複素残差の和（位相あり）", mag="|p| 残差の和（周波数ごとに脱位相）", energy="帯域エネルギー（マイクごとに 1 実数）")
fig, axs = plt.subplots(2, 4, figsize=(22, 10.5), facecolor=BG); plt.subplots_adjust(left=0.045, right=0.99, top=0.9, bottom=0.07, wspace=0.3, hspace=0.42)
for ax in axs.ravel(): ax.set_facecolor(BG); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)

def load_land(fn):
    if not (HERE/fn).exists(): return None
    L = json.loads((HERE/fn).read_text()); keys = list(L["complex"]); dx = np.array([float(k) for k in keys]); o = np.argsort(dx)
    F = L["freqs"]; fidx = {f: i for i, f in enumerate(F)}; out = dict(dx=dx[o], bands=L["bands"], curves={})
    for name, band in L["bands"].items():
        sel = [fidx[f] for f in band]
        jc = np.array([np.sum(np.array(L["complex"][k])[sel]) for k in keys])[o]; jm = np.array([np.sum(np.array(L["mag"][k])[sel]) for k in keys])[o]
        je = np.array([L["energy"][k][name] for k in keys])[o]; out["curves"][name] = dict(complex=jc, mag=jm, energy=je)
    return out

def load_bvp(M):
    if not (HERE/"landscape_bvp.json").exists(): return None
    L = json.loads((HERE/"landscape_bvp.json").read_text()); D = L[f"M{M}"]; keys = list(D["complex"]); dx = np.array([float(k) for k in keys]); o = np.argsort(dx)
    F = L["freqs"]; fidx = {f: i for i, f in enumerate(F)}; out = dict(dx=dx[o], bands=L["bands"], curves={})
    for name, band in L["bands"].items():
        sel = [fidx[f] for f in band]
        jc = np.array([np.sum(np.array(D["complex"][k])[sel]) for k in keys])[o]; jm = np.array([np.sum(np.array(D["mag"][k])[sel]) for k in keys])[o]
        je = np.array([D["energy"][k][name] for k in keys])[o]; out["curves"][name] = dict(complex=jc, mag=jm, energy=je)
    return out

def side_lift(dx, J, min_cm=3.0):
    """height of the first local minimum on each side (|dx| >= min_cm) above J(0), in dB; mean of both sides (nan if none)"""
    j = 10*np.log10(J); i0 = int(np.argmin(np.abs(dx))); out = []
    for side in (1, -1):
        for k in range(1, len(dx) - 1):
            i = i0 + side*k
            if i <= 0 or i >= len(dx) - 1: break
            if abs(dx[i]) >= min_cm and j[i] < j[i - 1] and j[i] <= j[i + 1]: out.append(j[i] - j[i0]); break
    return float(np.mean(out)) if out else np.nan

L40 = load_land("landscape_band_M40.json"); L10 = load_land("landscape_band.json"); B40 = load_bvp(40); B10 = load_bvp(10)
LABB = dict(complex="複素（予測型 BVP）", mag="|p|（予測型 BVP）", energy="帯域エネルギー（予測型 BVP）")
def draw_land(ax, L, B, name):
    for k in ("complex", "mag", "energy"):
        y = 10*np.log10(L["curves"][name][k]); ax.plot(L["dx"], y - y[np.argmin(np.abs(L["dx"]))], "-" if k != "mag" else "--", color=COL[k], lw=1.8, label=LAB[k] + "，当てはめ型")
    if B is not None:
        for k in ("complex", "energy"):
            y = 10*np.log10(B["curves"][name][k]); ax.plot(B["dx"], y - y[np.argmin(np.abs(B["dx"]))], ":", color=COL[k], lw=1.6, alpha=0.9, label=LABB[k])
    ax.axvline(0, color="#777", lw=0.8, ls=":")
# ---- row 0: M = 40 landscapes
if L40 is not None:
    for j, (name, band) in enumerate(L40["bands"].items()):
        ax = axs[0, j]; draw_land(ax, L40, B40, name); lam = C/1000; ax.axvspan(-100*lam/2, 100*lam/2, color="#999", alpha=0.1, lw=0)
        df = int(name); ttl = "1 kHz 単独" if df == 0 else f"{int(min(band))}〜{int(max(band))} Hz（Δf {df}，{len(band)} 周波数）"
        ax.set_title(f"({'abcd'[j]}) M = 40：{ttl}", loc="left", fontsize=10.5); ax.set_xlabel("右壁 x₁ のずれ (cm)"); ax.set_ylabel("残差 J − J(0) (dB)")
        if j == 0: ax.legend(fontsize=8, frameon=False, loc="upper center")
# ---- (e) M = 10, widest band
ax = axs[1, 0]
if L10 is not None:
    name = max(L10["bands"], key=lambda s: int(s)); band = L10["bands"][name]; draw_land(ax, L10, B10, name)
    ax.set_title(f"(e) M = 10：{int(min(band))}〜{int(max(band))} Hz（Δf {int(name)}）", loc="left", fontsize=10.5); ax.set_xlabel("右壁 x₁ のずれ (cm)"); ax.set_ylabel("残差 J − J(0) (dB)")
# ---- (f) side-minimum lift vs Df
ax = axs[1, 1]
for L, B, Mlab, mk, ls in ((L40, B40, "M 40", "o", "-"), (L10, B10, "M 10", "s", "--")):
    if L is None: continue
    names = sorted(L["bands"], key=lambda s: int(s)); dfs = np.array([int(n) for n in names]); x = np.where(dfs == 0, 100, dfs)
    for k, lab in (("complex", LAB["complex"] + "，当てはめ型"), ("mag", LAB["mag"] + "，当てはめ型")):
        ax.plot(x, [side_lift(L["dx"], L["curves"][n][k]) for n in names], ls, marker=mk, color=COL[k], lw=1.4, ms=6, label=f"{lab.split('（')[0]}（当てはめ型），{Mlab}")
    if B is not None:
        for k in ("complex", "energy"):
            ax.plot(x, [side_lift(B["dx"], B["curves"][n][k]) for n in names], ls, marker=mk, mfc="none", color=COL[k], lw=1.2, ms=6, alpha=0.9, label=f"{LABB[k]}，{Mlab}")
ax.set_xscale("log"); ax.set_xticks([100, 200, 400, 800]); ax.set_xticklabels(["単独", "200", "400", "800"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("帯域幅 Δf (Hz)（1 kHz 中心）"); ax.set_ylabel("最初の副極小の高さ J − J(0) (dB)"); ax.set_title("(f) 帯域を広げると副極小は埋まるか", loc="left", fontsize=10.5)
ax.set_ylim(-1, 13.5); ax.legend(fontsize=7, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.3), ncol=2, columnspacing=0.6)
# ---- (g) identification
ax = axs[1, 2]; rms = lambda h: np.sqrt(np.mean(np.array([x["wall_err_mm"] for x in h])**2, 1)); runs = {}
for tag, lab, col, ls in (("_M10", "帯域エネルギー（β も推定）M 10", "#2a9d5c", "-"), ("_M40", "帯域エネルギー（β も推定）M 40", "#2a9d5c", "--"),
                          ("_M10_fb", "帯域エネルギー（β 固定）M 10", "#e8a33d", "-"), ("_M40_fb", "帯域エネルギー（β 固定）M 40", "#e8a33d", "--")):
    p = HERE/f"ident_band{tag}.json"
    if p.exists(): runs[tag] = (lab, col, ls, json.loads(p.read_text()))
S = json.loads((EXP/"06_identification"/"5-3a_freq_staging"/"ident_staged_st3.json").read_text())
for r in S["runs"]: ax.plot(rms(r["hist"]), "-", color="#2a78d6", lw=1.2, alpha=0.7, label="複素 100〜200 Hz（5-3 (a)）M 10" if r["seed"] == 0 else None)
for tag, (lab, col, ls, D) in runs.items():
    for r in D["runs"]: ax.plot(rms(r["hist"]), ls, color=col, lw=1.4, alpha=0.85, label=lab if r["seed"] == 0 else None)
n0 = 100; ax.axvline(n0, color="#999", ls=":", lw=0.9); ax.axvline(2*n0, color="#999", ls=":", lw=0.9)
for s, lab in enumerate(("段階 0\n100〜200 Hz", "+300〜500\n（複素）", "+700〜1000\n（複素）")): ax.text((s + 0.5)*n0, 1.1e3, lab, ha="center", fontsize=8.5, color="#555")
ax.set_yscale("log"); ax.set_ylim(0.8, 2.5e3); ax.set_xlabel("反復"); ax.set_ylabel("壁位置の誤差 rms (mm)"); ax.set_title("(g) 粗い段階を帯域エネルギーだけで：開始 ±10 cm", loc="left", fontsize=10.5)
ax.legend(fontsize=7.5, frameon=False, loc="lower left")
# ---- (h) per-stage errors
ax = axs[1, 3]; xs = np.arange(3); labs = ["段階 0", "+300〜500", "+700〜1000"]
series = [("複素（5-3 (a)）M 10", "#2a78d6", "o", [r["stages"] for r in S["runs"]])] + [(lab, col, "s" if "fb" in tag else "o", [r["stages"] for r in D["runs"]]) for tag, (lab, col, ls, D) in runs.items()]
for i, (lab, col, mk, st) in enumerate(series):
    off = (i - (len(series) - 1)/2)*0.12
    for s in range(3):
        vals = [x[s]["wall_rms_mm"] for x in st if len(x) > s]
        if vals: ax.plot(np.full(len(vals), s + off), vals, mk, color=col, ms=5, alpha=0.75, mfc="none" if "40" in lab else col, label=lab if s == 0 else None)
for s, fmax in enumerate((200, 500, 1000)): ax.hlines(C/fmax/30*1e3, s - 0.35, s + 0.35, color="#555", ls=":", lw=1.1)
ax.set_xticks(xs); ax.set_xticklabels(labs); ax.set_yscale("log"); ax.set_ylabel("段階終了時の壁位置の誤差 rms (mm)"); ax.set_title("(h) 各段階の終わりの誤差（点線 = 帯域上端の λ/30）", loc="left", fontsize=10.5)
ax.legend(fontsize=7.5, frameon=False, loc="upper right")
fig.suptitle("5-3 (b)：帯域エネルギー（周波数平均・脱位相）の残差地形と，それを粗い段階に使った同定（現実的な矩形，物体なし，SNR 30 dB）", fontsize=12.5, y=0.965)
fig.savefig(HERE/"fig_ident_band.png", dpi=150); print("saved", HERE/"fig_ident_band.png")

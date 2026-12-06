# Qualitative example for chapter 4: true field vs reconstructions (all correct / tape measure / no geometry), rect with objects.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, argparse
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room
from evalgeo import Context
from scene import scene_cfgs
from rooms_real import make_rect
from tol_model import Model, model_room
ap = argparse.ArgumentParser(); ap.add_argument("--f", type=float, default=500); ap.add_argument("--M", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args(); HERE = Path(__file__).resolve().parent
for fn in ("Hiragino Sans", "PingFang TC"):
    if any(fn == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = fn; break
BG = "#fcfcfb"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
T = make_rect(); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"])
cfg = scene_cfgs([args.f], M=10, src=T["src"])[0]; cfg = dataclasses.replace(cfg, snr_db=30.0, known_strength=False)
fem = get_fem_room(T["name"], T, cfg.k); ctx = Context(sdf_t, geo_t, cfg, fem)
pts, shape, inside = geo_t.eval_grid(0.04); pin, mask, p_gt = ctx.pin, ctx.mask, ctx.p_gt
rng = np.random.default_rng(1000*args.seed + args.M)
mics = geo_t.sample_interior(args.M, rng, margin=cfg.mic_margin, avoid=ctx.src[0], avoid_r=cfg.mic_margin)
p_mic = cfg.beta_true*b.G(mics, ctx.src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M))
cases = [("exact", "すべて正しい", T, False), ("flat", "起伏を無視", model_room("rect", True, "flat"), False), ("tape", "巻尺（平ら・物体なし・剛壁）", model_room("rect", True, "tape"), False), ("nogeo", "幾何なし", T, True)]
est = {}
for key, lab, R, ng in cases:
    m = Model(R, cfg, pin, nogeo=ng); est[key] = (lab, m.field_at_pin(m.solve(mics, p_obs)), R)
def full(v):
    out = np.full(len(pts), np.nan, complex); out[inside] = v; return out.reshape(shape)
ext = (T["bbox"][0], T["bbox"][2], T["bbox"][1], T["bbox"][3]); vmax = np.percentile(np.abs(p_gt[mask]), 99)
fig, axs = plt.subplots(2, 5, figsize=(19, 7.2), facecolor=BG); plt.subplots_adjust(left=0.03, right=0.975, top=0.88, bottom=0.05, wspace=0.12, hspace=0.3)
def draw_room(ax, R):
    ax.plot(*np.vstack([R["outline"], R["outline"][:1]]).T, color="k", lw=0.8)
    for h in R["holes"]: ax.plot(*np.vstack([h, h[:1]]).T, color="k", lw=0.8)
    ax.plot(*mics.T, "wo", ms=4, mec="k"); ax.plot(*ctx.src[0], "r*", ms=9, mec="k"); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
ax = axs[0, 0]; im = ax.imshow(np.real(full(p_gt)), origin="lower", extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax); draw_room(ax, T); ax.set_title("真の音場 Re p（FEM）", fontsize=11)
axs[1, 0].axis("off"); axs[1, 0].text(0.0, 0.95, f"矩形 5×4，物体 2，壁ごとの反射率\n起伏 ±1 cm\n{args.f:.0f} Hz（λ = {cfg.wavelength:.2f} m）\nマイク {args.M} 本（白丸），SNR 30 dB\n音源（赤星），振幅は未知\n\n下段：誤差 |p̂ − p| を真の音場の\n99 パーセンタイルで正規化（dB）", va="top", fontsize=10.5, transform=axs[1, 0].transAxes)
for j, (key, lab, R, _) in enumerate(cases, start=1):
    lab, p_est, R = est[key]; e = float(b.nmse_db(p_est[mask], p_gt[mask]))
    ax = axs[0, j]; ax.imshow(np.real(full(p_est)), origin="lower", extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax); draw_room(ax, R if key != "nogeo" else T)
    ax.set_title(f"{lab}\nNMSE {e:.1f} dB", fontsize=11)
    ax2 = axs[1, j]; im2 = ax2.imshow(20*np.log10(np.abs(full(p_est - p_gt))/vmax + 1e-12), origin="lower", extent=ext, cmap="magma", vmin=-50, vmax=0); draw_room(ax2, T)
    if key == "nogeo": ax2.set_title("誤差 (dB)", fontsize=10)
cb = fig.colorbar(im, ax=axs[0, :].tolist(), fraction=0.012, pad=0.01); cb.set_label("Re p")
cb2 = fig.colorbar(im2, ax=axs[1, :].tolist(), fraction=0.012, pad=0.01); cb2.set_label("誤差 (dB)")
fig.suptitle(f"再構成の例：同じ {args.M} 本のマイク観測から，モデルの幾何だけを変えたとき（矩形・物体あり，{args.f:.0f} Hz）", x=0.03, ha="left", fontsize=13)
fig.savefig(HERE/f"fig_example_{args.f:.0f}Hz.png", dpi=150, facecolor=BG); print("saved", {k: round(float(b.nmse_db(v[1][mask], p_gt[mask])), 1) for k, v in est.items()})

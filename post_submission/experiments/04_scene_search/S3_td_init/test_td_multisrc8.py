# Does ILLUMINATION DIVERSITY (several loudspeaker positions, same 10 mics) make the topological-derivative map specific?
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, copy, time, dataclasses, numpy as np
from scene import *; from td_map import *
from objroom import Observations, solve
from fem_cache import get_fem_room
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
FR = [300., 500., 700.]; M = 10; seed = 0
SRCS = [(1.1, 1.4), (4.3, 3.3), (2.4, 1.9), (0.8, 3.2), (4.4, 0.6), (0.7, 0.7), (2.6, 3.5), (4.5, 2.0)]
RD0 = true_room_dict(); pts, shape, xs, ys = interior_grid(TRUE, h=0.05)
model = {"room": TRUE["room"], "objs": [], "feats": TRUE["feats"]}
maps_by_src = []; mics_ref = None
for si, src in enumerate(SRCS):
    RD = dict(RD0, src=src); cfgs = scene_cfgs(FR, M=M, src=src); fems = [get_fem_room(NAME + "v2", RD, c.k) for c in cfgs]
    scene = Scene(TRUE, src=src); obs = Observations(scene, TRUE, fems, cfgs, M, seed, snr_db=30.0)   # same seed -> same mic draw unless source avoidance changes it
    if mics_ref is None: mics_ref = obs.mics.copy()
    else: obs.mics = mics_ref.copy(); obs.__init__(scene, TRUE, fems, cfgs, M, seed, snr_db=30.0); obs.mics = mics_ref.copy()
    # recompute observations at the common mics for this source
    import method_b_esm as b
    rng = np.random.default_rng(seed + 100*si); obs.p_obs = []
    for cfg, fem in zip(cfgs, fems):
        p_mic = cfg.beta_true*b.G(obs.mics, np.array([src]), cfg.k)[:, 0] + fem.reflected(obs.mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-30/20)
        obs.p_obs.append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)))
    fwd = SceneCache(scene, 64); t0 = time.time(); maps, Isum = td_indicator(model, cfgs, obs, fwd, pts); maps_by_src.append((src, maps, Isum))
    print(f"source {src}: {time.time()-t0:.0f}s; peaks {[(np.round(p,2).tolist(), round(float(v),2)) for p, v in peaks(Isum, pts, shape, n_max=4)]}", flush=True)
total = np.sum([m[2] for m in maps_by_src], axis=0); pk = peaks(total, pts, shape, n_max=6)
print("ALL SOURCES summed peaks:", [(np.round(p, 2).tolist(), round(float(v), 2)) for p, v in pk])
for name, z in (("true disc r30", [3.6, 2.9]), ("true small disc", [1.4, 3.0]), ("true box", [3.3, 0.9]), ("room centre", [2.6, 2.3])):
    j = np.argmin(np.linalg.norm(pts - z, axis=1)); print(f"   {name:16s} I_total {total[j]:+.2f}  (max {total.max():.2f})")
fig, axes = plt.subplots(1, 9, figsize=(40, 4.6), facecolor="#fcfcfb")
for ax, (name, I) in zip(axes, [(f"音源 {s[0]}", s[2]) for s in maps_by_src] + [("8 音源 × 3 周波数 合計", total)]):
    im = ax.pcolormesh(xs, ys, I.reshape(shape), cmap="RdBu_r", vmin=-np.max(np.abs(I)), vmax=np.max(np.abs(I)), shading="auto"); ax.set_aspect("equal")
    o = room_outline(TRUE["room"], TRUE["feats"]); ax.plot(*np.vstack([o, o[:1]]).T, color="#1baf7a", lw=2)
    for k, p in TRUE["objs"]: h = obj_outline(k, p); ax.plot(*np.vstack([h, h[:1]]).T, color="#1baf7a", lw=2.5)
    ax.plot(mics_ref[:, 0], mics_ref[:, 1], "k^", ms=5)
    for s in SRCS: ax.plot(*s, marker="*", color="#2a78d6", ms=11, ls="none")
    if name.startswith("4"):
        for p_, v in pk: ax.plot(*p_, "o", mfc="none", mec="#e34948", mew=2, ms=18)
    ax.set_title(name, loc="left", fontsize=10.5); ax.set_xlabel("x (m)")
fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="位相感度指標（周波数ごとに正規化して加算）")
fig.suptitle("位相微分マップ：音源位置を 8 か所に増やす（マイク 10 本は共通，部屋＋凹凸既知，物体なしのモデル，300/500/700 Hz）", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.savefig("/Users/antonykuo/Desktop/NeuralSDF_ESM/inverse/fig_td_map_multisrc8.png", dpi=140, bbox_inches="tight", facecolor="#fcfcfb"); print("saved")

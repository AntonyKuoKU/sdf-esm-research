import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, copy, time, numpy as np
from scene import *; from td_map import *
from objroom import Observations, solve
from fem_cache import get_fem_room
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
FR = [300., 400., 500., 600., 700., 800., 900., 1000.]; M = 10; seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cfgs = scene_cfgs(FR, M=M); RD = true_room_dict(); fems = [get_fem_room(NAME + "v2", RD, c.k) for c in cfgs]; scene = Scene(TRUE)
obs = Observations(scene, TRUE, fems, cfgs, M, seed, snr_db=30.0); fwd = SceneCache(scene, 64)
pts, shape, xs, ys = interior_grid(TRUE, h=0.05)
results = {}
for tag, sc in (("room+feats known", {"room": TRUE["room"], "objs": [], "feats": TRUE["feats"]}), ("room known, feats absent", {"room": TRUE["room"], "objs": [], "feats": []})):
    t0 = time.time(); maps, Isum = td_indicator(sc, cfgs, obs, fwd, pts); results[tag] = (maps, Isum)
    pk = peaks(Isum, pts, shape); print(f"[{tag}] {time.time()-t0:.0f}s  peaks:", [(np.round(p, 2).tolist(), round(float(v), 2)) for p, v in pk], flush=True)
    # numerical sign check at the top peak and at the true big disc: insert a 10 cm disc and measure J change (500 Hz)
    def J(s2, i):
        g = fwd.get(s2, cfgs[i]); est, _ = solve(g, cfgs[i], obs.mics, obs.p_obs[i]); return np.sum(np.abs(est(obs.mics) - obs.p_obs[i])**2)/np.sum(np.abs(obs.p_obs[i])**2)
    i5 = FR.index(500.)
    for name, z in (("top peak", pk[0][0]), ("true disc r30", np.array([3.6, 2.9])), ("true small disc", np.array([1.4, 3.0])), ("true box", np.array([3.3, 0.9])), ("room centre", np.array([2.6, 2.3]))):
        s2 = copy.deepcopy(sc); s2["objs"].append(["disc", [float(z[0]), float(z[1]), 0.10]])
        j = np.argmin(np.linalg.norm(pts - z, axis=1)); print(f"   {name:16s} z={np.round(z,2).tolist()}: I_500 {maps[i5][j]:+.2f}  I_sum {Isum[j]:+.2f}  numerical dJ(500 Hz, a=10 cm) {10*np.log10(J(s2, i5)) - 10*np.log10(J(sc, i5)):+.2f} dB")
# figure
fig, axes = plt.subplots(2, 4, figsize=(20, 8.6), facecolor="#fcfcfb")
for row, (tag, (maps, Isum)) in enumerate(results.items()):
    panels = [("合計（300〜1000 Hz，8 周波数）", Isum)] + [(f"{int(FR[i])} Hz", maps[i]) for i in (0, 2, 7)]
    for ax, (name, I) in zip(axes[row], panels):
        im = ax.pcolormesh(xs, ys, I.reshape(shape), cmap="RdBu_r", vmin=-np.max(np.abs(I)), vmax=np.max(np.abs(I)), shading="auto"); ax.set_aspect("equal")
        o = room_outline(TRUE["room"], TRUE["feats"]); ax.plot(*np.vstack([o, o[:1]]).T, color="#1baf7a", lw=2)
        for k, p in TRUE["objs"]: h = obj_outline(k, p); ax.plot(*np.vstack([h, h[:1]]).T, color="#1baf7a", lw=2.5)
        ax.plot(obs.mics[:, 0], obs.mics[:, 1], "k^", ms=5); ax.plot(*SRC, marker="*", color="#2a78d6", ms=12, ls="none")
        if name.startswith("合計"):
            for p_, v in peaks(Isum, pts, shape): ax.plot(*p_, "o", mfc="none", mec="#e34948", mew=2, ms=18)
        ax.set_title(f"{'(a) 部屋＋凹凸 既知' if row == 0 else '(b) 部屋既知，凹凸なし'}：{name}", loc="left", fontsize=10.5); ax.set_xlabel("x (m)")
    fig.colorbar(im, ax=axes[row].tolist(), shrink=0.8, label="位相感度指標（正 = 小さな剛体を置くと残差が減る）")
fig.suptitle(f"位相微分（topological derivative）による「どこに物体があるか」の指標マップ：物体なしのモデルの順解と随伴解から計算，周波数ごとに正規化して加算（M = 10，配置 {seed}，緑 = 真の構造，▲ = マイク，赤丸 = ピーク）", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.savefig(f"/Users/antonykuo/Desktop/NeuralSDF_ESM/inverse/fig_td_map_seed{seed}.png", dpi=140, bbox_inches="tight", facecolor="#fcfcfb"); print("saved")

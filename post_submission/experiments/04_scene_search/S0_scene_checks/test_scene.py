import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, time, numpy as np
sys.path.insert(0, "."); from scene import *
from objroom import Observations, make_cfgs, objectives, completion
from fem_cache import get_fem_room
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RD = true_room_dict(); sc = Scene(TRUE)
# picture of the truth + sanity of the SDF
o = RD["outline"]; fig, ax = plt.subplots(figsize=(6, 5)); ax.plot(*np.vstack([o, o[:1]]).T, "k-")
for h in RD["holes"]: ax.plot(*np.vstack([h, h[:1]]).T, "r-")
ax.plot(*SRC, "b*"); ax.set_aspect("equal"); fig.savefig("fig_scene_truth_check.png", dpi=100)
f = scene_sdf(TRUE); print("sdf at src", f(np.array([SRC]))[0], "at (3.6,2.9) (inside disc)", f(np.array([[3.6, 2.9]]))[0], "at (2.0,0.04) (on bump)", f(np.array([[2.0, 0.04]]))[0], "at (2.0,0.08)", f(np.array([[2.0, 0.08]]))[0])
cfgs = make_cfgs([500.0], src=SRC, M=10)
t0 = time.time(); fem = get_fem_room(NAME, RD, cfgs[0].k); print(f"fem {time.time()-t0:.1f}s")
obs = Observations(sc, TRUE, [fem], cfgs, 10, 0, snr_db=30.0); fwd = SceneCache(sc)
t0 = time.time(); r = objectives(TRUE, obs, fwd, loo=False); print(f"J(true) {10*np.log10(r['fit']):.1f} dB in {time.time()-t0:.1f}s (incl. geometry)")
t0 = time.time(); r = objectives(TRUE, obs, fwd, loo=False); print(f"  cached eval {time.time()-t0:.2f}s")
print("completion(true)", completion(TRUE, obs, fwd))
ri = rough_init(); t0 = time.time(); print("J(rough room only)", 10*np.log10(objectives(ri, obs, fwd, loo=False)["fit"]), f"{time.time()-t0:.1f}s", "completion", completion(ri, obs, fwd))
tr = {"room": TRUE["room"], "objs": [], "feats": []}; print("J(true room, no objs)", 10*np.log10(objectives(tr, obs, fwd, loo=False)["fit"]), "completion", completion(tr, obs, fwd))
tro = {"room": TRUE["room"], "objs": TRUE["objs"], "feats": []}; print("J(true room+objs, no feats)", 10*np.log10(objectives(tro, obs, fwd, loo=False)["fit"]), "completion", completion(tro, obs, fwd))
g = fwd.get(TRUE, cfgs[0]); print("n_col", len(g["col"]), "n_es", len(g["Z"]), "wedges", None if g["extra"] is None else len(g["extra"].parts))

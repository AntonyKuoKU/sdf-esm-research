# diagnostic: with the TRUE room (no objects / no features in the model), does a disc-candidate grid rank the true objects first?
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, copy, numpy as np
from scene import *
from objroom import Observations, solve
from fem_cache import get_fem_room
RD = true_room_dict(); scene = Scene(TRUE)
for M in (10, 20):
    for freqs in ([500.0], [500.0, 700.0, 1000.0]):
        cfgs = scene_cfgs(freqs, M=M); fems = [get_fem_room(NAME + "v2", RD, c.k) for c in cfgs]
        obs = Observations(scene, TRUE, fems, cfgs, M, 0, snr_db=30.0); fwd = SceneCache(scene, 400)
        def J(sc):
            tot = 0
            for i, cfg in enumerate(cfgs):
                g = fwd.get(sc, cfg); est, _ = solve(g, cfg, obs.mics, obs.p_obs[i]); tot += np.sum(np.abs(est(obs.mics) - obs.p_obs[i])**2)/np.sum(np.abs(obs.p_obs[i])**2)
            return 10*np.log10(tot/len(cfgs))
        base = {"room": TRUE["room"], "objs": [], "feats": []}; J0 = J(base); cand = []
        for cx in np.arange(0.45, 4.56, 0.30):
            for cy in np.arange(0.45, 3.56, 0.30):
                s2 = copy.deepcopy(base); s2["objs"].append(["disc", [float(cx), float(cy), 0.25]]); cand.append((J(s2), cx, cy))
        cand.sort()
        tr = [J({"room": TRUE["room"], "objs": [o], "feats": []}) for o in TRUE["objs"]]
        print(f"M {M} freqs {freqs}: J(room only) {J0:.1f}; true objects alone: {np.round(tr,1).tolist()}; all true {J(TRUE):.1f}")
        print("   top-8 grid:", [(round(c[1],2), round(c[2],2), round(c[0],1)) for c in cand[:8]], flush=True)

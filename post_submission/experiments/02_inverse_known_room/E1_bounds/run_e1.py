# E1: upper/lower bounds and identifiability for "known shoebox + unknown disc pillar".
#   oracle  : true pillar (2.6, 3.8, r 0.4)      empty : no pillar
#   offsets : centre shifted / radius changed by fixed amounts (no optimisation)
#   scan    : data objectives vs centre offset on a fine grid (is the objective informative?)
# Run from NeuralSDF_ESM:  python experiments/02_inverse_known_room/E1_bounds/run_e1.py
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT/"lib")); 
import matplotlib; matplotlib.use("Agg")
from objroom import ObjectRoom, Observations, ForwardCache, objectives, completion, make_cfgs, db
from fem_cache import get_fem

TRUE = np.array([2.6, 3.8, 0.4]); M = 10; SEEDS = 5
room = ObjectRoom(); fwd = ForwardCache(room)
FREQ_SETS = {"1f": [1000.0], "3f": [500.0, 700.0, 1000.0]}
variants = [("oracle", TRUE), ("empty", None)]
variants += [(f"dx+{d:.2f}", TRUE + np.array([d, 0, 0])) for d in (0.05, 0.10, 0.20)]
variants += [(f"dr{d:+.2f}", TRUE + np.array([0, 0, d])) for d in (-0.10, -0.05, 0.05, 0.10)]

results = {"true": TRUE.tolist(), "M": M, "seeds": SEEDS, "tables": {}, "scan": {}}
for fs_name, freqs in FREQ_SETS.items():
    cfgs = make_cfgs(freqs, M=M)
    t0 = time.time(); fems = [get_fem("pillar", c.k) for c in cfgs]; print(f"[{fs_name}] FEM ready ({time.time()-t0:.0f}s)", flush=True)
    obs_list = [Observations(room, TRUE, fems, cfgs, M, seed) for seed in range(SEEDS)]
    rows = []
    for name, params in variants:
        comp = [completion(params, o, fwd)["mean_dB"] for o in obs_list]
        objs = [objectives(params, o, fwd) for o in obs_list]
        row = dict(variant=name, params=None if params is None else list(map(float, params)),
                   completion_dB=comp, completion_median_dB=float(np.median(comp)),
                   fit_dB=[db(x["fit"]) for x in objs], loo_dB=[db(x["loo"]) for x in objs])
        rows.append(row)
        print(f"[{fs_name}] {name:9s} completion median {row['completion_median_dB']:7.2f} dB [{min(comp):.1f}, {max(comp):.1f}]   "
              f"fit {np.median(row['fit_dB']):7.2f} dB   loo {np.median(row['loo_dB']):7.2f} dB", flush=True)
    results["tables"][fs_name] = rows
    # identifiability scan: objectives vs centre offset dx and vs radius offset dr (seed 0)
    o = obs_list[0]; scan = {"dx": [], "dr": []}
    for d in np.arange(-0.30, 0.301, 0.02):
        ob = objectives(TRUE + np.array([d, 0, 0]), o, fwd); cp = completion(TRUE + np.array([d, 0, 0]), o, fwd)["mean_dB"]
        scan["dx"].append(dict(d=float(d), fit_dB=db(ob["fit"]), loo_dB=db(ob["loo"]), completion_dB=cp))
    for d in np.arange(-0.20, 0.201, 0.02):
        if TRUE[2] + d <= 0.05: continue
        ob = objectives(TRUE + np.array([0, 0, d]), o, fwd); cp = completion(TRUE + np.array([0, 0, d]), o, fwd)["mean_dB"]
        scan["dr"].append(dict(d=float(d), fit_dB=db(ob["fit"]), loo_dB=db(ob["loo"]), completion_dB=cp))
    results["scan"][fs_name] = scan
    print(f"[{fs_name}] scan done: fit at dx=0 {scan['dx'][15]['fit_dB']:.1f} dB, at dx=+0.2 {scan['dx'][25]['fit_dB']:.1f} dB; loo {scan['dx'][15]['loo_dB']:.1f} -> {scan['dx'][25]['loo_dB']:.1f} dB", flush=True)
    (HERE/"e1_results.json").write_text(json.dumps(results, indent=1) + "\n")
print("ALL DONE")

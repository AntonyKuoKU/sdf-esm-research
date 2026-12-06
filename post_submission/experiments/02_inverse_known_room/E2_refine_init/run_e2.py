# E2: local refinement of the disc pillar (cx, cy, r) from perturbed initial guesses.
#   strategies : "1f"   single frequency 1 kHz, Nelder-Mead on the data objective
#                "3f"   joint objective over 500/700/1000 Hz
#                "hop"  frequency hopping: optimise at 500 Hz, then 700 (warm start), then 1000
#   objective  : fit (default) or loo
#   outputs    : parameter error (mm), completion NMSE (dB) at the solution, iterations/time
# Run from NeuralSDF_ESM:  python experiments/02_inverse_known_room/E2_refine_init/run_e2.py [--offsets 0.1 0.2 0.3] [--seeds 3] [--obj fit]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT/"lib")); 
import matplotlib; matplotlib.use("Agg")
from objroom import ObjectRoom, Observations, ForwardCache, objectives, completion, make_cfgs, db
from fem_cache import get_fem

ap = argparse.ArgumentParser()
ap.add_argument("--offsets", type=float, nargs="+", default=[0.10, 0.20, 0.30]); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--seed_list", type=int, nargs="*", default=None)
ap.add_argument("--M", type=int, default=10); ap.add_argument("--obj", default="fit", choices=["fit", "loo"])
ap.add_argument("--strategies", nargs="+", default=["1f", "3f", "hop", "grid"])
ap.add_argument("--grid_step", type=float, default=0.10); ap.add_argument("--grid_radii", type=float, nargs="+", default=[0.30, 0.45]); ap.add_argument("--topk", type=int, default=8); ap.add_argument("--maxfev", type=int, default=150)
ap.add_argument("--tag", default="")
args = ap.parse_args()
TRUE = np.array([2.6, 3.8, 0.4]); room = ObjectRoom(); fwd = ForwardCache(room)
FREQS = [500.0, 700.0, 1000.0]; cfgs_all = make_cfgs(FREQS, M=args.M); fems_all = [get_fem("pillar", c.k) for c in cfgs_all]


class SubObs:
    """View of an Observations object restricted to a subset of frequencies."""
    def __init__(self, obs, idx):
        self.cfgs = [obs.cfgs[i] for i in idx]; self.p_obs = [obs.p_obs[i] for i in idx]; self.p_gt = [obs.p_gt[i] for i in idx]
        self.mics, self.pin, self.mask = obs.mics, obs.pin, obs.mask


def run_nm(x0, obs, maxfev):
    hist = []
    def f(x):
        if x[2] < 0.05 or x[2] > 1.0 or not (0.3 < x[0] < room.Lx - 0.3 and 0.3 < x[1] < room.Ly - 0.3): return 1e3
        v = objectives(x, obs, fwd, loo=(args.obj == "loo"))[args.obj]; hist.append((list(map(float, x)), float(v))); return v
    res = minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-12, maxfev=maxfev, initial_simplex=np.array([x0, x0 + [0.05, 0, 0], x0 + [0, 0.05, 0], x0 + [0, 0, 0.03]])))
    return res.x, hist


def grid_search(obs):
    """coarse global search at the lowest frequency (fit objective); returns the top-k candidates"""
    sub = SubObs(obs, [0]); hist = []
    for cx in np.arange(0.5, room.Lx - 0.5 + 1e-9, args.grid_step):
        for cy in np.arange(0.5, room.Ly - 0.5 + 1e-9, args.grid_step):
            for r in args.grid_radii:
                x = np.array([cx, cy, r]); hist.append((list(map(float, x)), float(objectives(x, sub, fwd, loo=False)["fit"])))
    hist.sort(key=lambda t: t[1])
    cands, used = [], []
    for x, v in hist:                                   # top-k, at least 0.25 m apart
        if all(np.hypot(x[0] - u[0], x[1] - u[1]) > 0.25 for u in used): cands.append(np.array(x)); used.append(x)
        if len(cands) >= args.topk: break
    return cands, hist


def hop(x, obs):
    """500 -> 700 -> 1000 Hz, each stage Nelder-Mead; the 1 kHz stage is restarted once from its own result"""
    hist = []
    for i in range(3):
        x, h = run_nm(x, SubObs(obs, [i]), args.maxfev//2); hist += h
    x, h = run_nm(x, SubObs(obs, [2]), args.maxfev//2); hist += h
    return x, hist


def solve_case(strategy, x0, obs):
    t0 = time.time(); hist_all = []
    if strategy == "grid":                                   # ignores x0: multi-start = top-k grid points at 500 Hz -> hopping -> select by 3f fit
        cands, h = grid_search(obs); hist_all += h; finals = []
        for x in cands:
            x, h = hop(x, obs); hist_all += h
            finals.append((objectives(x, obs, fwd, loo=False)["fit"], x))
        finals.sort(key=lambda t: t[0]); x = finals[0][1]
        print(f"      grid candidates -> final 3f fit (dB): " + ", ".join(f"({c[0]:.2f},{c[1]:.2f},{c[2]:.2f})->{10*np.log10(v):.1f}" for v, c in finals), flush=True)
        return x, hist_all, time.time() - t0
    if strategy == "1f": x, h = run_nm(x0, SubObs(obs, [2]), args.maxfev); hist_all += h
    elif strategy == "3f": x, h = run_nm(x0, obs, args.maxfev); hist_all += h
    elif strategy == "hop":
        x, h = hop(np.array(x0, float), obs); hist_all += h
    return x, hist_all, time.time() - t0


results = dict(true=TRUE.tolist(), args=vars(args), cases=[])
rng = np.random.default_rng(7)
for seed in (args.seed_list if args.seed_list else range(args.seeds)):
    obs = Observations(room, TRUE, fems_all, cfgs_all, args.M, seed)
    upper = completion(TRUE, obs, fwd)["mean_dB"]; lower = completion(None, obs, fwd)["mean_dB"]
    for off in args.offsets:
        ang = rng.uniform(0, 2*np.pi); x0 = TRUE + np.array([off*np.cos(ang), off*np.sin(ang), rng.uniform(-0.3, 0.3)*off])
        for strat in args.strategies:
            x, hist, dt = solve_case(strat, x0, obs)
            comp = completion(x, obs, fwd)["mean_dB"]
            err_c = 1e3*float(np.linalg.norm(x[:2] - TRUE[:2])); err_r = 1e3*float(x[2] - TRUE[2])
            case = dict(seed=seed, offset=off, x0=list(map(float, x0)), strategy=strat, x=list(map(float, x)), centre_err_mm=err_c, radius_err_mm=err_r,
                        completion_dB=comp, upper_dB=upper, lower_dB=lower, n_eval=len(hist), time_s=dt, hist=hist)
            results["cases"].append(case)
            print(f"seed {seed} off {off:.2f} m  {strat:3s}: centre err {err_c:6.1f} mm, radius err {err_r:+6.1f} mm, completion {comp:6.1f} dB (upper {upper:.1f}, lower {lower:.1f}), {len(hist)} evals, {dt:.0f}s", flush=True)
            (HERE/f"e2_results{args.tag}.json").write_text(json.dumps(results, indent=1) + "\n")
print("ALL DONE")

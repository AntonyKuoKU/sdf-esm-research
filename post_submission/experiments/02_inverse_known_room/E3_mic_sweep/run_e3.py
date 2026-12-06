# E3: microphone-count sweep for joint completion + pillar estimation (frequency hopping, 10 cm initial offset).
#   outputs per (M, seed): completion NMSE of estimated / true / empty geometry, centre & radius error, time.
# Run from NeuralSDF_ESM:  python experiments/02_inverse_known_room/E3_mic_sweep/run_e3.py
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT/"lib")); 
import matplotlib; matplotlib.use("Agg")
from objroom import ObjectRoom, Observations, ForwardCache, objectives, completion, make_cfgs
from fem_cache import get_fem

ap = argparse.ArgumentParser()
ap.add_argument("--Ms", type=int, nargs="+", default=[2, 4, 8, 16, 32]); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--offset", type=float, default=0.10); ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--maxfev", type=int, default=75)
args = ap.parse_args()
TRUE = np.array([2.6, 3.8, 0.4]); room = ObjectRoom(); fwd = ForwardCache(room)
FREQS = [500.0, 700.0, 1000.0]; fems = [get_fem("pillar", c.k) for c in make_cfgs(FREQS, M=10)]


class Sub:
    def __init__(s, o, i): s.cfgs = [o.cfgs[j] for j in i]; s.p_obs = [o.p_obs[j] for j in i]; s.p_gt = [o.p_gt[j] for j in i]; s.mics, s.pin, s.mask = o.mics, o.pin, o.mask


def nm(x0, obs):
    f = lambda x: objectives(x, obs, fwd, loo=False)["fit"] if (0.05 < x[2] < 1.0 and 0.3 < x[0] < room.Lx - 0.3 and 0.3 < x[1] < room.Ly - 0.3) else 1e3
    return minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-12, maxfev=args.maxfev,
                    initial_simplex=np.array([x0, x0 + [0.05, 0, 0], x0 + [0, 0.05, 0], x0 + [0, 0, 0.03]]))).x


def hop(x, obs):
    for i in (0, 1, 2, 2): x = nm(x, Sub(obs, [i]))
    return x


results = dict(true=TRUE.tolist(), args=vars(args), rows=[]); rng = np.random.default_rng(11)
for M in args.Ms:
    cfgs = make_cfgs(FREQS, M=M)
    for seed in range(args.seeds):
        obs = Observations(room, TRUE, fems, cfgs, M, seed, snr_db=args.snr)
        ang = rng.uniform(0, 2*np.pi); x0 = TRUE + np.array([args.offset*np.cos(ang), args.offset*np.sin(ang), rng.uniform(-0.3, 0.3)*args.offset])
        t0 = time.time(); x = hop(x0, obs); dt = time.time() - t0
        est = completion(x, obs, fwd); up = completion(TRUE, obs, fwd); lo = completion(None, obs, fwd)
        row = dict(M=M, seed=seed, x=list(map(float, x)), centre_err_mm=1e3*float(np.linalg.norm(x[:2] - TRUE[:2])), radius_err_mm=1e3*float(x[2] - TRUE[2]),
                   completion=est["per_freq"], completion_mean_dB=est["mean_dB"], upper_mean_dB=up["mean_dB"], lower_mean_dB=lo["mean_dB"],
                   upper=up["per_freq"], lower=lo["per_freq"], time_s=dt)
        results["rows"].append(row)
        print(f"M={M:2d} seed {seed}: centre {row['centre_err_mm']:6.1f} mm, radius {row['radius_err_mm']:+6.1f} mm | completion est {est['mean_dB']:6.1f}  true {up['mean_dB']:6.1f}  empty {lo['mean_dB']:6.1f} dB | 1 kHz est {est['per_freq'][2]:6.1f} true {up['per_freq'][2]:6.1f} | {dt:.0f}s", flush=True)
        (HERE/"e3_results.json").write_text(json.dumps(results, indent=1) + "\n")
print("ALL DONE")

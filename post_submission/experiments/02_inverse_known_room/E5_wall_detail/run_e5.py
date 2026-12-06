# E5: wall detail as the unknown. Truth = L-room with a smooth bump (x0, a, W) on the bottom wall; skeleton known.
#   model  : the same bump family, params (x0, a, W); SDF = exact polygon distance of the L-outline with the bump
#   refs   : upper = true bump, lower = plain L-room (bump ignored)
#   solver : frequency hopping 500 -> 700 -> 1000 Hz, init x0 +- 0.30 m, a = 0.05, W = 0.30; M = 10; 5 configurations
# Run from NeuralSDF_ESM:  python experiments/02_inverse_known_room/E5_wall_detail/run_e5.py [--a 0.10]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT/"lib")); 
import matplotlib; matplotlib.use("Agg")
from objroom import Observations, ForwardCache, objectives, completion, make_cfgs
from rooms_hybrid import make_lroom_bump, lroom_bump_outline, PolygonSDF
from geometry_sdf import sdf_lroom
from geometry_sdf_proj import SDFGeometryProj
from corner_basis import corner_bases_from_sdf
from fem_cache import get_fem_room

ap = argparse.ArgumentParser(); ap.add_argument("--a", type=float, default=0.10); ap.add_argument("--M", type=int, default=10); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--maxfev", type=int, default=75); ap.add_argument("--init", default="offset", choices=["offset", "grid"]); ap.add_argument("--tag", default=""); ap.add_argument("--seed_list", type=int, nargs="*", default=None)
args = ap.parse_args()
TRUE = np.array([2.8, args.a, 0.40]); RT = make_lroom_bump(x0=2.8, a=args.a, W=0.40)
FREQS = [500.0, 700.0, 1000.0]; fems = [get_fem_room(RT["name"], RT, c.k) for c in make_cfgs(FREQS, M=10)]


class BumpRoom:
    """known L-room skeleton + bump (x0, a, W) on the bottom wall; params=None -> plain L-room"""
    bbox, src = RT["bbox"], RT["src"]
    def sdf(self, p):
        if p is None: return sdf_lroom(4, 6, 2, 3)
        return PolygonSDF(lroom_bump_outline(x0=p[0], a=p[1], W=p[2]))
    def geometry(self, p, cfg):
        geo = SDFGeometryProj(self.sdf(p), self.bbox); lam = cfg.wavelength
        Z, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam); col, n = geo.level_set(0.0, cfg.col_spacing_frac*lam)
        return dict(Z=Z, col=col, n=n, extra=corner_bases_from_sdf(geo, cfg.k, 2), geo=geo)


room = BumpRoom(); fwd = ForwardCache(room)
class Sub:
    def __init__(s, o, i): s.cfgs = [o.cfgs[j] for j in i]; s.p_obs = [o.p_obs[j] for j in i]; s.p_gt = [o.p_gt[j] for j in i]; s.mics, s.pin, s.mask = o.mics, o.pin, o.mask
def nm(x0, obs):
    f = lambda x: objectives(x, obs, fwd, loo=False)["fit"] if (1.0 < x[0] < 3.4 and -0.25 < x[1] < 0.3 and 0.12 < x[2] < 0.8) else 1e3
    return minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-12, maxfev=args.maxfev, initial_simplex=np.array([x0, x0 + [0.1, 0, 0], x0 + [0, 0.03, 0], x0 + [0, 0, 0.1]]))).x
def hop(x, obs):
    for i in (0, 1, 2, 2): x = nm(x, Sub(obs, [i]))
    return x
def bump_err(x):
    xs = np.linspace(1.5, 4.0, 1001); from rooms_hybrid import bump_profile
    d = (bump_profile((xs - x[0])/x[2], x[1]) - bump_profile((xs - TRUE[0])/TRUE[2], TRUE[1]))*1e3; return float(np.sqrt(np.mean(d**2))), float(np.abs(d).max())

results = dict(true=TRUE.tolist(), args=vars(args), rows=[]); rng = np.random.default_rng(3)
cfgs = make_cfgs(FREQS, M=args.M)
for seed in (args.seed_list if args.seed_list else range(args.seeds)):
    obs = Observations(room, TRUE, fems, cfgs, args.M, seed)
    up = completion(TRUE, obs, fwd); lo = completion(None, obs, fwd)
    t0 = time.time()
    if args.init == "offset":
        x0 = np.array([TRUE[0] + rng.choice([-0.3, 0.3]), 0.05, 0.30]); x = hop(x0, obs)
    else:                                   # 1-D grid along the wall at 500 Hz -> top-3 -> hop -> select by 3f fit
        sub = Sub(obs, [0]); cand = []
        for gx in np.arange(1.2, 3.41, 0.1):
            for ga in (0.04, 0.10):
                xg = np.array([gx, ga, 0.30]); cand.append((objectives(xg, sub, fwd, loo=False)["fit"], xg))
        cand.sort(key=lambda t: t[0]); picks, used = [], []
        for v, xg in cand:
            if all(abs(xg[0] - u) > 0.25 for u in used): picks.append(xg); used.append(xg[0])
            if len(picks) >= 3: break
        finals = []
        for xg in picks:
            xf = hop(xg, obs); finals.append((objectives(xf, obs, fwd, loo=False)["fit"], xf))
        finals.sort(key=lambda t: t[0]); x = finals[0][1]; x0 = picks[0]
        print(f"   grid picks {[round(p[0],2) for p in picks]} -> finals " + ", ".join(f"({c[0]:.2f},{c[1]*100:.1f}cm,{c[2]*100:.0f}cm)->{10*np.log10(v):.1f} dB" for v, c in finals), flush=True)
    dt = time.time() - t0
    est = completion(x, obs, fwd); be = bump_err(x)
    row = dict(seed=seed, x0=x0.tolist(), x=list(map(float, x)), x0_err_mm=1e3*float(x[0] - TRUE[0]), a_err_mm=1e3*float(x[1] - TRUE[1]), W_err_mm=1e3*float(x[2] - TRUE[2]),
               profile_rms_mm=be[0], profile_max_mm=be[1], completion=est["per_freq"], completion_mean_dB=est["mean_dB"], upper=up["per_freq"], upper_mean_dB=up["mean_dB"], lower_mean_dB=lo["mean_dB"], time_s=dt)
    results["rows"].append(row)
    print(f"seed {seed}: x0 {x[0]:.3f} ({row['x0_err_mm']:+.0f} mm)  a {x[1]*100:.2f} cm ({row['a_err_mm']:+.1f} mm)  W {x[2]*100:.1f} cm ({row['W_err_mm']:+.0f} mm)  profile rms/max {be[0]:.1f}/{be[1]:.1f} mm | "
          f"completion {est['mean_dB']:6.1f} (1 kHz {est['per_freq'][2]:6.1f})  upper {up['mean_dB']:6.1f} ({up['per_freq'][2]:6.1f})  no-bump {lo['mean_dB']:6.1f} | {dt:.0f}s", flush=True)
    (HERE/f"e5_results_a{args.a}{args.tag}.json").write_text(json.dumps(results, indent=1) + "\n")
print("ALL DONE")

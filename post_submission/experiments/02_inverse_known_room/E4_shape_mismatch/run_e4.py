# E4: shape mismatch. Truth = 3-lobe pillar (r0 0.45, a3 0.04, phi 0) in the known shoebox; FEM truth.
#   models : disc (cx, cy, r)  |  lobe3 (cx, cy, r0, a3, phi)
#   refs   : upper = exact true outline, lower = empty room, "best disc" = true centre with r = r0
#   solver : frequency hopping 500 -> 700 -> 1000 Hz (1 kHz restarted), init = true centre + 10 cm, 5 configurations
# Run from NeuralSDF_ESM:  python experiments/02_inverse_known_room/E4_shape_mismatch/run_e4.py [--Ms 10 16]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT/"lib")); 
import matplotlib; matplotlib.use("Agg")
from objroom import ObjectRoom, Observations, ForwardCache, objectives, completion, make_cfgs, lobe_outline
from rooms_hybrid import make_star_pillar_room
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room

ap = argparse.ArgumentParser(); ap.add_argument("--Ms", type=int, nargs="+", default=[10, 16]); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--maxfev", type=int, default=75)
args = ap.parse_args()
C0, R0, A3, PHI = np.array([2.6, 3.8]), 0.45, 0.04, 0.0
RT = make_star_pillar_room(r0=R0, a3=A3, a5=0.0)
class TrueRoom:                                    # shim so Observations can sample mics / grid from the true room
    bbox, src = RT["bbox"], RT["src"]
    def sdf(self, params): return RT["sdf"]()
FREQS = [500.0, 700.0, 1000.0]
fems = [get_fem_room(RT["name"], RT, c.k) for c in make_cfgs(FREQS, M=10)]
rooms = {"disc": ObjectRoom(obj="disc"), "lobe3": ObjectRoom(obj="lobe3")}
fwds = {k: ForwardCache(v) for k, v in rooms.items()}
true_outline = lobe_outline(C0, R0, A3, PHI, 720); true_sdf = RT["sdf"]()


class Sub:
    def __init__(s, o, i): s.cfgs = [o.cfgs[j] for j in i]; s.p_obs = [o.p_obs[j] for j in i]; s.p_gt = [o.p_gt[j] for j in i]; s.mics, s.pin, s.mask = o.mics, o.pin, o.mask


def nm(x0, obs, fwd, step):
    def f(x):
        if not (0.05 < x[2] < 1.0 and 0.3 < x[0] < 3.7 and 0.3 < x[1] < 5.7): return 1e3
        if len(x) > 3 and not (-0.2 < x[3] < 0.2): return 1e3
        return objectives(x, obs, fwd, loo=False)["fit"]
    simplex = np.array([x0] + [x0 + d for d in np.diag(step)])
    return minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-12, maxfev=args.maxfev*(1 if len(x0) == 3 else 2), initial_simplex=simplex)).x


def hop(x, obs, fwd, step):
    for i in (0, 1, 2, 2): x = nm(x, Sub(obs, [i]), fwd, step)
    return x


def shape_err(model, x):
    """distance of the fitted outline from the true outline: rms / max of |phi_true| on the fitted outline (mm)"""
    if model == "disc": th = np.linspace(0, 2*np.pi, 720, endpoint=False); pts = np.stack([x[0] + x[2]*np.cos(th), x[1] + x[2]*np.sin(th)], 1)
    else: pts = lobe_outline(x[:2], x[2], x[3], x[4], 720)
    d = np.abs(true_sdf(pts))*1e3; return float(np.sqrt(np.mean(d**2))), float(d.max())


results = dict(truth=dict(c=C0.tolist(), r0=R0, a3=A3, phi=PHI), args=vars(args), rows=[]); rng = np.random.default_rng(5)
for M in args.Ms:
    cfgs = make_cfgs(FREQS, M=M)
    for seed in range(args.seeds):
        obs = Observations(TrueRoom(), None, fems, cfgs, M, seed)
        # references through the same solver: exact outline, empty room, best disc (true centre, r = r0)
        up = completion(None, obs, ForwardCache(type("TR", (), {"geometry": lambda self, p, cfg: rooms["disc"].geometry.__func__(self, p, cfg), "sdf": lambda self, p: true_sdf, "bbox": RT["bbox"]})()))
        lo = completion(None, obs, fwds["disc"]); bd = completion(np.r_[C0, R0], obs, fwds["disc"])
        ang = rng.uniform(0, 2*np.pi); c_init = C0 + 0.10*np.array([np.cos(ang), np.sin(ang)])
        row = dict(M=M, seed=seed, upper_mean_dB=up["mean_dB"], upper=up["per_freq"], lower_mean_dB=lo["mean_dB"], bestdisc_mean_dB=bd["mean_dB"], bestdisc=bd["per_freq"], fits={})
        for model, x0, step in (("disc", np.r_[c_init, R0 + rng.uniform(-0.03, 0.03)], [0.05, 0.05, 0.03]),
                                ("lobe3", np.r_[c_init, R0 + rng.uniform(-0.03, 0.03), 0.02, 0.3], [0.05, 0.05, 0.03, 0.02, 0.3])):
            t0 = time.time(); x = hop(x0, obs, fwds[model], step); dt = time.time() - t0
            est = completion(x, obs, fwds[model]); se = shape_err(model, x)
            row["fits"][model] = dict(x=list(map(float, x)), completion_mean_dB=est["mean_dB"], completion=est["per_freq"], shape_rms_mm=se[0], shape_max_mm=se[1],
                                      centre_err_mm=1e3*float(np.linalg.norm(x[:2] - C0)), time_s=dt)
            print(f"M={M:2d} seed {seed} {model:5s}: x={np.round(x, 3).tolist()}  centre {row['fits'][model]['centre_err_mm']:5.1f} mm  outline rms/max {se[0]:.1f}/{se[1]:.1f} mm  "
                  f"completion {est['mean_dB']:6.1f} (1 kHz {est['per_freq'][2]:6.1f}) | upper {up['mean_dB']:6.1f} ({up['per_freq'][2]:6.1f}) bestdisc {bd['mean_dB']:6.1f} empty {lo['mean_dB']:6.1f} | {dt:.0f}s", flush=True)
        results["rows"].append(row); (HERE/"e4_results.json").write_text(json.dumps(results, indent=1) + "\n")
print("ALL DONE")

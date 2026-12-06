# S2: "room first, then ALL objects jointly" — assumes the object COUNT (3) and starts with discs (type unknown);
# differential evolution over the 9 object parameters at 300+500 Hz, then block NM ladder 500/700 -> 700/1000,
# rbox-upgrade test per object, optional room co-fit.  --room true : room known (upper-bound test)
#                                                        --room s1   : room from S1 stage A (3-10 cm off), co-fitted
# Run:  python experiments/04_scene_search/S2_room_first/run_s2_joint.py --seed 0 --room true
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
import sys, json, time, argparse, copy
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, differential_evolution
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from scene import *
from objroom import Observations, solve
from fem_cache import get_fem_room
import method_b_esm as b

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--room", default="true", choices=["true", "s1"]); ap.add_argument("--n_obj", type=int, default=3)
ap.add_argument("--de_freqs", type=float, nargs="+", default=[300., 500.]); ap.add_argument("--popsize", type=int, default=12); ap.add_argument("--maxiter", type=int, default=50)
ap.add_argument("--tag", default=""); ap.add_argument("--feats", default="none", choices=["none", "true"], help="true: the TRUE wall features are given to the model")
args = ap.parse_args()
FREQS = [100., 150., 200., 300., 500., 700., 1000.]; cfgs = scene_cfgs(FREQS, M=args.M); RD = true_room_dict()
fems = [get_fem_room(NAME + "v2", RD, c.k) for c in cfgs]; scene = Scene(TRUE)
obs = Observations(scene, TRUE, fems, cfgs, args.M, args.seed, snr_db=args.snr); fwd = SceneCache(scene, 64)
fi = {int(f): i for i, f in enumerate(FREQS)}; DE = [fi[int(f)] for f in args.de_freqs]; MID = [fi[500], fi[700]]; HI = [fi[700], fi[1000]]; TOP = [fi[500], fi[700], fi[1000]]
t_start = time.time(); n_eval = [0]
def log(m): print(f"[{time.time()-t_start:6.0f}s] {m}", flush=True)
dB = lambda x: 10*np.log10(max(x, 1e-30))

def valid(sc):
    xl, yb, xr, yt = sc["room"]; sx, sy = SRC
    for i, (k, p) in enumerate(sc["objs"]):
        r = p[2] if k == "disc" else max(p[2], p[3]); rin = p[2] if k == "disc" else min(p[2], p[3])
        if rin < 0.08 or r > 0.8: return False
        if not (xl + r + 0.15 < p[0] < xr - r - 0.15 and yb + r + 0.15 < p[1] < yt - r - 0.15): return False
        if np.hypot(p[0] - sx, p[1] - sy) < r + 0.25: return False
        for k2, p2 in sc["objs"][:i]:
            r2 = p2[2] if k2 == "disc" else max(p2[2], p2[3])
            if np.hypot(p[0] - p2[0], p[1] - p2[1]) < r + r2 + 0.15: return False
    return True
def J(sc, idx):
    if not valid(sc): return 1.0
    n_eval[0] += 1; tot = 0.0
    for i in idx:
        cfg, p = cfgs[i], obs.p_obs[i]; g = fwd.get(sc, cfg); est, _ = solve(g, cfg, obs.mics, p); tot += np.sum(np.abs(est(obs.mics) - p)**2)/np.sum(np.abs(p)**2)
    return tot/len(idx)
def completion(sc, idx=None):
    idx = TOP if idx is None else idx; out = []
    for i in idx:
        cfg = cfgs[i]; g = fwd.get(sc, cfg); est, _ = solve(g, cfg, obs.mics, obs.p_obs[i]); out.append(float(b.nmse_db(est(obs.pin)[obs.mask], obs.p_gt[i][obs.mask])))
    return dict(per_freq=out, mean_dB=float(np.mean(out)))
def get_block(sc, blk):
    kind, i = blk; return list(sc["room"]) if kind == "room" else list(sc["objs"][i][1])
def set_block(sc, blk, x):
    sc = copy.deepcopy(sc); kind, i = blk; x = [float(v) for v in x]
    if kind == "room": sc["room"] = x
    else: sc["objs"][i][1] = x
    return sc
def nm(sc, blk, idx, maxfev=60):
    x0 = np.array(get_block(sc, blk)); kind, i = blk
    st = np.array([0.05]*4 if kind == "room" else ([0.04, 0.04, 0.02] if sc["objs"][i][0] == "disc" else [0.04, 0.04, 0.02, 0.02]))
    simplex = np.vstack([x0] + [x0 + st*np.eye(len(x0))[j] for j in range(len(x0))])
    res = minimize(lambda x: J(set_block(sc, blk, x), idx), x0, method="Nelder-Mead", options=dict(maxfev=maxfev, initial_simplex=simplex, xatol=5e-4, fatol=1e-6))
    best = set_block(sc, blk, res.x); Jb = J(best, idx); J0 = J(sc, idx); return (best, Jb) if Jb <= J0 else (sc, J0)
def match(sc):
    out = []
    for k, p in TRUE["objs"]:
        best = None
        for k2, p2 in sc["objs"]:
            d = np.hypot(p2[0] - p[0], p2[1] - p[1]); sz = (p2[2] if k2 == "disc" else (p2[2] + p2[3])/2) - (p[2] if k == "disc" else (p[2] + p[3])/2)
            if best is None or d < best[0]: best = (d, sz, k2)
        out.append(dict(true=[k, p], center_mm=1e3*best[0], size_mm=1e3*best[1], kind=best[2]))
    return out
record = dict(args=vars(args), true=TRUE, stages=[])
def snapshot(tag, sc):
    c = completion(sc); m = match(sc)
    e = dict(tag=tag, scene=copy.deepcopy(sc), completion=c["per_freq"], completion_mean_dB=c["mean_dB"], J_top_dB=dB(J(sc, TOP)), match=m, time_s=time.time() - t_start, n_eval=n_eval[0]); record["stages"].append(e)
    log(f"== {tag}: completion {c['mean_dB']:.1f} dB  J_top {e['J_top_dB']:.1f} | " + "; ".join(f"{x['true'][0]}: {x['center_mm']:.0f} mm / {x['size_mm']:+.0f} mm ({x['kind']})" for x in m) + f" | {describe(sc)}")
    (HERE/f"s2_seed{args.seed}_{args.room}{"_feats" if args.feats == "true" else ""}{args.tag}.json").write_text(json.dumps(record, indent=1) + "\n"); return e

FEATS = copy.deepcopy(TRUE["feats"]) if args.feats == "true" else []
# ---- room
if args.room == "true": room = list(TRUE["room"])
else:
    s1 = json.loads((EXP/"04_scene_search"/"S1_unknown_count"/f"s1_seed{args.seed}.json").read_text()); room = [e for e in s1["stages"] if e["tag"].startswith("A:")][0]["scene"]["room"]
log(f"S2 seed {args.seed}: feats {args.feats}, room {args.room} {np.round(room,3).tolist()}, n_obj {args.n_obj}, DE at {args.de_freqs}, pop {args.popsize}x9, maxiter {args.maxiter}")
record["upper"] = completion(TRUE); record["room_only"] = completion({"room": room, "objs": [], "feats": FEATS})
log(f"upper {record['upper']['mean_dB']:.1f}; room-only (this room) {record['room_only']['mean_dB']:.1f}; J_DE(true objs, this room, feats={args.feats}) {dB(J({'room': room, 'objs': TRUE['objs'], 'feats': FEATS}, DE)):.1f} dB")

# ---- differential evolution over all objects jointly (discs)
xl, yb, xr, yt = room; bounds = [(xl + 0.3, xr - 0.3), (yb + 0.3, yt - 0.3), (0.12, 0.45)]*args.n_obj
def unpack(x): return {"room": room, "objs": [["disc", [float(x[3*i]), float(x[3*i+1]), float(x[3*i+2])]] for i in range(args.n_obj)], "feats": FEATS}
hist = []
def cb(xk, convergence):
    hist.append(dict(gen=len(hist), J_dB=dB(J(unpack(xk), DE)), x=list(map(float, xk)), t=time.time() - t_start))
    if len(hist) % 5 == 0: log(f"  DE gen {len(hist)}: J {hist[-1]['J_dB']:.1f} dB  {describe(unpack(xk))}")
t0 = time.time()
res = differential_evolution(lambda x: J(unpack(x), DE), bounds, popsize=args.popsize, maxiter=args.maxiter, seed=args.seed, tol=1e-8, mutation=(0.5, 1.0), recombination=0.7, polish=False, callback=cb, init="latinhypercube")
sc = unpack(res.x); record["de_hist"] = hist; log(f"DE done in {time.time()-t0:.0f}s, {res.nfev} evals, J_DE {dB(res.fun):.1f} dB")
snapshot("DE @300+500 (discs)", sc)
# ---- ladder: block NM at 500/700, rbox upgrade test, then 700/1000, optional room co-fit
for cyc, idx in enumerate([MID, MID, HI, TOP]):
    for i in range(args.n_obj): sc, Jb = nm(sc, ("obj", i), idx)
    if args.room == "s1": sc, Jb = nm(sc, ("room", 0), idx, 40)
    if cyc == 1:
        for i in range(args.n_obj):
            if sc["objs"][i][0] != "disc": continue
            cx, cy, r = sc["objs"][i][1]; s4 = copy.deepcopy(sc); s4["objs"][i] = ["rbox", [cx, cy, r, r]]; s4, J4 = nm(s4, ("obj", i), idx, 80); g = dB(J(sc, idx)) - dB(J4)
            log(f"   rbox test obj {i}: gain {g:.1f} dB -> {'rbox' if g > 1.0 else 'disc'}")
            if g > 1.0: sc = s4
    snapshot(f"ladder {cyc} @{[int(FREQS[j]) for j in idx]}", sc)
record["final"] = sc; (HERE/f"s2_seed{args.seed}_{args.room}{"_feats" if args.feats == "true" else ""}{args.tag}.json").write_text(json.dumps(record, indent=1) + "\n"); log(f"S2 DONE ({n_eval[0]} evals)")

# S3: topological-derivative peaks (multi-source) as the INITIALISER for the parametric objects, then block-NM ladder
# using all sources' data.  Room + wall features known (isolates the "find the objects" question).
# Run: python experiments/04_scene_search/S3_td_init/run_s3_td_init.py --peaks_log experiments/04_scene_search/S3_td_init/td_multisrc8.log --n_src 8
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, re, time, argparse, copy
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from scene import *
from objroom import Observations, solve
from fem_cache import get_fem_room
import method_b_esm as b
ap = argparse.ArgumentParser(); ap.add_argument("--peaks_log", default=str(HERE/"td_multisrc8.log")); ap.add_argument("--n_src", type=int, default=8); ap.add_argument("--n_init", type=int, default=4)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--M", type=int, default=10); ap.add_argument("--tag", default=""); ap.add_argument("--thr", type=float, default=1.5)
args = ap.parse_args()
SRCS = [(1.1, 1.4), (4.3, 3.3), (2.4, 1.9), (0.8, 3.2), (4.4, 0.6), (0.7, 0.7), (2.6, 3.5), (4.5, 2.0)][:args.n_src]
FR = [300., 500., 700., 1000.]; fi = {int(f): i for i, f in enumerate(FR)}
txt = Path(args.peaks_log).read_text(); m = re.search(r"ALL SOURCES summed peaks: (\[.*\])", txt); peaks = eval(m.group(1)); peaks = [np.array(p) for p, v in peaks]
t0 = time.time(); log = lambda s: print(f"[{time.time()-t0:5.0f}s] {s}", flush=True)
# observations for every source at COMMON microphones
RD0 = true_room_dict(); OBS = []; mics_ref = None
for si, src in enumerate(SRCS):
    cfgs = scene_cfgs(FR, M=args.M, src=src); fems = [get_fem_room(NAME + "v2", dict(RD0, src=src), c.k) for c in cfgs]; scene = Scene(TRUE, src=src)
    obs = Observations(scene, TRUE, fems, cfgs, args.M, args.seed, snr_db=30.0)
    if mics_ref is None: mics_ref = obs.mics.copy()
    obs.mics = mics_ref.copy(); rng = np.random.default_rng(args.seed + 100*si); obs.p_obs = []
    for cfg, fem in zip(cfgs, fems):
        p_mic = cfg.beta_true*b.G(obs.mics, np.array([src]), cfg.k)[:, 0] + fem.reflected(obs.mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-30/20)
        obs.p_obs.append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M)))
    OBS.append((cfgs, obs, SceneCache(scene, 48)))
log(f"S3: {len(SRCS)} sources, M {args.M}, peaks {[np.round(p,2).tolist() for p in peaks]}")
def valid(sc):
    xl, yb, xr, yt = sc["room"]
    for i, (k, p) in enumerate(sc["objs"]):
        r = p[2] if k == "disc" else max(p[2], p[3]); rin = p[2] if k == "disc" else min(p[2], p[3])
        if rin < 0.08 or r > 0.8 or not (xl + r + 0.15 < p[0] < xr - r - 0.15 and yb + r + 0.15 < p[1] < yt - r - 0.15): return False
        if any(np.hypot(p[0] - s[0], p[1] - s[1]) < r + 0.25 for s in SRCS): return False
        for k2, p2 in sc["objs"][:i]:
            r2 = p2[2] if k2 == "disc" else max(p2[2], p2[3])
            if np.hypot(p[0] - p2[0], p[1] - p2[1]) < r + r2 + 0.15: return False
    return True
def J(sc, idx):
    if not valid(sc): return 1.0
    tot = 0.0
    for cfgs, obs, fwd in OBS:
        for i in idx:
            g = fwd.get(sc, cfgs[i]); est, _ = solve(g, cfgs[i], obs.mics, obs.p_obs[i]); tot += np.sum(np.abs(est(obs.mics) - obs.p_obs[i])**2)/np.sum(np.abs(obs.p_obs[i])**2)
    return tot/(len(idx)*len(OBS))
dB = lambda x: 10*np.log10(max(x, 1e-30))
def completion(sc, idx=(1, 2, 3)):
    out = []
    for cfgs, obs, fwd in OBS:
        for i in idx:
            g = fwd.get(sc, cfgs[i]); est, _ = solve(g, cfgs[i], obs.mics, obs.p_obs[i]); out.append(float(b.nmse_db(est(obs.pin)[obs.mask], obs.p_gt[i][obs.mask])))
    return float(np.mean(out))
def nm(sc, i, idx, maxfev=60):
    x0 = np.array(sc["objs"][i][1]); st = np.array([0.04, 0.04, 0.02] if sc["objs"][i][0] == "disc" else [0.04, 0.04, 0.02, 0.02])
    def setx(x): s2 = copy.deepcopy(sc); s2["objs"][i][1] = [float(v) for v in x]; return s2
    res = minimize(lambda x: J(setx(x), idx), x0, method="Nelder-Mead", options=dict(maxfev=maxfev, initial_simplex=np.vstack([x0] + [x0 + st*np.eye(len(x0))[j] for j in range(len(x0))]), xatol=5e-4, fatol=1e-6))
    best = setx(res.x); return (best, J(best, idx)) if J(best, idx) <= J(sc, idx) else (sc, J(sc, idx))
def match(sc):
    out = []
    for k, p in TRUE["objs"]:
        best = min(((np.hypot(p2[0] - p[0], p2[1] - p[1]), (p2[2] if k2 == "disc" else (p2[2] + p2[3])/2) - (p[2] if k == "disc" else (p[2] + p[3])/2), k2) for k2, p2 in sc["objs"]), default=(9, 0, "-"))
        out.append(f"{k}: {1e3*best[0]:.0f} mm / {1e3*best[1]:+.0f} mm ({best[2]})")
    return "; ".join(out)
rec = dict(args=vars(args), peaks=[p.tolist() for p in peaks], stages=[])
def snap(tag, sc):
    c = completion(sc); e = dict(tag=tag, scene=copy.deepcopy(sc), completion_mean_dB=c, J_top_dB=dB(J(sc, [1, 2, 3]))); rec["stages"].append(e)
    log(f"== {tag}: completion {c:.1f} dB  J {e['J_top_dB']:.1f} | {match(sc)} | {describe(sc)}"); (HERE/f"s3_td_init{args.tag}.json").write_text(json.dumps(rec, indent=1) + "\n")
base = {"room": TRUE["room"], "objs": [], "feats": copy.deepcopy(TRUE["feats"])}
rec["upper"] = completion(TRUE); rec["room_only"] = completion(base); log(f"upper {rec['upper']:.1f}, room+feats only {rec['room_only']:.1f}, J(true) {dB(J(TRUE,[1,2,3])):.1f}")
# init: discs r = 0.25 at the top n_init peaks (skip any that collide)
sc = copy.deepcopy(base)
for p in peaks[:args.n_init]:
    s2 = copy.deepcopy(sc); s2["objs"].append(["disc", [float(p[0]), float(p[1]), 0.22]])
    if valid(s2): sc = s2
snap("init at TD peaks", sc)
for cyc, idx in enumerate([[fi[500]], [fi[500], fi[700]], [fi[700], fi[1000]], [fi[500], fi[700], fi[1000]]]):
    for i in range(len(sc["objs"])): sc, Jb = nm(sc, i, idx)
    if cyc == 1:
        for i in range(len(sc["objs"])):
            cx, cy, r = sc["objs"][i][1][:3]; s4 = copy.deepcopy(sc); s4["objs"][i] = ["rbox", [cx, cy, r, r]]; s4, J4 = nm(s4, i, idx, 80); g = dB(J(sc, idx)) - dB(J4)
            if g > 1.0: sc = s4; log(f"   obj {i} -> rbox (gain {g:.1f} dB)")
    snap(f"ladder {cyc} @{[int(FR[j]) for j in idx]}", sc)
# backward elimination
changed = True
while changed and sc["objs"]:
    changed = False; J_full = J(sc, [1, 2, 3])
    for i in range(len(sc["objs"])):
        s2 = copy.deepcopy(sc); del s2["objs"][i]
        if dB(J(s2, [1, 2, 3])) - dB(J_full) < args.thr: log(f"   drop object {i} (cost {dB(J(s2,[1,2,3]))-dB(J_full):.1f} dB)"); sc = s2; changed = True; break
snap("after backward elimination", sc); log("S3 DONE")

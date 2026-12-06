# S1 (parametric version): rectangular room (4 wall positions unknown) + unknown number of objects
# (discs / filleted boxes) + unknown number of wall features (bumps / dents), all from M microphones.
#   inner  : closed-form ESM (object-adaptive discretisation, scene.py)
#   outer  : derivative-free (Nelder-Mead) per block, frequency ladder, greedy structure discovery
#   stages : A room walls @100 Hz grid -> re-rank 100/150/200 -> NM -> 300 Hz
#            B objects, greedy @500 (+700) Hz: 2-D grid of disc candidates -> NM -> accept if gain > thr -> rbox upgrade test
#            C features, greedy @500 (+700) Hz: 1-D grid along the perimeter (bump / dent) -> NM -> accept if gain > thr
#            D block-coordinate NM refinement of everything @700/1000 then 500/700/1000
# Run:  python experiments/04_scene_search/S1_unknown_count/run_s1_scene.py --seed 0
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, copy
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from scene import *
from objroom import Observations, solve
from fem_cache import get_fem_room
import method_b_esm as b

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--M", type=int, default=10); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--freqs", type=float, nargs="+", default=[100., 150., 200., 300., 500., 700., 1000.])
ap.add_argument("--thr_obj", type=float, default=1.5, help="dB gain (mean of 500/700) required to accept an object")
ap.add_argument("--thr_feat", type=float, default=1.0); ap.add_argument("--max_obj", type=int, default=4); ap.add_argument("--max_feat", type=int, default=3)
ap.add_argument("--maxfev", type=int, default=60); ap.add_argument("--tag", default=""); ap.add_argument("--skip_final", action="store_true")
args = ap.parse_args()

FREQS = args.freqs; cfgs = scene_cfgs(FREQS, M=args.M); RD = true_room_dict()
fems = [get_fem_room(NAME + "v2", RD, c.k) for c in cfgs]
scene = Scene(TRUE); obs = Observations(scene, TRUE, fems, cfgs, args.M, args.seed, snr_db=args.snr); fwd = SceneCache(scene)
fi = {int(f): i for i, f in enumerate(FREQS)}; LOW = [fi[100], fi[150], fi[200]]; MID = [fi[500], fi[700]]; TOP = [fi[500], fi[700], fi[1000]]
t_start = time.time(); n_eval = [0]
def log(msg): print(f"[{time.time()-t_start:6.0f}s] {msg}", flush=True)

# ---------------------------------------------------------------- objective, validity, completion
def valid(sc):
    xl, yb, xr, yt = sc["room"]
    if xr - xl < 2.0 or yt - yb < 2.0: return False
    sx, sy = SRC
    if not (xl + 0.3 < sx < xr - 0.3 and yb + 0.3 < sy < yt - 0.3): return False
    for i, (k, p) in enumerate(sc["objs"]):
        r = p[2] if k == "disc" else max(p[2], p[3]); rin = p[2] if k == "disc" else min(p[2], p[3])
        if rin < 0.08 or r > 0.8: return False
        if not (xl + r + 0.15 < p[0] < xr - r - 0.15 and yb + r + 0.15 < p[1] < yt - r - 0.15): return False
        if np.hypot(p[0] - sx, p[1] - sy) < r + 0.25: return False
        for k2, p2 in sc["objs"][:i]:
            r2 = p2[2] if k2 == "disc" else max(p2[2], p2[3])
            if np.hypot(p[0] - p2[0], p[1] - p2[1]) < r + r2 + 0.15: return False
    for w, (t0, a, W) in sc["feats"]:
        if W < 0.12 or W > 1.0 or abs(a) > 0.25 or abs(a) < 0.005: return False
        lo_, hi_ = (xl, xr) if w in "bt" else (yb, yt)
        if not (lo_ + 0.25 < t0 < hi_ - 0.25): return False
    return True

def J(sc, idx):
    """mean normalised fit residual over frequency indices idx (linear); invalid scenes -> 1.0"""
    if not valid(sc): return 1.0
    n_eval[0] += 1; tot = 0.0
    for i in idx:
        cfg, p = cfgs[i], obs.p_obs[i]; g = fwd.get(sc, cfg); est, _ = solve(g, cfg, obs.mics, p)
        tot += np.sum(np.abs(est(obs.mics) - p)**2)/np.sum(np.abs(p)**2)
    return tot/len(idx)
dB = lambda x: 10*np.log10(max(x, 1e-30))

def completion(sc, idx=None):
    idx = TOP if idx is None else idx; out = []
    for i in idx:
        cfg = cfgs[i]; g = fwd.get(sc, cfg); est, _ = solve(g, cfg, obs.mics, obs.p_obs[i])
        out.append(float(b.nmse_db(est(obs.pin)[obs.mask], obs.p_gt[i][obs.mask])))
    return dict(per_freq=out, mean_dB=float(np.mean(out)))

# ---------------------------------------------------------------- block parametrisation for Nelder-Mead
def get_block(sc, blk):
    kind, i = blk
    return list(sc["room"]) if kind == "room" else list(sc["objs"][i][1]) if kind == "obj" else list(sc["feats"][i][1])
def set_block(sc, blk, x):
    sc = copy.deepcopy(sc); kind, i = blk; x = [float(v) for v in x]
    if kind == "room": sc["room"] = x
    elif kind == "obj": sc["objs"][i][1] = x
    else: sc["feats"][i][1] = x
    return sc
def steps(sc, blk):
    kind, i = blk
    if kind == "room": return [0.05]*4
    if kind == "obj": return [0.05, 0.05, 0.03] if sc["objs"][i][0] == "disc" else [0.05, 0.05, 0.03, 0.03]
    return [0.05, 0.02, 0.05]
def nm(sc, blk, idx, maxfev=None):
    """Nelder-Mead on one block, frequencies idx; returns (scene, J)"""
    maxfev = maxfev or args.maxfev; x0 = np.array(get_block(sc, blk)); st = np.array(steps(sc, blk))
    simplex = np.vstack([x0] + [x0 + st*np.eye(len(x0))[j] for j in range(len(x0))])
    res = minimize(lambda x: J(set_block(sc, blk, x), idx), x0, method="Nelder-Mead", options=dict(maxfev=maxfev, initial_simplex=simplex, xatol=5e-4, fatol=1e-6))
    best = set_block(sc, blk, res.x); Jb = J(best, idx); J0 = J(sc, idx)
    return (best, Jb) if Jb <= J0 else (sc, J0)
def blocks(sc): return [("room", 0)] + [("obj", i) for i in range(len(sc["objs"]))] + [("feat", i) for i in range(len(sc["feats"]))]
def refine_all(sc, idx, maxfev, cycles=1, tag=""):
    for c in range(cycles):
        for blk in blocks(sc):
            sc, Jb = nm(sc, blk, idx, maxfev)
        log(f"  refine{tag} cycle {c}: J {dB(Jb):.1f} dB | {describe(sc)}")
    return sc

# ---------------------------------------------------------------- reference values
record = dict(args=vars(args), true=TRUE, stages=[], evals=0)
def snapshot(tag, sc):
    c = completion(sc); e = dict(tag=tag, scene=copy.deepcopy(sc), completion=c["per_freq"], completion_mean_dB=c["mean_dB"], J_top_dB=dB(J(sc, TOP)), time_s=time.time() - t_start, n_eval=n_eval[0])
    record["stages"].append(e); log(f"== {tag}: completion {c['mean_dB']:.1f} dB (per freq {np.round(c['per_freq'],1).tolist()})  J_top {e['J_top_dB']:.1f} dB | {describe(sc)}")
    (HERE/f"s1_seed{args.seed}{args.tag}.json").write_text(json.dumps(record, indent=1) + "\n"); return e
log(f"S1 seed {args.seed}: M {args.M}, SNR {args.snr}, freqs {FREQS}")
up = completion(TRUE); record["upper"] = up; log(f"upper (true scene) completion {up['mean_dB']:.1f} {np.round(up['per_freq'],1).tolist()}  J_top {dB(J(TRUE, TOP)):.1f}")
room_only = {"room": TRUE["room"], "objs": [], "feats": []}; record["true_room_only"] = completion(room_only)
record["true_room_objs"] = completion({"room": TRUE["room"], "objs": TRUE["objs"], "feats": []})
log(f"true room only {record['true_room_only']['mean_dB']:.1f}, true room+objs (no feats) {record['true_room_objs']['mean_dB']:.1f}")
sc = rough_init(); snapshot("rough init (room only, walls off by 15-40 cm)", sc)

# ---------------------------------------------------------------- stage A: room walls
t0 = time.time(); cand = []; offs = np.arange(-0.45, 0.46, 0.15); r0 = sc["room"]
for d0 in offs:
    for d1 in offs:
        for d2 in offs:
            for d3 in offs:
                s2 = {"room": [r0[0] + d0, r0[1] + d1, r0[2] + d2, r0[3] + d3], "objs": [], "feats": []}; cand.append((J(s2, [fi[100]]), s2))
cand.sort(key=lambda t: t[0]); log(f"A: 100 Hz grid {len(cand)} pts in {time.time()-t0:.0f}s; best {np.round(cand[0][1]['room'],3).tolist()} J {dB(cand[0][0]):.1f} (true room-only J {dB(J(room_only,[fi[100]])):.1f})")
rer = sorted([(J(s2, LOW), s2) for _, s2 in cand[:30]], key=lambda t: t[0]); log(f"A: re-ranked by 100/150/200: best {np.round(rer[0][1]['room'],3).tolist()} J {dB(rer[0][0]):.1f}")
finals = []
for Jg, s2 in rer[:3]:
    s3, J3 = nm(s2, ("room", 0), LOW); finals.append((J3, s3)); log(f"   candidate {np.round(s2['room'],3).tolist()} -> {np.round(s3['room'],3).tolist()} J {dB(J3):.1f}")
finals.sort(key=lambda t: t[0]); sc = finals[0][1]
sc, _ = nm(sc, ("room", 0), [fi[300]]); sc, _ = nm(sc, ("room", 0), [fi[200], fi[300]])
snapshot("A: room from 100-300 Hz", sc)

# ---------------------------------------------------------------- stage B: objects (greedy, each candidate evaluated WITH a re-optimised room)
# Lesson (first run): with the walls still 5-8 cm off, the 500 Hz residual is dominated by the wall mismatch and a
# phantom object near the microphones fits it better than the true objects -> every candidate must be allowed to
# re-fit the room, and the acceptance baseline must be the room-only model re-fitted at the same frequencies.
def obj_grid(sc, idx, n_pick=8, sep=0.7):
    xl, yb, xr, yt = sc["room"]; cand = []
    for cx in np.arange(xl + 0.45, xr - 0.44, 0.30):
        for cy in np.arange(yb + 0.45, yt - 0.44, 0.30):
            s2 = copy.deepcopy(sc); s2["objs"].append(["disc", [float(cx), float(cy), 0.25]]); cand.append((J(s2, idx), s2))
    cand.sort(key=lambda t: t[0]); picks, used = [], []
    for v, s2 in cand:
        c = s2["objs"][-1][1][:2]
        if all(np.hypot(c[0] - u[0], c[1] - u[1]) > sep for u in used): picks.append(s2); used.append(c)
        if len(picks) >= n_pick: break
    return picks
def fit_with_room(s2, i):
    """object i: NM @500 -> room NM @500 -> object NM @500/700 -> room NM @500/700"""
    s3, _ = nm(s2, ("obj", i), [fi[500]]); s3, _ = nm(s3, ("room", 0), [fi[500]], 40)
    s3, _ = nm(s3, ("obj", i), MID); s3, J3 = nm(s3, ("room", 0), MID, 40); return s3, J3
for it in range(args.max_obj):
    sc, J_before = nm(sc, ("room", 0), MID, 40)                       # fair baseline: room re-fitted without the new object
    t0 = time.time(); picks = obj_grid(sc, [fi[500]]); finals = []
    for s2 in picks:
        i = len(s2["objs"]) - 1; s3, J3 = fit_with_room(s2, i); finals.append((J3, s3))
        log(f"   B{it}: candidate {np.round(s2['objs'][-1][1],2).tolist()} -> {np.round(s3['objs'][-1][1],3).tolist()} room {np.round(s3['room'],3).tolist()} J_mid {dB(J3):.1f}")
    finals.sort(key=lambda t: t[0]); J3, s3 = finals[0]; gain = dB(J_before) - dB(J3)
    log(f"B{it}: {time.time()-t0:.0f}s, baseline J_mid {dB(J_before):.1f}, best gain {gain:.1f} dB (threshold {args.thr_obj})")
    if gain < args.thr_obj: log(f"B{it}: no further object accepted"); break
    i = len(s3["objs"]) - 1; cx, cy, r = s3["objs"][i][1]; s4 = copy.deepcopy(s3); s4["objs"][i] = ["rbox", [cx, cy, r, r]]
    s4, J4 = nm(s4, ("obj", i), MID, maxfev=80); up_gain = dB(J3) - dB(J4)
    log(f"   B{it}: rbox upgrade {np.round(s4['objs'][i][1],3).tolist()} J_mid {dB(J4):.1f} (gain over disc {up_gain:.1f} dB)")
    if up_gain > 1.0: s3 = s4
    sc = refine_all(s3, MID, 30, tag=f" B{it}"); snapshot(f"B{it}: +1 object ({sc['objs'][-1][0]})", sc)
# backward elimination: drop any object whose removal (after re-fitting the room) costs less than the threshold
changed = True
while changed and sc["objs"]:
    changed = False; J_full = J(sc, MID)
    for i in range(len(sc["objs"])):
        s2 = copy.deepcopy(sc); del s2["objs"][i]; s2, J2 = nm(s2, ("room", 0), MID, 40)
        if dB(J2) - dB(J_full) < args.thr_obj:
            log(f"B: object {i} {sc['objs'][i][0]} {np.round(sc['objs'][i][1],3).tolist()} removed (cost {dB(J2)-dB(J_full):.1f} dB)"); sc = s2; changed = True; break
if record["stages"][-1]["scene"] != sc: snapshot("B: after backward elimination", sc)

# ---------------------------------------------------------------- stage C: wall features (greedy)
def feat_grid(sc, idx):
    xl, yb, xr, yt = sc["room"]; cand = []
    for w in "brtl":
        lo_, hi_ = (xl, xr) if w in "bt" else (yb, yt)
        for t0 in np.arange(lo_ + 0.35, hi_ - 0.34, 0.15):
            for a in (0.05, -0.05):
                s2 = copy.deepcopy(sc); s2["feats"].append([w, [float(t0), a, 0.30]]); cand.append((J(s2, idx), s2))
    cand.sort(key=lambda t: t[0]); picks, used = [], []
    for v, s2 in cand:
        w, (t0, a, W) = s2["feats"][-1]
        if all(not (w == u[0] and abs(t0 - u[1]) < 0.5) for u in used): picks.append(s2); used.append((w, t0))
        if len(picks) >= 3: break
    return picks
for it in range(args.max_feat):
    sc, J_before = nm(sc, ("room", 0), MID, 40); t0 = time.time(); picks = feat_grid(sc, [fi[500]]); finals = []
    for s2 in picks:
        i = len(s2["feats"]) - 1; s3, _ = nm(s2, ("feat", i), [fi[500]]); s3, J3 = nm(s3, ("feat", i), MID); finals.append((J3, s3))
        log(f"   C{it}: candidate {s2['feats'][-1][0]} {np.round(s2['feats'][-1][1],2).tolist()} -> {np.round(s3['feats'][-1][1],3).tolist()} J_mid {dB(J3):.1f}")
    finals.sort(key=lambda t: t[0]); J3, s3 = finals[0]; gain = dB(J_before) - dB(J3)
    log(f"C{it}: grid {time.time()-t0:.0f}s, best gain {gain:.1f} dB (threshold {args.thr_feat})")
    if gain < args.thr_feat: log(f"C{it}: no further feature accepted"); break
    sc = s3; snapshot(f"C{it}: +1 feature ({sc['feats'][-1][0]})", sc)

# ---------------------------------------------------------------- stage D: joint refinement
if not args.skip_final:
    sc = refine_all(sc, [fi[700], fi[1000]], 40, cycles=1, tag=" D1"); snapshot("D1: all blocks @700/1000", sc)
    sc = refine_all(sc, TOP, 30, cycles=1, tag=" D2"); snapshot("D2: all blocks @500/700/1000", sc)
record["evals"] = n_eval[0]; record["final"] = sc
(HERE/f"s1_seed{args.seed}{args.tag}.json").write_text(json.dumps(record, indent=1) + "\n"); log(f"S1 DONE ({n_eval[0]} objective evaluations)")

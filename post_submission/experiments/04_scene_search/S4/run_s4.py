# S4: three improvements over S3 (room + wall features known, 8 sources x 10 mics):
#   (a) candidates = CENTROIDS of the positive regions of the summed topological-derivative map (not its peaks)
#   (b) LOCAL GRID (+-40 cm, 10 cm, two radii) around every candidate with a single-object model, then NM
#   (c) evaluation by PER-OBJECT hit rate (centre < 10 cm and size < 5 cm) at every stage, completion reported alongside
# Run: python experiments/04_scene_search/S4/run_s4.py
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, copy
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy import ndimage
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from scene import *; from td_map import td_indicator, interior_grid, peaks
from objroom import Observations, solve
from fem_cache import get_fem_room
import method_b_esm as b
ap = argparse.ArgumentParser(); ap.add_argument("--n_src", type=int, default=8); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--M", type=int, default=10)
ap.add_argument("--n_cand", type=int, default=6); ap.add_argument("--thr", type=float, default=1.5); ap.add_argument("--tag", default=""); ap.add_argument("--cand", default="centroid", choices=["centroid", "peak"])
args = ap.parse_args()
SRCS = [(1.1, 1.4), (4.3, 3.3), (2.4, 1.9), (0.8, 3.2), (4.4, 0.6), (0.7, 0.7), (2.6, 3.5), (4.5, 2.0)][:args.n_src]
FR = [300., 500., 700., 1000.]; fi = {int(f): i for i, f in enumerate(FR)}; TD_IDX = [fi[300], fi[500], fi[700]]
t0 = time.time(); log = lambda s: print(f"[{time.time()-t0:5.0f}s] {s}", flush=True); dB = lambda x: 10*np.log10(max(x, 1e-30))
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
base = {"room": list(TRUE["room"]), "objs": [], "feats": copy.deepcopy(TRUE["feats"])}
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
def completion(sc, idx=(1, 2, 3)):
    out = []
    for cfgs, obs, fwd in OBS:
        for i in idx:
            g = fwd.get(sc, cfgs[i]); est, _ = solve(g, cfgs[i], obs.mics, obs.p_obs[i]); out.append(float(b.nmse_db(est(obs.pin)[obs.mask], obs.p_gt[i][obs.mask])))
    return float(np.mean(out))
def nm(sc, i, idx, maxfev=40):
    x0 = np.array(sc["objs"][i][1]); st = np.array([0.04, 0.04, 0.02] if sc["objs"][i][0] == "disc" else [0.04, 0.04, 0.02, 0.02])
    def setx(x): s2 = copy.deepcopy(sc); s2["objs"][i][1] = [float(v) for v in x]; return s2
    res = minimize(lambda x: J(setx(x), idx), x0, method="Nelder-Mead", options=dict(maxfev=maxfev, initial_simplex=np.vstack([x0] + [x0 + st*np.eye(len(x0))[j] for j in range(len(x0))]), xatol=5e-4, fatol=1e-6))
    best = setx(res.x); Jb, J0 = J(best, idx), J(sc, idx); return (best, Jb) if Jb <= J0 else (sc, J0)
def size_of(k, p): return p[2] if k == "disc" else (p[2] + p[3])/2
def match(sc):
    out = []
    for k, p in TRUE["objs"]:
        cands = [(np.hypot(p2[0] - p[0], p2[1] - p[1]), size_of(k2, p2) - size_of(k, p), k2) for k2, p2 in sc["objs"]]
        d, ds, k2 = min(cands, default=(9.0, 0.0, "-")); out.append(dict(true=[k, p], center_mm=1e3*d, size_mm=1e3*ds, kind=k2, hit=bool(d < 0.10 and abs(ds) < 0.05)))
    return out
rec = dict(args=vars(args), stages=[]); rec["upper"] = completion(TRUE); rec["room_only"] = completion(base)
def snap(tag, sc):
    m = match(sc); c = completion(sc); e = dict(tag=tag, scene=copy.deepcopy(sc), match=m, hits=sum(x["hit"] for x in m), n_obj=len(sc["objs"]), completion_mean_dB=c, J_top_dB=dB(J(sc, [1, 2, 3])), t=time.time() - t0); rec["stages"].append(e)
    log(f"== {tag}: hits {e['hits']}/3, objects {len(sc['objs'])}, completion {c:.1f} dB, J {e['J_top_dB']:.1f} | " + "; ".join(f"{x['true'][0]}: {x['center_mm']:.0f} mm / {x['size_mm']:+.0f} mm ({x['kind']})" for x in m))
    (HERE/f"s4{args.tag}.json").write_text(json.dumps(rec, indent=1) + "\n")
log(f"S4: {len(SRCS)} sources, M {args.M}; upper {rec['upper']:.1f}, room+feats only {rec['room_only']:.1f}")
# ---- (a) TD map and candidates
pts, shape, xs, ys = interior_grid(TRUE, h=0.05); total = np.zeros(len(pts))
for cfgs, obs, fwd in OBS:
    _, Isum = td_indicator(base, cfgs, obs, fwd, pts, idx=TD_IDX); total += Isum
np.savez(HERE/f"s4_tdmap{args.tag}.npz", total=total, pts=pts, shape=shape, xs=xs, ys=ys); log("TD map done")
Imap = total.reshape(shape); pos = Imap > 0.35*Imap.max(); lab, n = ndimage.label(pos)
comps = []
for c in range(1, n + 1):
    m = lab == c; w = np.where(m, Imap, 0.0); mass = w.sum()
    if m.sum() < 4: continue
    cy, cx = ndimage.center_of_mass(w); comps.append((float(mass), float(np.interp(cx, np.arange(len(xs)), xs)), float(np.interp(cy, np.arange(len(ys)), ys)), int(m.sum())))
comps.sort(reverse=True); pk = peaks(total, pts, shape, n_max=args.n_cand)
log("peaks:     " + str([(np.round(p, 2).tolist(), round(float(v), 2)) for p, v in pk]))
log("centroids: " + str([(round(x, 2), round(y, 2), round(ms, 1), npx) for ms, x, y, npx in comps[:args.n_cand]]))
cands = [np.array([x, y]) for ms, x, y, npx in comps[:args.n_cand]] if args.cand == "centroid" else [p for p, v in pk]
rec["candidates"] = [c.tolist() for c in cands]
# ---- (b) local grid + NM per candidate, single-object model
J0 = J(base, [fi[500]]); found = []
for ci, c in enumerate(cands):
    best = (J0, None)
    for dx in np.arange(-0.4, 0.41, 0.1):
        for dy in np.arange(-0.4, 0.41, 0.1):
            for r in (0.2, 0.3):
                s2 = copy.deepcopy(base); s2["objs"].append(["disc", [float(c[0] + dx), float(c[1] + dy), r]]); v = J(s2, [fi[500]])
                if v < best[0]: best = (v, s2)
    if best[1] is None: log(f"cand {ci} {np.round(c,2).tolist()}: no improvement"); continue
    s3, J3 = nm(best[1], 0, [fi[500]], 40); s3, J3 = nm(s3, 0, [fi[500], fi[700]], 40); gain = dB(J0) - dB(J3)
    o = s3["objs"][0][1]; found.append((gain, s3["objs"][0]))
    log(f"cand {ci} {np.round(c,2).tolist()}: grid best {np.round(best[1]['objs'][0][1],2).tolist()} -> NM {np.round(o,3).tolist()}  gain {gain:.1f} dB")
found.sort(key=lambda t: -t[0])
# ---- assemble in order of gain, then joint refinement
sc = copy.deepcopy(base)
for gain, ob in found:
    s2 = copy.deepcopy(sc); s2["objs"].append(copy.deepcopy(ob))
    if valid(s2) and gain > 0.5: sc = s2
snap("assembled from local grids", sc)
for cyc, idx in enumerate([[fi[500], fi[700]], [fi[500], fi[700], fi[1000]]]):
    for i in range(len(sc["objs"])): sc, _ = nm(sc, i, idx, 40)
    if cyc == 0:
        for i in range(len(sc["objs"])):
            cx, cy, r = sc["objs"][i][1][:3]; s4 = copy.deepcopy(sc); s4["objs"][i] = ["rbox", [cx, cy, r, r]]; s4, J4 = nm(s4, i, idx, 60); g = dB(J(sc, idx)) - dB(J4)
            if g > 1.0: sc = s4; log(f"   obj {i} -> rbox (gain {g:.1f} dB)")
    snap(f"joint NM @{[int(FR[j]) for j in idx]}", sc)
changed = True
while changed and sc["objs"]:
    changed = False; J_full = J(sc, [1, 2, 3])
    for i in range(len(sc["objs"])):
        s2 = copy.deepcopy(sc); del s2["objs"][i]; cost = dB(J(s2, [1, 2, 3])) - dB(J_full)
        if cost < args.thr: log(f"   drop object {i} {np.round(sc['objs'][i][1],2).tolist()} (cost {cost:.1f} dB)"); sc = s2; changed = True; break
snap("after backward elimination", sc); rec["final"] = sc; (HERE/f"s4{args.tag}.json").write_text(json.dumps(rec, indent=1) + "\n"); log("S4 DONE")

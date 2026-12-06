# S6: ITERATED topological derivative with the STAY rule (room + wall features known, 8 sources x 10 mics).
#   Same loop as S5, but a candidate is accepted only if its local optimum stays within `stay` of the map centroid
#   (true objects moved 2-10 cm in S5, phantoms 40-57 cm); gain is only a gate.  All staying candidates of one
#   iteration are accepted together; the loop stops when none stays.  No elimination stage.
# Run: python experiments/04_scene_search/S6/run_s6.py
# ---- (S5 header follows)
# S5: ITERATED topological derivative (room + wall features known, 8 sources x 10 mics).
#   loop: TD map computed with the CURRENT scene (confirmed objects modelled, so their contribution is gone from the
#   residual) -> centroids of positive regions -> local grid (+-40 cm, 10 cm, r 20/30) + NM per candidate with the
#   current scene as background -> add the best candidate if its gain > thr_add -> short joint NM -> repeat.
#   Final: map-based elimination (remove object i, recompute the map; keep it only if the map re-lights at its place),
#   then joint NM at 500/700/1000.  Per-object hits recorded at every iteration.
# Run: python experiments/04_scene_search/S5/run_s5.py
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, copy
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy import ndimage
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from scene import *; from td_map import td_indicator, interior_grid
from objroom import Observations, solve
from fem_cache import get_fem_room
import method_b_esm as b
ap = argparse.ArgumentParser(); ap.add_argument("--n_src", type=int, default=8); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--M", type=int, default=10)
ap.add_argument("--n_cand", type=int, default=3); ap.add_argument("--max_obj", type=int, default=5); ap.add_argument("--thr_add", type=float, default=1.0)
ap.add_argument("--relight", type=float, default=0.5); ap.add_argument("--tag", default="")
ap.add_argument("--stay", type=float, default=0.15); ap.add_argument("--bootstrap", action="store_true", help="iteration 0 only: if nothing stays, accept the candidate with the SMALLEST move (gain >= gate)"); ap.add_argument("--prov", type=float, default=0.0, help="radius of PROVISIONAL discs placed at the other centroids as background during each local search (0 = off)"); ap.add_argument("--resume", action="store_true", help="continue from s5{tag}.json: scene = last snapshot, iterations already done are skipped")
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
rec = dict(args=vars(args), stages=[], iters=[]); rec["upper"] = completion(TRUE); rec["room_only"] = completion(base)
it_start = 0
if args.resume:
    rec = json.loads((HERE/f"s6{args.tag}.json").read_text()); rec["resumed_at"] = time.strftime("%Y-%m-%d %H:%M")
    done = [e for e in rec["iters"] if "added_all" in e or e.get("stop")]; it_start = len(done); rec["iters"] = done
def save(): (HERE/f"s6{args.tag}.json").write_text(json.dumps(rec, indent=1) + "\n")
def snap(tag, sc):
    m = match(sc); c = completion(sc); e = dict(tag=tag, scene=copy.deepcopy(sc), match=m, hits=sum(x["hit"] for x in m), n_obj=len(sc["objs"]), completion_mean_dB=c, J_top_dB=dB(J(sc, [1, 2, 3])), t=time.time() - t0); rec["stages"].append(e)
    log(f"== {tag}: hits {e['hits']}/3, objects {len(sc['objs'])}, completion {c:.1f} dB, J {e['J_top_dB']:.1f} | " + "; ".join(f"{x['true'][0]}: {x['center_mm']:.0f} mm / {x['size_mm']:+.0f} mm ({x['kind']})" for x in m)); save()
pts, shape, xs, ys = interior_grid(TRUE, h=0.05)
def td_map(sc, name):
    total = np.zeros(len(pts))
    for cfgs, obs, fwd in OBS:
        _, Isum = td_indicator(sc, cfgs, obs, fwd, pts, idx=TD_IDX); total += Isum
    np.savez(HERE/f"s6_tdmap{args.tag}_{name}.npz", total=total, pts=pts, shape=shape, xs=xs, ys=ys, scene=json.dumps(sc)); return total
def centroids(total, n):
    Imap = total.reshape(shape); pos = Imap > 0.35*Imap.max(); lab, nl = ndimage.label(pos); comps = []
    for c in range(1, nl + 1):
        m = lab == c; w = np.where(m, Imap, 0.0)
        if m.sum() < 4: continue
        cy, cx = ndimage.center_of_mass(w); comps.append((float(w.sum()), float(np.interp(cx, np.arange(len(xs)), xs)), float(np.interp(cy, np.arange(len(ys)), ys)), int(m.sum())))
    comps.sort(reverse=True); return comps[:n]
def local_search(sc, c):
    """best single added disc around candidate c with the current scene as background; returns (gain_dB, obj) or None"""
    J0 = J(sc, [fi[500]]); best = (J0, None)
    for dx in np.arange(-0.4, 0.41, 0.1):
        for dy in np.arange(-0.4, 0.41, 0.1):
            for r in (0.2, 0.3):
                s2 = copy.deepcopy(sc); s2["objs"].append(["disc", [float(c[0] + dx), float(c[1] + dy), r]]); v = J(s2, [fi[500]])
                if v < best[0]: best = (v, s2)
    if best[1] is None: return None
    i = len(sc["objs"]); s3, _ = nm(best[1], i, [fi[500]], 40); s3, J3 = nm(s3, i, [fi[500], fi[700]], 40)
    return dB(J(sc, [fi[500], fi[700]])) - dB(J3), s3["objs"][i], best[1]["objs"][i][1]
log(f"S6 (stay {args.stay} m, gate {args.thr_add} dB, provisional r {args.prov}): {len(SRCS)} sources, M {args.M}; upper {rec['upper']:.1f}, room+feats only {rec['room_only']:.1f}")
sc = copy.deepcopy(base if not args.resume else rec["stages"][-1]["scene"])
if args.resume: log(f"resumed: {len(sc['objs'])} object(s) from stage '{rec['stages'][-1]['tag']}', continuing at iter {it_start}")
for it in range(it_start, args.max_obj):
    if len(sc["objs"]) >= args.max_obj: log(f"   stop: {len(sc['objs'])} objects reached"); break
    total = td_map(sc, f"it{it}"); cs = centroids(total, args.n_cand)
    log(f"-- iter {it}: TD map with {len(sc['objs'])} object(s) modelled, max {total.max():.2f}; centroids " + str([(round(x, 2), round(y, 2), round(ms, 1)) for ms, x, y, npx in cs]))
    ent = dict(it=it, n_obj_before=len(sc["objs"]), map_max=float(total.max()), centroids=[[x, y, ms] for ms, x, y, npx in cs], cands=[])
    results = []
    for ci, (ms, x, y, npx) in enumerate(cs):
        bg = copy.deepcopy(sc)
        if args.prov > 0:
            for cj, (ms2, x2, y2, npx2) in enumerate(cs):
                if cj == ci: continue
                b2 = copy.deepcopy(bg); b2["objs"].append(["disc", [x2, y2, args.prov]])
                if valid(b2): bg = b2
            log(f"   cand {ci}: background = scene + {len(bg['objs']) - len(sc['objs'])} provisional disc(s) at the other centroids")
        r = local_search(bg, (x, y))
        if r is None: log(f"   cand {ci} ({x:.2f}, {y:.2f}): no improvement"); ent["cands"].append(dict(c=[x, y], gain=None)); continue
        gain, ob, g0 = r; results.append((gain, ob)); ent["cands"].append(dict(c=[x, y], grid=g0, nm=ob, gain=gain))
        log(f"   cand {ci} ({x:.2f}, {y:.2f}): grid {np.round(g0, 2).tolist()} -> NM {np.round(ob[1], 3).tolist()}  gain {gain:.1f} dB")
    rec["iters"].append(ent); save()
    stay = [(g, ob, np.hypot(ob[1][0] - c["c"][0], ob[1][1] - c["c"][1])) for (g, ob), c in zip(results, [c for c in ent["cands"] if c.get("gain") is not None])]
    acc = [(g, ob, d) for g, ob, d in stay if d <= args.stay and g >= args.thr_add]
    log("   moves from centroid: " + ", ".join(f"{100*d:.0f} cm (gain {g:.1f})" for g, ob, d in stay) + f" -> {len(acc)} accepted")
    if not acc and args.bootstrap and it == 0 and len(sc["objs"]) == 0:
        ok = [t for t in stay if t[0] >= args.thr_add]
        if ok: acc = [min(ok, key=lambda t: t[2])]; log(f"   bootstrap: accept the smallest move {100*acc[0][2]:.0f} cm (gain {acc[0][0]:.1f})"); ent["bootstrap"] = True
    if not acc: log("   stop: no candidate stays within the centroid"); ent["stop"] = True; save(); break
    idx = [fi[500], fi[700]]; added = []
    for g, ob, d in sorted(acc, key=lambda t: t[2]):
        s2 = copy.deepcopy(sc); s2["objs"].append(copy.deepcopy(ob))
        if not valid(s2): log(f"   skip {np.round(ob[1], 2).tolist()} (overlaps an accepted object)"); continue
        sc = s2; i = len(sc["objs"]) - 1
        cx, cy, r = ob[1][:3]; s4 = copy.deepcopy(sc); s4["objs"][i] = ["rbox", [cx, cy, r, r]]; s4, J4 = nm(s4, i, idx, 60); gg = dB(J(sc, idx)) - dB(J4)
        if gg > 1.0: sc = s4; log(f"   new object -> rbox (gain {gg:.1f} dB)")
        added.append(copy.deepcopy(sc["objs"][i]))
    for j in range(len(sc["objs"])): sc, _ = nm(sc, j, idx, 25)
    ent["added"] = added[0] if len(added) == 1 else added; ent["added_all"] = added; snap(f"iter {it}: added {len(added)} object(s) + joint NM", sc)
idx = [fi[500], fi[700], fi[1000]]
for j in range(len(sc["objs"])): sc, _ = nm(sc, j, idx, 40)
snap("final joint NM @[500, 700, 1000]", sc); rec["final"] = sc; save(); log("S6 DONE")

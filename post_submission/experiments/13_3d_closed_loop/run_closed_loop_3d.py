# 3-D end-to-end evaluation: identify the room from the microphones (09 shoebox, 11 L-room), reconstruct the field at unobserved points with
# the identified model, and predict that accuracy from the error of the identified walls and admittances.
# 3-D counterpart of 07_closed_loop (C1 rectangle, C2 L-room, C4 breakdown).  No identification is run here: the identified models are read
# from the result files of 09 / 11.  For every frequency and model one QR of the boundary block is computed for all 200 microphone
# candidates (as 10_3d_tolerance/run_tolerance_3d.py), so every microphone set is an M x M solve.
# Models:
#   exact                 true walls and admittances (floor)
#   shift<eps>_p<j>       every wall moved by eps (three fixed outward / inward sign patterns), true admittances      -> wall law per M
#   dbeta<d>_d<j>         true walls, every admittance moved by d in a random complex direction (three draws)        -> admittance law per M
#   ident_<run>           identified walls + identified admittances
#   identwalls_<run>      identified walls + true admittances;   identbeta_<run>: true walls + identified admittances
#   start_<run>           start point of the identification
# Microphone sets: M of the 200 candidates with the rule of the identification scripts (rng seeded by 1000 seed + M), so set (M, seed) is the
# set of identification run (M, seed).  At the identification frequencies the noisy data are those used in the identification (same rng
# stream); at the other frequencies (box: 150, 250, 400 Hz) new noise is drawn.  Weight of the boundary condition: leave-one-out.
#   python run_closed_loop_3d.py --room box --device cuda      python run_closed_loop_3d.py --room l --device cuda
import sys, json, time, math, argparse, re
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--room", default="box", choices=["box", "l"]); ap.add_argument("--device", default="cpu")
ap.add_argument("--box_dir", default=str(HERE.parent/"09_3d_shoebox")); ap.add_argument("--l_dir", default=str(HERE.parent/"11_3d_lroom")); ap.add_argument("--freqs", default="")
ap.add_argument("--ident_freqs", default="100,200,300,500"); ap.add_argument("--eps_mm", default="2,5,10,20,30,50,100,200,300"); ap.add_argument("--dbeta", default="0.01,0.02,0.03,0.05,0.1")
ap.add_argument("--M", default="5,10,20,40"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--dens", default="6:8:0.2")
ap.add_argument("--wedge", default="4,1.5"); ap.add_argument("--reg", type=float, default=1e-10); ap.add_argument("--margin", type=float, default=0.5); ap.add_argument("--tag", default=""); ap.add_argument("--ident_glob", default="", help="file pattern of the identification results to evaluate (default: the runs of 09 / 11 with boundary weight 1)")
args = ap.parse_args(); dev = torch.device(args.device); t00 = time.time(); BOX = args.room == "box"; DATA = Path(args.box_dir if BOX else args.l_dir).expanduser()
sys.path.insert(0, str(Path(args.box_dir).expanduser())); sys.path.insert(0, str(DATA))
import esm3d as E
if not BOX: import esm3d_l as EL
def log(s): print(f"[{time.time() - t00:6.0f}s] {s}", flush=True)
FREQS = [float(x) for x in (args.freqs or ("100,150,200,250,300,400,500" if BOX else "100,200,300,500")).split(",")]; IDF = [float(x) for x in args.ident_freqs.split(",")]
MS = [int(x) for x in args.M.split(",")]; ns_, nc_, fd_ = [float(x) for x in args.dens.split(":")]; W_CAND = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
WEDGE = (int(args.wedge.split(",")[0]), float(args.wedge.split(",")[1]))
if BOX:   # theta = (x0, y0, z0, x1, y1, z1); patterns as in 10_3d_tolerance (given there in the wall order x0, x1, y0, y1, z0, z1)
    OUT = np.array([-1, -1, -1, +1, +1, +1.0]); PATTERNS = [(+1, -1, +1, +1, -1, -1), (-1, +1, +1, -1, -1, +1), (+1, -1, -1, -1, +1, -1)]; pat_f, pat_r = "fem_box_f{:.0f}_h*.npz", r"fem_box_f\d+_h[\d.]+"; glob_id = "ident_box3d_M*_s*_f500.json"
else:     # theta = (x0, y0, x1, y1, cx, cy, z0, z1); the notch walls x = cx (y > cy) and y = cy (x > cx) move outward when cx, cy grow
    OUT = np.array([-1, -1, +1, +1, +1, +1, -1, +1.0]); PATTERNS = [(+1, +1, -1, -1, +1, -1, +1, -1), (-1, -1, +1, -1, -1, +1, +1, +1), (+1, -1, -1, +1, -1, -1, -1, +1)]; pat_f, pat_r = "fem_l_f{:.0f}_h*.npz", r"fem_l_f\d+_h[\d.]+"; glob_id = "ident_l3d_M*_s*_w4.json"
def fem_file(f): return min([q for q in DATA.glob(pat_f.format(f)) if re.fullmatch(pat_r, q.stem)], key=lambda q: float(q.stem.split("_h")[1]))
D = {f: np.load(fem_file(f)) for f in sorted(set(FREQS) | set(IDF))}; d0 = D[IDF[0]]
TH_TRUE = np.array([0, 0, 0, *d0["L"]], float) if BOX else d0["theta"].astype(float); B_TRUE = np.stack([d0["beta"].real, d0["beta"].imag], 1); NB = len(B_TRUE)
src = torch.tensor(d0["src"][None], dtype=E.RD, device=dev); mic_np = d0["mics"]; mic_all = torch.tensor(mic_np, dtype=E.RD, device=dev); ev_np = d0["ev"]; ev = torch.tensor(ev_np, dtype=E.RD, device=dev)
inner_t = torch.tensor(np.minimum(ev_np, d0["L"] - ev_np).min(1) >= args.margin - 1e-9, device=dev) if BOX else EL.inside(ev, TH_TRUE, args.margin)

# microphone sets and data: the identification's own stream (index draw, then the noise of the identification frequencies in ascending order)
OBS = {}
for M in MS:
    for seed in range(args.seeds):
        rng = np.random.default_rng(1000*seed + M); idx = rng.choice(len(mic_np), M, replace=False); Y = {}
        for f in sorted(IDF):
            p = D[f]["p_mic"][idx]; s = np.sqrt(np.mean(np.abs(p)**2))*10**(-args.snr/20); Y[f] = p + s/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M))
        for f in FREQS:
            if f in Y: continue
            p = D[f]["p_mic"][idx]; s = np.sqrt(np.mean(np.abs(p)**2))*10**(-args.snr/20); r2 = np.random.default_rng(7000 + 1000*seed + M + int(f)); Y[f] = p + s/np.sqrt(2)*(r2.standard_normal(M) + 1j*r2.standard_normal(M))
        OBS[(M, seed)] = (idx, Y)
RUNS = []
for fn in sorted(DATA.glob(args.ident_glob or glob_id)):
    r = json.loads(fn.read_text()); M, seed = r["args"]["M"], r["args"]["seed"]; th, b = np.array(r["theta"]), np.array(r["betas"]); db = np.hypot(*(b - B_TRUE).T)
    ok = (M, seed) in OBS and np.allclose(mic_np[OBS[(M, seed)][0]], np.array(r["mics"]))
    RUNS.append(dict(run=f"M{M}s{seed}", M=M, seed=seed, file=fn.name, theta=th.tolist(), betas=b.tolist(), theta0=r["theta0"], wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))),
                     wall_max_mm=float(1e3*np.abs(th - TH_TRUE).max()), dbeta_rms=float(np.sqrt(np.mean(db**2))), dbeta_max=float(db.max()), mics_match=bool(ok), recon_file=r["recon_dB"]["est"].get("inner") if isinstance(r["recon_dB"]["est"], dict) else r["recon_dB"]["est"], freqs_file=r["freqs"]))
    log(f"run {RUNS[-1]['run']:7s} {fn.name}: walls rms {RUNS[-1]['wall_rms_mm']:.1f} mm (max {RUNS[-1]['wall_max_mm']:.1f}), |dbeta| rms {RUNS[-1]['dbeta_rms']:.3f} max {RUNS[-1]['dbeta_max']:.3f}, microphones reproduced: {ok}")


def models():
    """list of (name, kind, param, variant, run, theta, betas)"""
    out = [("exact", "exact", 0.0, 0, "", TH_TRUE, B_TRUE)]
    for e in [float(x)*1e-3 for x in args.eps_mm.split(",")]:
        for j, pat in enumerate(PATTERNS): out.append((f"shift{1e3*e:g}mm_p{j}", "shift", e, j, "", TH_TRUE + OUT*np.array(pat)*e, B_TRUE))
    for d in [float(x) for x in args.dbeta.split(",")]:
        for j in range(3):
            rng = np.random.default_rng(100 + j); ph = rng.uniform(0, 2*np.pi, NB); b = B_TRUE + d*np.stack([np.cos(ph), np.sin(ph)], 1); b[:, 0] = np.maximum(b[:, 0], 0.0)
            out.append((f"dbeta{d:g}_d{j}", "dbeta", d, j, "", TH_TRUE, b))
    for R in RUNS:
        th, b = np.array(R["theta"]), np.array(R["betas"])
        out += [(f"ident_{R['run']}", "ident", R["wall_rms_mm"]*1e-3, 0, R["run"], th, b), (f"identwalls_{R['run']}", "identwalls", R["wall_rms_mm"]*1e-3, 0, R["run"], th, B_TRUE),
                (f"identbeta_{R['run']}", "identbeta", R["dbeta_rms"], 0, R["run"], TH_TRUE, b), (f"start_{R['run']}", "start", 0.0, 0, R["run"], np.array(R["theta0"]), np.tile([0.03, 0.0], (NB, 1)))]
    return out


def loo_solve(S, y, M):
    Kk = S/M; b = y/math.sqrt(M); I = torch.eye(M, dtype=E.CD, device=S.device); best = (np.inf, None, None)
    for w in W_CAND:
        Ainv = torch.linalg.inv(Kk + w*w*I); a = Ainv @ b; loo = float((a.abs()/torch.real(torch.diagonal(Ainv))).pow(2).mean())
        if loo < best[0]: best = (loo, w, a/math.sqrt(M))
    return best[1], best[2]


rows = []; JF = HERE/f"closed_loop_3d_{args.room}{args.tag}.json"
for f in FREQS:
    d = D[f]; k = complex(d["k"]); lam = E.C0/f; geo = (lam/ns_, lam/nc_, fd_*lam); p_ev = torch.tensor(d["p_ev"], dtype=E.CD, device=dev)
    log(f"==== {f:.0f} Hz ({fem_file(f).name}), lambda {lam:.3f} m, evaluation points {int(inner_t.sum())} (>= {args.margin} m from the walls) / {len(ev_np)}, identification frequency: {f in IDF}")
    for name, kind, param, variant, run, th_np, b_np in models():
        t0 = time.time()
        with torch.no_grad():
            th = torch.tensor(th_np, dtype=E.RD, device=dev); bt = torch.tensor(b_np, dtype=E.RD, device=dev)
            if BOX: A_all, A_bc, Z = E.blocks(th, bt, k, mic_all, src, *geo); F = torch.cat([E.G(ev, Z, k), E.G(ev, src, k)], 1)
            else: A_all, A_bc, (Z, modes) = EL.blocks(th, bt, k, mic_all, src, *geo, edge=None, wedge=WEDGE); F = EL.field_cols(ev, th, k, Z, src, modes)
            Nc, N = A_bc.shape; s_bc = 1.0/(abs(k)*math.sqrt(Nc)); R = torch.linalg.qr(torch.cat([s_bc*A_bc, math.sqrt(args.reg)*torch.eye(N, dtype=E.CD, device=dev)], 0), mode="r").R; del A_bc
            X = torch.linalg.solve_triangular(R.mH, A_all.mH, upper=False); S = X.mH @ X; P = F @ torch.linalg.solve_triangular(R, X, upper=True); del F, R, X
            res = []
            for (M, seed), (idx, Y) in OBS.items():
                it = torch.tensor(idx, device=dev); w, a = loo_solve(S[it][:, it], torch.tensor(Y[f], dtype=E.CD, device=dev), M); pe = P[:, it] @ a
                res.append(dict(f=f, model=name, kind=kind, param=param, variant=variant, run=run, M=M, seed=seed, own=bool(run == f"M{M}s{seed}"), w=w, nmse=E.nmse_db(pe[inner_t], p_ev[inner_t]), nmse_all=E.nmse_db(pe, p_ev)))
            rows += res
        if kind in ("exact", "ident", "start") or variant == 0 and kind == "shift":
            own = [r["nmse"] for r in res if r["own"]]; log(f"  {name:20s} N {N:5d} Nc {Nc:5d} | " + "  ".join(f"M{M} {float(np.median([r['nmse'] for r in res if r['M'] == M])):6.1f}" for M in MS) + (f" | own microphones {own[0]:6.1f}" if own else "") + f"  ({time.time() - t0:.1f} s)")
    JF.write_text(json.dumps(dict(args=vars(args) | dict(box_dir="", l_dir=""), room=args.room, freqs=FREQS, ident_freqs=IDF, theta_true=TH_TRUE.tolist(), beta_true=B_TRUE.tolist(), patterns=PATTERNS, w_cand=W_CAND, runs=RUNS, rows=rows), indent=1) + "\n")
# check of the reproduction of the identification data: the L-room result files hold the same leave-one-out reconstruction
for R in RUNS:
    if R["recon_file"] is None: continue
    mine = {r["f"]: r["nmse"] for r in rows if r["model"] == f"ident_{R['run']}" and r["own"]}; dif = [mine[f] - v for f, v in zip(R["freqs_file"], R["recon_file"]) if f in mine]
    log(f"run {R['run']}: this script minus the value stored by the identification script [dB] {np.round(dif, 2)}" + ("" if not BOX else "  (the box files used a fixed weight 1, differences expected)"))
log("CLOSED LOOP 3D DONE")

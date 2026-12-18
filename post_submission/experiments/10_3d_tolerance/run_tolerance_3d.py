# 3-D geometric tolerance: how accurate must the model walls (and admittances) be for sound-field reconstruction in the 3-D shoebox?
# 3-D counterpart of experiments/05_geometry_tolerance (2-D law: NMSE = 13 + 17 log10(eps / lambda) dB).
# Truth = 3-D FEM of the box 5 x 4 x 3 m with per-face admittance (09_3d_shoebox/fem3d.py).  Model = ESM box with deliberate errors:
#   exact            true walls and admittances (upper bound)
#   shift<eps>       every wall moved by eps (three fixed outward/inward sign patterns), true admittances
#   dbeta<d>         true walls, every admittance moved by d in a random complex direction (three draws)
#   betamean, rigid  true walls, one uniform admittance (mean of the six) / rigid walls
#   ident*           the walls and admittances identified in 09 (four runs), and the two half-true combinations (walls only / beta only)
#   nogeo            no geometry: equivalent sources on a box 0.5 m larger than the room, observation rows only
# Reconstruction: microphones (M of the 200 candidates, SNR 30 dB) + boundary-condition prior; the weight of the boundary condition is
# chosen per solve by leave-one-microphone-out (as in the 2-D experiment).  NMSE of the total field at unobserved grid points.
# One QR per (frequency, model): with R^H R = s_bc^2 A_bc^H A_bc + reg I and u = R c the problem is the ridge regression
#   min |K u - y|^2 / M + w^2 |u|^2,  K = A_obs R^-1,   so every microphone set and weight is an M x M solve (dual form).
#   python run_tolerance_3d.py --device cuda
import sys, json, time, math, argparse
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent/"09_3d_shoebox"):
    if (p/"esm3d.py").exists(): sys.path.insert(0, str(p)); DATA = p; break
import esm3d as E
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--freqs", default="100,150,200,250,300,400,500")
ap.add_argument("--eps_mm", default="2,5,10,20,30,50,100,200,300"); ap.add_argument("--dbeta", default="0.01,0.02,0.03,0.05,0.1")
ap.add_argument("--M", default="10,20,40"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--dens", default="6:8:0.2"); ap.add_argument("--reg", type=float, default=1e-10); ap.add_argument("--margin", type=float, default=0.5)
ap.add_argument("--tag", default="")
args = ap.parse_args(); dev = torch.device(args.device); t00 = time.time()
def log(s): print(f"[{time.time() - t00:6.0f}s] {s}", flush=True)
FREQS = [float(x) for x in args.freqs.split(",")]; MS = [int(x) for x in args.M.split(",")]; ns_, nc_, fd_ = [float(x) for x in args.dens.split(":")]
W_CAND = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
# outward (+1) / inward (-1) displacement of the walls x0, x1, y0, y1, z0, z1: size changes and translations mixed
PATTERNS = [(+1, +1, -1, -1, +1, -1), (-1, -1, +1, -1, +1, +1), (+1, -1, -1, +1, -1, -1)]
OUT = np.array([-1, +1, -1, +1, -1, +1.0]); WALL2TH = [0, 3, 1, 4, 2, 5]          # wall order (x0, x1, y0, y1, z0, z1) -> theta index (x0, y0, z0, x1, y1, z1)


def fem_file(f): return min(DATA.glob(f"fem_box_f{f:.0f}_h*.npz"), key=lambda q: float(q.stem.split("_h")[1]))


def theta_shift(th_true, eps, pat):
    th = th_true.copy()
    for w in range(6): th[WALL2TH[w]] += OUT[w]*pat[w]*eps
    return th


def models(th_true, b_true):
    """list of (name, kind, param, variant, theta, betas (6, 2))"""
    out = [("exact", "exact", 0.0, 0, th_true, b_true)]
    for e in [float(x)*1e-3 for x in args.eps_mm.split(",")]:
        for j, pat in enumerate(PATTERNS): out.append((f"shift{1e3*e:g}mm_p{j}", "shift", e, j, theta_shift(th_true, e, pat), b_true))
    for d in [float(x) for x in args.dbeta.split(",")]:
        for j in range(3):
            rng = np.random.default_rng(100 + j); ph = rng.uniform(0, 2*np.pi, 6); b = b_true + d*np.stack([np.cos(ph), np.sin(ph)], 1); b[:, 0] = np.maximum(b[:, 0], 0.0)
            out.append((f"dbeta{d:g}_d{j}", "dbeta", d, j, th_true, b))
    out.append(("betamean", "betamean", 0.0, 0, th_true, np.tile(b_true.mean(0), (6, 1)))); out.append(("rigid", "rigid", 0.0, 0, th_true, np.zeros((6, 2))))
    for fn in sorted(DATA.glob("ident_box3d_M*_s*_f500.json")):
        r = json.loads(fn.read_text()); tag = f"M{r['args']['M']}s{r['args']['seed']}"; th, b = np.array(r["theta"]), np.array(r["betas"])
        eps = float(np.sqrt(np.mean((th - th_true)**2))); db = float(np.max(np.hypot(*(b - b_true).T)))
        out += [(f"ident_{tag}", "ident", eps, 0, th, b), (f"identwalls_{tag}", "identwalls", eps, 0, th, b_true), (f"identbeta_{tag}", "identbeta", db, 0, th_true, b)]
    return out


def loo_solve(S, P_list, y, M, weights):
    """S = K0 K0^H restricted to the chosen microphones (M, M); dual ridge for every weight, leave-one-out choice.
    -> dict(w, alpha / sqrt(M)) for the LOO weight and for w = 1"""
    Kk = S/M; b = y/math.sqrt(M); I = torch.eye(M, dtype=E.CD, device=S.device); best = (np.inf, None, None); fixed = None
    for w in weights:
        Ainv = torch.linalg.inv(Kk + w*w*I); a = Ainv @ b            # hat matrix H = I - w^2 Ainv: residual b - H b = w^2 a, 1 - H_ii = w^2 Ainv_ii
        loo = float((a.abs()/torch.real(torch.diagonal(Ainv))).pow(2).mean())                # leave-one-out residual r_i / (1 - H_ii)
        if loo < best[0]: best = (loo, w, a/math.sqrt(M))
        if w == 1.0: fixed = a/math.sqrt(M)
    return best[1], best[2], fixed


rows = []; JF = HERE/f"tolerance_3d{args.tag}.json"
for f in FREQS:
    d = np.load(fem_file(f)); k = complex(d["k"]); lam = E.C0/f; geo = (lam/ns_, lam/nc_, fd_*lam); L = d["L"]
    th_true = np.array([0, 0, 0, *L], float); b_true = np.stack([d["beta"].real, d["beta"].imag], 1)
    src = torch.tensor(d["src"][None], dtype=E.RD, device=dev); mic_all = torch.tensor(d["mics"], dtype=E.RD, device=dev); ev_np = d["ev"]
    inner = np.minimum(ev_np, L - ev_np).min(1) >= args.margin - 1e-9; ev = torch.tensor(ev_np, dtype=E.RD, device=dev); inner_t = torch.tensor(inner, device=dev)
    p_ev = torch.tensor(d["p_ev"], dtype=E.CD, device=dev); p_mic = d["p_mic"]
    obs = {}                                                             # same microphone sets as 09 (rng seeded by 1000 seed + M)
    for M in MS:
        for seed in range(args.seeds):
            rng = np.random.default_rng(1000*seed + M); idx = rng.choice(len(p_mic), M, replace=False); p = p_mic[idx]; s = np.sqrt(np.mean(np.abs(p)**2))*10**(-args.snr/20)
            rng2 = np.random.default_rng(7000 + 1000*seed + M + int(f)); y = p + s/np.sqrt(2)*(rng2.standard_normal(M) + 1j*rng2.standard_normal(M))
            obs[(M, seed)] = (torch.tensor(idx, device=dev), torch.tensor(y, dtype=E.CD, device=dev))
    log(f"==== {f:.0f} Hz ({fem_file(f).name}), lambda {lam:.3f} m, evaluation points {int(inner.sum())} (>= {args.margin} m from the walls) / {len(ev_np)}")

    def evaluate(S, P, name, kind, param, variant, weights=W_CAND):
        res = []
        for (M, seed), (idx, y) in obs.items():
            w, a, a1 = loo_solve(S[idx][:, idx], P, y, M, weights); pe = P[:, idx] @ a; pe1 = P[:, idx] @ a1 if a1 is not None else pe
            res.append(dict(f=f, model=name, kind=kind, param=param, variant=variant, M=M, seed=seed, w=w, nmse=E.nmse_db(pe[inner_t], p_ev[inner_t]), nmse_all=E.nmse_db(pe, p_ev),
                            nmse_w1=E.nmse_db(pe1[inner_t], p_ev[inner_t]), nmse_all_w1=E.nmse_db(pe1, p_ev)))
        return res

    for name, kind, param, variant, th_np, b_np in models(th_true, b_true):
        t0 = time.time()
        with torch.no_grad():
            th = torch.tensor(th_np, dtype=E.RD, device=dev); bt = torch.tensor(b_np, dtype=E.RD, device=dev)
            A_all, A_bc, Z = E.blocks(th, bt, k, mic_all, src, *geo); Nc, N = A_bc.shape; s_bc = 1.0/(abs(k)*math.sqrt(Nc))
            R = torch.linalg.qr(torch.cat([s_bc*A_bc, math.sqrt(args.reg)*torch.eye(N, dtype=E.CD, device=dev)], 0), mode="r").R; del A_bc
            X = torch.linalg.solve_triangular(R.mH, A_all.mH, upper=False)                      # R^-H A_all^H  (N, 200);  K0 = X^H
            S = X.mH @ X; F = torch.cat([E.G(ev, Z, k), E.G(ev, src, k)], 1); P = F @ torch.linalg.solve_triangular(R, X, upper=True); del F, R, X
            res = evaluate(S, P, name, kind, param, variant); rows += res
        med = {M: float(np.median([r["nmse"] for r in res if r["M"] == M])) for M in MS}
        log(f"  {name:22s} N {N:5d} Nc {Nc:5d} | " + "  ".join(f"M{M} {med[M]:6.1f}" for M in MS) + f" | w {sorted(set(r['w'] for r in res))}  ({time.time() - t0:.1f} s)")
    # no geometry: equivalent sources on a box 0.5 m larger than the room, no boundary rows, Tikhonov weight by leave-one-out
    with torch.no_grad():
        Z, _, _ = E.face_points(torch.tensor(th_true, dtype=E.RD, device=dev), geo[0], offset=0.5)
        A_all = torch.cat([E.G(mic_all, Z, k), E.G(mic_all, src, k)], 1); S = A_all @ A_all.mH; P = torch.cat([E.G(ev, Z, k), E.G(ev, src, k)], 1) @ A_all.mH
        sc = math.sqrt(float(torch.real(torch.diagonal(S)).mean())); res = evaluate(S, P, "nogeo", "nogeo", 0.0, 0, weights=[sc*x for x in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0)]); rows += res
    log(f"  {'nogeo':22s} N {len(Z) + 1:5d}          | " + "  ".join(f"M{M} {float(np.median([r['nmse'] for r in res if r['M'] == M])):6.1f}" for M in MS))
    JF.write_text(json.dumps(dict(args=vars(args), patterns=PATTERNS, w_cand=W_CAND, rows=rows), indent=1) + "\n")
log("TOLERANCE 3D DONE")

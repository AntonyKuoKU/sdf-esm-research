# An externally measured shape used AS IS versus the shape refined with the microphones, in 3-D (3-D counterpart of
# 06_identification/5-3d_likelihood/run_ext_geom.py).  No identification is run here: the identified models are read from the result
# files of queue_ext_geom.sh.  Box 5 x 4 x 3 m, the microphones and noise of run_ident_box3d.py (rng seeded by 1000 seed + M).
# External shape of trial (M, seed) with error eps: the box whose six walls are off by eps x (0.5 ... 1.0), random sign - exactly the
# start value that run_ident_box3d.py --start_err eps draws for the trial.  Models:
#   asis_guess : external walls, admittance 0.03 on every face (an external measurement gives the geometry, not the admittance)
#   asis_true  : external walls, true admittances (best case of "as is")
#   fix        : external walls, admittances identified from the microphones (--fix_walls 1)
#   ref        : walls and admittances identified, the external shape is only the start value (= the proposed method)
# Reconstruction: estimation mode (coefficients from the M observations + boundary condition), boundary weight chosen by
# leave-one-microphone-out, NMSE on the FEM evaluation grid at least --margin from the walls.
#   python run_ext_geom3d.py --device cuda                 (flat walls)        python run_ext_geom3d.py --device cuda --fem_tag _wob10s0
import argparse, json, math, re, time
from pathlib import Path
import numpy as np, torch
import esm3d as E
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--fem_tag", default=""); ap.add_argument("--M", default="10,40"); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--eps", default="0,0.001,0.003,0.01,0.03,0.1"); ap.add_argument("--freqs", default="100,200,300,500"); ap.add_argument("--ident_freqs", default="100,200,300,500"); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--dens", default="6:8:0.2"); ap.add_argument("--margin", type=float, default=0.5); ap.add_argument("--reg", type=float, default=1e-10); ap.add_argument("--tag", default="")
args = ap.parse_args(); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; t00 = time.time(); FT = args.fem_tag
FREQS = [float(x) for x in args.freqs.split(",")]; IDF = sorted(float(x) for x in args.ident_freqs.split(",")); EPS = [x for x in args.eps.split(",")]; ns_, nc_, fd_ = [float(x) for x in args.dens.split(":")]; W_CAND = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
def log(s): print(f"[{time.time() - t00:6.0f}s] {s}", flush=True)
def fem_file(f):
    c = [q for q in HERE.glob(f"fem_box_f{f:.0f}_h*{FT}.npz") if re.fullmatch(r"fem_box_f\d+_h[\d.]+" + re.escape(FT), q.stem)]
    return min(c, key=lambda q: float(q.stem.split("_h")[1][:len(q.stem.split("_h")[1]) - len(FT)]))
D = {f: np.load(fem_file(f)) for f in IDF}; d0 = D[IDF[0]]; TH_TRUE = np.array([0, 0, 0, *d0["L"]], float); B_TRUE = np.stack([d0["beta"].real, d0["beta"].imag], 1); T = lambda a: torch.tensor(np.asarray(a), dtype=E.RD, device=dev)
src = T(d0["src"][None]); ev_np = d0["ev"]; ev = T(ev_np); inner = torch.tensor(np.minimum(ev_np, d0["L"] - ev_np).min(1) >= args.margin - 1e-9, device=dev)

def fit_loo(A_obs, A_bc, y, k, F):
    """estimation mode, boundary weight by leave-one-microphone-out (as 13_3d_closed_loop) -> field at the output points, chosen weight"""
    M, (Nc, N) = A_obs.shape[0], A_bc.shape; s_bc = 1.0/(abs(k)*math.sqrt(Nc))
    R = torch.linalg.qr(torch.cat([s_bc*A_bc, math.sqrt(args.reg)*torch.eye(N, dtype=E.CD, device=dev)], 0), mode="r").R
    X = torch.linalg.solve_triangular(R.mH, A_obs.mH, upper=False); S = (X.mH @ X)/M; b = y/math.sqrt(M); I = torch.eye(M, dtype=E.CD, device=dev); best = (float("inf"), None, None)
    for w in W_CAND:
        Ainv = torch.linalg.inv(S + w*w*I); a = Ainv @ b; loo = float((a.abs()/torch.real(torch.diagonal(Ainv))).pow(2).mean())
        if loo < best[0]: best = (loo, w, a)
    return F @ (torch.linalg.solve_triangular(R, (X @ best[2])[:, None], upper=True)[:, 0]/math.sqrt(M)), best[1]
def recon(th, be, mics, Y):
    out = dict(inner=[], all=[], w=[])
    with torch.no_grad():
        for f in FREQS:
            k = complex(D[f]["k"]); lam = E.C0/f; A_obs, A_bc, Z = E.blocks(T(th), T(be), k, mics, src, lam/ns_, lam/nc_, fd_*lam); pe = torch.tensor(D[f]["p_ev"], dtype=E.CD, device=dev)
            p, w = fit_loo(A_obs, A_bc, Y[f], k, torch.cat([E.G(ev, Z, k), E.G(ev, src, k)], 1)); out["inner"].append(E.nmse_db(p[inner], pe[inner])); out["all"].append(E.nmse_db(p, pe)); out["w"].append(w)
    return out
def ident(M, seed, kind, eps):
    """result file of queue_ext_geom.sh (None if the run does not exist); the proposed method with eps = 0.1 is the earlier run"""
    f = HERE/(f"ident_box3d_M{M}_s{seed}_f500_w10{FT}.json" if (kind, eps) == ("ref", "0.1") else f"ident_box3d_M{M}_s{seed}_f500_w10{FT}_ext{kind}_e{eps}.json"); return json.loads(f.read_text()) if f.exists() else None

JF = HERE/f"ext_geom3d{FT}{args.tag}.json"; rows = []; BG = np.tile([0.03, 0.0], (6, 1))
for M in [int(x) for x in args.M.split(",")]:
    for seed in range(args.seeds):
        rng = np.random.default_rng(1000*seed + M); idx = rng.choice(len(d0["mics"]), M, replace=False); mics = T(d0["mics"][idx]); Y = {}
        for f in IDF:                                                       # the stream of run_ident_box3d.py: microphones, noise per frequency, start pattern
            p = D[f]["p_mic"][idx]; s = np.sqrt(np.mean(np.abs(p)**2))*10**(-args.snr/20); Y[f] = torch.tensor(p + s/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)), dtype=E.CD, device=dev)
        pat = rng.choice([-1, 1], 6)*rng.uniform(0.5, 1.0, 6); exact = recon(TH_TRUE, B_TRUE, mics, Y)
        for eps in EPS:
            th = TH_TRUE + float(eps)*pat; cases = [("asis_guess", th, BG, None), ("asis_true", th, B_TRUE, None)]
            for kind in ("fix", "ref"):
                r = ident(M, seed, kind, eps)
                if r is None: continue
                assert np.allclose(r["theta0"], th, atol=1e-9) and np.allclose(r["mics"], d0["mics"][idx]), "the result file does not belong to this trial"
                cases.append((kind, np.array(r["theta"]), np.array(r["betas"]), r))
            for name, th_m, be_m, r in cases:
                if float(eps) == 0 and name == "asis_true": rec = exact
                else: rec = recon(th_m, be_m, mics, Y)
                rows.append(dict(M=M, seed=seed, eps=float(eps), model=name, ext_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), wall_rms_mm=float(1e3*np.sqrt(np.mean((th_m - TH_TRUE)**2))),
                                 dbeta_mean=float(np.mean(np.hypot(*(be_m - B_TRUE).T))), dbeta_max=float(np.max(np.hypot(*(be_m - B_TRUE).T))), J_est=r["J_est"] if r else None, nmse=rec["inner"], nmse_all=rec["all"], w=rec["w"]))
            log(f"M {M} seed {seed} eps {1e3*float(eps):5.0f} mm (rms {rows[-1]['ext_rms_mm']:5.1f}): " + " | ".join(f"{q['model']} {np.mean(q['nmse']):6.1f} dB (walls {q['wall_rms_mm']:.1f} mm, dbeta {q['dbeta_mean']:.3f})" for q in rows[-len(cases):]) + f" | exact {np.mean(exact['inner']):6.1f}")
            JF.write_text(json.dumps(dict(args=vars(args), freqs=FREQS, theta_true=TH_TRUE.tolist(), beta_true=B_TRUE.tolist(), rows=rows), indent=1) + "\n")
log("EXT GEOM 3D DONE")

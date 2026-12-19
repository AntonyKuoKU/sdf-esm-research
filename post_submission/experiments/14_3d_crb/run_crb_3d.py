# 3-D Cramer-Rao bounds for the identification experiments 09 (shoebox), 11 (L-room) and 12 (shoebox with a bump on one wall).
# 3-D counterpart of 06_identification/5-5_crb/run_crb.py.
# Observation model (per frequency):  y = s p(psi) + n,  n ~ CN(0, sigma^2 I)
#   p(psi)   field at the microphones for a unit source: ESM boundary-value solve of the model room (no observations)
#   psi      shared real parameters: wall coordinates, (Re, Im) admittance of every face, and for --room bump the four parameters of
#            the bump (centre c1, c2, foot radius W, height a; the wall that carries it is known)
#   s        unknown complex source strength of that frequency (2 real nuisance parameters per frequency)
#   sigma^2  from SNR 30 dB on the mean |p|^2 at the microphones (as in the identification scripts)
# Fisher information F = sum_f (2 / sigma_f^2) Re(H_f^H H_f),  H_f = [dp/dpsi, p, i p];  bound = inverse of F (nuisance marginalised).
# Jacobian dp/dpsi by central finite differences of the boundary-value solve (walls and bump 0.1 mm, admittance 1e-3); the number of
# sample points is fixed by the nominal room size, so the solve is smooth in the parameters.
# Microphone sets: the sets of the identification runs (rng seeded by 1000 seed + M on the 200 candidates).
# Also stored: the parameter covariance propagated to the field at the unobserved evaluation points (>= 0.5 m from the walls),
#   E |dp|^2 / |p|^2 = tr(Re(J_ev^H J_ev) C) / sum |p_ev|^2,  for the full covariance and for its wall / admittance blocks alone.
#   python run_crb_3d.py --room box --device cuda      (--room l,  --room bump)
import sys, json, time, math, argparse, re
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; X = HERE.parent
ap = argparse.ArgumentParser(); ap.add_argument("--room", default="box", choices=["box", "l", "bump"]); ap.add_argument("--device", default="cpu")
ap.add_argument("--box_dir", default=str(X/"09_3d_shoebox")); ap.add_argument("--l_dir", default=str(X/"11_3d_lroom")); ap.add_argument("--bump_dir", default=str(X/"12_3d_bump"))
ap.add_argument("--name", default="f0c2.2-1.4W0.7a+30", help="--room bump: name of the feature (FEM files fem_bump_<name>_f*_h*.npz)")
ap.add_argument("--freqs", default="100,200,300,500"); ap.add_argument("--M", default="5,10,20,40"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--dens", default="6:8:0.2"); ap.add_argument("--cap", default="0.16:0.12:0.2", help="--room bump: upper bounds [m] of source spacing : collocation spacing : delta (as in 12)")
ap.add_argument("--wedge", default="4,1.5"); ap.add_argument("--margin", type=float, default=0.5); ap.add_argument("--h_th", type=float, default=1e-4); ap.add_argument("--h_be", type=float, default=1e-3); ap.add_argument("--tag", default="")
args = ap.parse_args(); dev = torch.device(args.device); t00 = time.time(); ROOM = args.room
def log(s): print(f"[{time.time() - t00:6.0f}s] {s}", flush=True)
BOXD, LD, BD = [Path(p).expanduser() for p in (args.box_dir, args.l_dir, args.bump_dir)]
for p in ([BD] if ROOM == "bump" else []) + ([LD] if ROOM == "l" else []) + [BOXD]: sys.path.insert(0, str(p))
import esm3d as E
if ROOM == "l": import esm3d_l as EL
if ROOM == "bump": import esm3d_res as ER
FREQS = [float(x) for x in args.freqs.split(",")]; MS = [int(x) for x in args.M.split(",")]; ns_, nc_, fd_ = [float(x) for x in args.dens.split(":")]; CAP = [float(x) for x in args.cap.split(":")]
WEDGE = (int(args.wedge.split(",")[0]), float(args.wedge.split(",")[1]))
DATA, pat = {"box": (BOXD, "fem_box_f{:.0f}_h*.npz"), "l": (LD, "fem_l_f{:.0f}_h*.npz"), "bump": (BD, "fem_bump_" + args.name + "_f{:.0f}_h*.npz")}[ROOM]
def fem_file(f): return min([q for q in DATA.glob(pat.format(f)) if re.fullmatch(r".*_h[\d.]+", q.stem)], key=lambda q: float(q.stem.split("_h")[-1]))
D = {f: np.load(fem_file(f)) for f in FREQS}; d0 = D[FREQS[0]]
TH = d0["theta"].astype(float) if ROOM == "l" else np.array([0, 0, 0, *d0["L"]], float); BE = np.stack([d0["beta"].real, d0["beta"].imag], 1); NB = len(BE)
FT = np.array(d0["feats"][0], float) if ROOM == "bump" else None                      # (face, c1, c2, W, a)
WALLS = ["x0", "y0", "x1", "y1", "cx", "cy", "z0", "z1"] if ROOM == "l" else ["x0", "y0", "z0", "x1", "y1", "z1"]
PAR = [(w, "th", i, args.h_th) for i, w in enumerate(WALLS)] + [(f"beta{j}_{'Re' if c == 0 else 'Im'}", "be", (j, c), args.h_be) for j in range(NB) for c in (0, 1)]
if ROOM == "bump": PAR += [(n, "ft", i + 1, args.h_th) for i, n in enumerate(("c1", "c2", "W", "a"))]
NAMES = [p[0] for p in PAR]; P = len(PAR); IW = [i for i, p in enumerate(PAR) if p[1] == "th"]; IB = [i for i, p in enumerate(PAR) if p[1] == "be"]; IF = [i for i, p in enumerate(PAR) if p[1] == "ft"]
src = torch.tensor(d0["src"][None], dtype=E.RD, device=dev); mic_np = d0["mics"]; ev_np = d0["ev"]
inner = EL.inside(torch.tensor(ev_np, dtype=E.RD), TH, args.margin).numpy() if ROOM == "l" else np.minimum(ev_np, d0["L"] - ev_np).min(1) >= args.margin - 1e-9
NM = len(mic_np); pts = torch.tensor(np.concatenate([mic_np, ev_np[inner]]), dtype=E.RD, device=dev)
log(f"room {ROOM}" + (f" ({args.name}, feature {FT.tolist()})" if ROOM == "bump" else "") + f", {P} shared parameters ({len(IW)} walls, {NB} complex admittances" + (", 4 bump parameters" if IF else "") + f"), device {args.device}, "
    f"frequencies {FREQS}, {NM} microphone candidates, {int(inner.sum())} evaluation points, FEM {[fem_file(f).stem.split('_h')[-1] for f in FREQS]}")


def forward(th, be, ft, k, geo):
    """total field of a unit source at pts (microphone candidates, then evaluation points), boundary-value solve"""
    with torch.no_grad():
        t = torch.tensor(th, dtype=E.RD, device=dev); b = torch.tensor(be, dtype=E.RD, device=dev)
        if ROOM == "box": p = E.bvp_field(t, b, k, pts, src, geo)[0]
        elif ROOM == "l": p = EL.bvp_field(t, b, k, pts, src, geo, wedge=WEDGE)[0]
        else: p = ER.bvp_field(t, b, k, pts, src, geo, psi_fn=ER.true_features([tuple(float(v) for v in ft)]))[0]
    return p.cpu().numpy()


def perturbed(i, step):
    th, be, ft = TH.copy(), BE.copy(), (None if FT is None else FT.copy()); _, kind, idx, _ = PAR[i]
    if kind == "th": th[idx] += step
    elif kind == "be": be[idx] += step
    else: ft[idx] += step
    return th, be, ft


nmse = lambda a, b: float(10*np.log10(np.sum(np.abs(a - b)**2)/np.sum(np.abs(b)**2)))
JAC, GEV, EEV = {}, {}, {}
for f in FREQS:
    d = D[f]; k = complex(d["k"]); lam = E.C0/f; geo = (lam/ns_, lam/nc_, fd_*lam); t0 = time.time()
    if ROOM == "bump": geo = tuple(min(g, c) for g, c in zip(geo, CAP))
    p0 = forward(TH, BE, FT, k, geo); H = np.zeros((len(p0), P), complex)
    for i, (name, kind, idx, h) in enumerate(PAR): H[:, i] = (forward(*perturbed(i, +h), k, geo) - forward(*perturbed(i, -h), k, geo))/(2*h)
    chk = []
    for i in [IW[0], IW[-1], IB[4]] + IF[-1:]:
        h = PAR[i][3]/2; h2 = (forward(*perturbed(i, +h), k, geo) - forward(*perturbed(i, -h), k, geo))/(2*h); chk.append(f"{NAMES[i]} {np.linalg.norm(H[:, i] - h2)/np.linalg.norm(h2):.1e}")
    JAC[f] = (p0[:NM], H[:NM]); He = H[NM:]; GEV[f] = np.real(He.conj().T @ He); EEV[f] = float(np.sum(np.abs(p0[NM:])**2))
    log(f"{f:5.0f} Hz ({fem_file(f).name}): model vs FEM at the microphones {nmse(p0[:NM], d['p_mic']):6.1f} dB, at the evaluation points {nmse(p0[NM:], d['p_ev'][inner]):6.1f} dB; "
        f"finite-difference step halved: {', '.join(chk)}  ({time.time() - t0:.0f} s)")
np.savez_compressed(HERE/f"crb_3d_{ROOM}{args.tag}_jac.npz", freqs=np.array(FREQS), names=np.array(NAMES), p_mic=np.stack([JAC[f][0] for f in FREQS]), H_mic=np.stack([JAC[f][1] for f in FREQS]),
                    G_ev=np.stack([GEV[f] for f in FREQS]), E_ev=np.array([EEV[f] for f in FREQS]))


def bound(fs, idx, keep):
    """covariance bound (len(keep), len(keep)) of the shared parameters `keep` (the others known) from the microphones idx at the
    frequencies fs, source strengths marginalised; None if the Fisher matrix is singular"""
    n, nf = len(keep), len(fs); F = np.zeros((n + 2*nf, n + 2*nf))
    for i, f in enumerate(fs):
        p = JAC[f][0][idx]; s2 = np.mean(np.abs(p)**2)*10**(-args.snr/10); Hf = np.concatenate([JAC[f][1][idx][:, keep], p[:, None], 1j*p[:, None]], 1)
        ix = list(range(n)) + [n + 2*i, n + 2*i + 1]; F[np.ix_(ix, ix)] += (2/s2)*np.real(Hf.conj().T @ Hf)
    if 2*len(idx)*nf < n + 2*nf: return None, np.inf
    s = 1/np.sqrt(np.diag(F)); Fs = F*s[:, None]*s[None, :]; c = float(np.linalg.cond(Fs))
    if not np.isfinite(c) or c > 1e12: return None, c
    return (np.linalg.inv(Fs)*s[:, None]*s[None, :])[:n, :n], c


VARIANTS = {"all": list(range(P)), "walls": IW, "beta": IB}                                  # unknown parameters; the others are known
if IF: VARIANTS.update({"nofeat": IW + IB, "feat": IF})
FSETS = [[f] for f in FREQS] + [FREQS[:i] for i in range(2, len(FREQS) + 1)]; rows = []
for fs in FSETS:
    for M in MS:
        for seed in range(args.seeds):
            idx = np.random.default_rng(1000*seed + M).choice(NM, M, replace=False)
            for var, keep in VARIANTS.items():
                C, cond = bound(fs, idx, keep); r = dict(fset=fs, M=M, seed=seed, variant=var, cond=cond if np.isfinite(cond) else None, ok=C is not None)
                if C is not None:
                    sd = np.sqrt(np.diag(C)); pos = {g: j for j, g in enumerate(keep)}; r["std"] = {NAMES[g]: float(sd[j]) for g, j in pos.items()}
                    w = [pos[g] for g in IW if g in pos]; b = [pos[g] for g in IB if g in pos]; ft = [pos[g] for g in IF if g in pos]
                    if w: r["wall_rms_mm"] = float(1e3*np.sqrt(np.mean(sd[w]**2)))
                    if b: r["beta_rms"] = float(np.sqrt(np.sum(sd[b]**2)/NB))                # rms over the faces of |beta error|
                    if var == "all":
                        blocks_ = dict(full=list(range(P)), walls=w, beta=b, **({"feat": ft} if ft else {}))   # field error from the whole covariance / from one block alone
                        r["pred_db"] = {f"{f:.0f}": {n_: float(10*np.log10(np.sum(GEV[f][np.ix_(ix, ix)]*C[np.ix_(ix, ix)])/EEV[f])) for n_, ix in blocks_.items()} for f in FREQS}
                        if ft: r["corr_a_wall"] = float(C[pos[IF[-1]], pos[IW[int(FT[0])//2 + 3*(int(FT[0]) % 2)]]]/(sd[pos[IF[-1]]]*sd[pos[IW[int(FT[0])//2 + 3*(int(FT[0]) % 2)]]]))
                rows.append(r)
    med = lambda M, var, key: [r[key] for r in rows if r["fset"] == fs and r["M"] == M and r["variant"] == var and r["ok"] and key in r]
    fm = lambda v: "   --" if not v else f"{np.median(v):5.1f}" if np.median(v) < 1e3 else "  >1m"
    log(f"{str([int(f) for f in fs]):22s} walls rms [mm] " + "  ".join(f"M{M} {fm(med(M, 'all', 'wall_rms_mm'))}" for M in MS) + " | beta rms " + "  ".join(f"M{M} " + (f"{np.median(med(M, 'all', 'beta_rms')):.4f}" if med(M, 'all', 'beta_rms') else "    --") for M in MS)
        + (" | bump height std [mm] " + "  ".join(f"M{M} {fm([1e3*r['std']['a'] for r in rows if r['fset'] == fs and r['M'] == M and r['variant'] == 'all' and r['ok']])}" for M in MS) if IF else ""))
(HERE/f"crb_3d_{ROOM}{args.tag}.json").write_text(json.dumps(dict(args=vars(args) | dict(box_dir="", l_dir="", bump_dir=""), room=ROOM, names=NAMES, theta=TH.tolist(), betas=BE.tolist(), feat=None if FT is None else FT.tolist(),
                                                               freqs=FREQS, Ms=MS, rows=rows), indent=1) + "\n")
log("CRB 3D DONE")

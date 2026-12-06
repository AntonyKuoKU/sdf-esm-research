# 5-5 (b): Cramer-Rao bound WITH the two objects.  Unknowns 19 = rectangle (x0, y0, x1, y1) + per-wall complex admittance 4
# + rigid disc (cx, cy, r) + rigid filleted box (cx, cy, hw, hh), plus the unknown complex source strength per frequency.
# Forward = ESM boundary-value solve of the SDF model rect_objs_robin_model (fixed sampling, straight-through projection, same
# TorchPhi settings as the identification runs: z_split off, corner 45 deg, no wedges); Jacobian by central differences
# (geometry 0.1 mm, beta 1e-3).  Observation: complex y = s p + n, n ~ CN(0, sigma^2), sigma from SNR 30 dB; also |p|.
# --objs 0 gives the no-object reference with the SAME model settings (run_crb.py used wedge columns).  Output crb_objs{_noobj}.json
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, rect_objs_robin_model, rect_robin_model
from fem_cache import get_fem_room
from scene import scene_cfgs
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser(); ap.add_argument("--objs", type=int, default=1); ap.add_argument("--autodelta", type=int, default=0, help="1: per-loop sampler (TorchPhi.autodelta)"); args = ap.parse_args()
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent
FREQS = [100, 200, 300, 500, 700, 1000]; MS = [10, 40]; SEEDS = 3; SNR = 30.0
T = make_rect(objs=bool(args.objs)); geo_t = SDFGeometryProj(T["sdf"](), T["bbox"]); src = np.array([T["src"]])
TH = np.array([0, 0, 5, 4], float); BE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
if args.objs: DI = np.array(T["objs"][0][1], float); RB = np.array(T["objs"][1][1], float)
NAMES = ["x0", "y0", "x1", "y1"] + [f"{w}{c}" for w in ("b", "r", "t", "l") for c in ("Re", "Im")] + (["disc_cx", "disc_cy", "disc_r", "box_cx", "box_cy", "box_hw", "box_hh"] if args.objs else [])
NP = len(NAMES); STEP = np.array([1e-4]*4 + [1e-3]*8 + [1e-4]*7)[:NP]

def unpack(psi):
    th = psi[:4]; be = psi[4:12].reshape(4, 2)
    return th, be, (psi[12:15], psi[15:19]) if args.objs else None
def model(psi):
    th, be, ob = unpack(psi); theta = torch.tensor(th); betas = torch.tensor(be)
    if args.objs: phi_fn, beta_fn, params = rect_objs_robin_model(theta, betas, torch.tensor(ob[0]), torch.tensor(ob[1]))
    else: phi_fn, beta_fn, params = rect_robin_model(theta, betas)
    phi = TorchPhi(phi_fn, params, T["bbox"]); phi.z_split = False; phi.corner_min_turn = 45.0; phi.wedges = False; phi.autodelta = bool(args.autodelta)
    return phi, beta_fn

def bvp(cfg, base, psi):
    """BC rows only, unit source; sampling of `base` projected onto the perturbed level sets (fixed sampling)."""
    phi, beta_fn = model(psi); lam = cfg.wavelength
    def proj(P, level):
        y = phi.sdf(P); gr = phi.grad(P); return P - ((y - level)/np.sum(gr*gr, 1))[:, None]*gr, gr/np.linalg.norm(gr, axis=1, keepdims=True)
    Z, _ = proj(base["Z"], cfg.delta_frac*lam); col, n = proj(base["col"], 0.0)
    bt = beta_fn(col).detach().numpy(); cfg0 = dataclasses.replace(cfg, beta_imp=0.0); k = cfg.k
    A = np.concatenate([b.bc_rows(col, n, Z, cfg0), b.bc_rows(col, n, src, cfg0)], 1) - 1j*k*bt[:, None]*np.concatenate([b.G(col, Z, k), b.G(col, src, k)], 1)
    Aq, rhs = A[:, :-1], -A[:, -1]; nq = Aq.shape[1]
    c, *_ = np.linalg.lstsq(np.vstack([Aq, np.sqrt(cfg.lam_reg)*np.eye(nq)]), np.concatenate([rhs, np.zeros(nq)]), rcond=None)
    return dict(Z=Z, c=c, bc_res=float(np.linalg.norm(Aq @ c - rhs)/np.linalg.norm(rhs)))
def field(sol, pts, k): return np.concatenate([b.G(pts, sol["Z"], k), b.G(pts, src, k)], 1) @ np.concatenate([sol["c"], [1.0]])

def crb(Hs, ps, sig2s, mode, keep):
    """Fisher information with the per-frequency complex source strength as nuisance; `keep` = indices of the shared
    parameters treated as unknown (the others known).  Returns std (NP,) with nan for the known ones."""
    nf = len(Hs); nn = 2 if mode == "complex" else 1; ns = len(keep); P = ns + nn*nf; F = np.zeros((P, P))
    for i, (H, p, s2) in enumerate(zip(Hs, ps, sig2s)):
        H = H[:, keep]; idx = list(range(ns)) + [ns + nn*i + j for j in range(nn)]
        if mode == "complex": Hf = np.concatenate([H, p[:, None], 1j*p[:, None]], 1); Fi = (2/s2)*np.real(Hf.conj().T @ Hf)
        else: D = np.real(np.conj(p)[:, None]*H)/np.abs(p)[:, None]; Fi = (2/s2)*(np.concatenate([D, np.abs(p)[:, None]], 1).T @ np.concatenate([D, np.abs(p)[:, None]], 1))
        F[np.ix_(idx, idx)] += Fi
    out = np.full(NP, np.nan)
    try:
        if np.linalg.cond(F) > 1e14: raise np.linalg.LinAlgError
        d = np.diag(np.linalg.inv(F))[:ns]
        if np.any(d < 0): raise np.linalg.LinAlgError
        out[keep] = np.sqrt(d)
    except np.linalg.LinAlgError: out[keep] = np.inf
    return out

PSI = np.concatenate([TH, BE.ravel()] + ([DI, RB] if args.objs else []))
SETS = {"all": list(range(NP)), "walls_only": list(range(4))}
if args.objs: SETS.update({"objs_only": list(range(12, 19)), "walls_objs": list(range(4)) + list(range(12, 19)), "objs_centres_only": [12, 13, 15, 16]})
out = dict(objs=args.objs, freqs=FREQS, Ms=MS, seeds=SEEDS, snr=SNR, names=NAMES, psi=PSI.tolist(), sets=SETS, per_f={}, joint={})
cfg0 = scene_cfgs([100.0], M=10, src=T["src"])[0]; mic_sets = {}
for M in MS:
    for seed in range(SEEDS):
        rng = np.random.default_rng(1000*seed + M); mic_sets[(M, seed)] = geo_t.sample_interior(M, rng, margin=cfg0.mic_margin, avoid=src[0], avoid_r=cfg0.mic_margin)
pool = np.concatenate([mic_sets[k] for k in sorted(mic_sets)]); off = {}; o = 0
for k in sorted(mic_sets): off[k] = (o, o + len(mic_sets[k])); o += len(mic_sets[k])
JAC = {}
for f in FREQS:
    cfg = dataclasses.replace(scene_cfgs([float(f)], M=10, src=T["src"])[0], snr_db=SNR, known_strength=False); k = cfg.k
    phi, _ = model(PSI); base = phi.geometry(cfg); sol0 = bvp(cfg, base, PSI); p0 = field(sol0, pool, k)
    fem = get_fem_room(T["name"], T, k); p_fem = cfg.beta_true*b.G(pool, src, k)[:, 0] + fem.reflected(pool)
    H = np.zeros((len(pool), NP), complex)
    for i in range(NP):
        pm = [field(bvp(cfg, base, PSI + sg*STEP[i]*np.eye(NP)[i]), pool, k) for sg in (+1, -1)]; H[:, i] = (pm[0] - pm[1])/(2*STEP[i])
    pm = [field(bvp(cfg, base, PSI + sg*0.5*STEP[2]*np.eye(NP)[2]), pool, k) for sg in (+1, -1)]; h2 = (pm[0] - pm[1])/STEP[2]
    chk = f"x1 {np.linalg.norm(H[:, 2] - h2)/np.linalg.norm(H[:, 2]):.1e}"
    if args.objs:
        pm = [field(bvp(cfg, base, PSI + sg*0.5*STEP[12]*np.eye(NP)[12]), pool, k) for sg in (+1, -1)]; h2 = (pm[0] - pm[1])/STEP[12]; chk += f" disc_cx {np.linalg.norm(H[:, 12] - h2)/np.linalg.norm(H[:, 12]):.1e}"
    JAC[f] = (p0, H)
    log(f"{f:5d} Hz  B {len(sol0['Z'])}  bc_res {sol0['bc_res']:.1e}  model vs FEM(real room) {b.nmse_db(cfg.beta_true*p0, p_fem):6.1f} dB  FD step check {chk}")
    per = {}
    for M in MS:
        for seed in range(SEEDS):
            a, z = off[(M, seed)]; p = p0[a:z]; Hm = H[a:z]; s2 = np.mean(np.abs(p)**2)*10**(-SNR/10)
            per[f"{M}_{seed}"] = {f"{mode}_{sn}": crb([Hm], [p], [s2], mode, keep).tolist() for mode in ("complex", "magnitude") for sn, keep in SETS.items()}
    out["per_f"][str(f)] = per
    for M in MS:
        sc = np.median([per[f"{M}_{s}"]["complex_all"] for s in range(SEEDS)], 0)
        log(f"        M{M:2d} CRB std (all unknown, complex)  walls mm {np.round(1e3*sc[:4], 1)}  Re beta {np.round(sc[4::2][:4], 4)}" + (f"  disc c/r mm {np.round(1e3*sc[12:15], 1)}  box c/hw mm {np.round(1e3*sc[15:19], 1)}" if args.objs else ""))
for tag, fs in (("lo200", [200, 300]), ("lo200_500", [200, 300, 500]), ("ident", [200, 300, 500, 700, 1000]), ("low", [100, 200, 300]), ("all", FREQS)):
    per = {}
    for M in MS:
        for seed in range(SEEDS):
            a, z = off[(M, seed)]; Hs = [JAC[f][1][a:z] for f in fs]; ps = [JAC[f][0][a:z] for f in fs]; s2 = [np.mean(np.abs(p)**2)*10**(-SNR/10) for p in ps]
            per[f"{M}_{seed}"] = {f"{mode}_{sn}": crb(Hs, ps, s2, mode, keep).tolist() for mode in ("complex", "magnitude") for sn, keep in SETS.items()}
    out["joint"][tag] = dict(freqs=fs, per=per)
    for M in MS:
        sc = np.median([per[f"{M}_{s}"]["complex_all"] for s in range(SEEDS)], 0)
        log(f"joint {tag:10s} {fs}: M{M:2d} walls mm {np.round(1e3*sc[:4], 1)} Re beta {np.round(sc[4::2][:4], 4)}" + (f" disc c/r mm {np.round(1e3*sc[12:15], 1)} box c/hw mm {np.round(1e3*sc[15:19], 1)}" if args.objs else ""))
(HERE/f"crb_objs{'' if args.objs else '_noobj'}{'_ad' if args.autodelta else ''}.json").write_text(json.dumps(out, indent=1) + "\n"); log("CRB OBJS DONE")

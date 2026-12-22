# Chapter 5, section 5.1: Cramer-Rao bound for the identification of a clean rectangle (x0, y0, x1, y1) + one complex
# admittance per wall from M microphones, with two observation models:
#   complex   y = s * p(theta, beta) + n,  n ~ CN(0, sigma^2)   (phase used; s = unknown complex source strength per frequency)
#   magnitude y = |s| |p(theta, beta)| + n, n ~ N(0, sigma^2/2) (phase-less; |s| unknown per frequency)
# Forward model = ESM boundary-value solve of the clean rectangle (fixed sampling, straight-through projection as in diffesm);
# Jacobian by central finite differences (walls 0.1 mm, beta 1e-3).  sigma from SNR 30 dB on the mean |p|^2 at the mics.
# Output crb.json: per frequency x M x seed the CRB std of the 4 wall positions and the 4 Re/Im beta, and the joint
# multi-frequency bound for the set used in run_ident_rect.py.   Run: python experiments/06_identification/5-5_crb/run_crb.py
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, rect_robin_model
from fem_cache import get_fem_room
from scene import scene_cfgs
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET
torch.set_default_dtype(torch.float64)
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent
FREQS = [100, 200, 300, 500, 700, 1000, 1250, 1500]; MS = [5, 10, 20, 40]; SEEDS = 3; SNR = 30.0
IDENT_FREQS = [200, 300, 500, 700, 1000]
T = make_rect(objs=False); geo_t = SDFGeometryProj(T["sdf"](), T["bbox"]); src = np.array([T["src"]])
TH = np.array([0, 0, 5, 4], float); BE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
NAMES = ["x0", "y0", "x1", "y1"] + [f"{w}{c}" for w in ("b", "r", "t", "l") for c in ("Re", "Im")]
H_TH, H_BE = 1e-4, 1e-3

def model(theta_np, betas_np):
    theta = torch.tensor(theta_np); betas = torch.tensor(betas_np); phi_fn, beta_fn, _ = rect_robin_model(theta, betas)
    return TorchPhi(phi_fn, [theta, betas], T["bbox"]), beta_fn

def bvp(cfg, base, theta_np, betas_np):
    """ESM boundary-value solve of the rectangle (theta, betas) with the sampling of `base` projected onto the new walls.
    Returns (Z, cX_extra, c) such that p(x) = G(x, Z) c_Z + extra(x) c_X + G(x, src)  (unit source)."""
    phi, beta_fn = model(theta_np, betas_np); lam = cfg.wavelength
    def proj(P, level):
        y = phi.sdf(P); gr = phi.grad(P); return P - ((y - level)/np.sum(gr*gr, 1))[:, None]*gr, gr/np.linalg.norm(gr, axis=1, keepdims=True)
    Z, _ = proj(base["Z"], cfg.delta_frac*lam); col, n = proj(base["col"], 0.0); extra = base["extra"]
    bt = beta_fn(col).numpy(); cfg0 = dataclasses.replace(cfg, beta_imp=0.0); k = cfg.k
    cols = [b.bc_rows(col, n, Z, cfg0)] + ([np.einsum('nbd,nd->nb', extra.grad(col), n)] if extra is not None else []) + [b.bc_rows(col, n, src, cfg0)]
    F = np.concatenate([b.G(col, Z, k)] + ([extra.field(col)] if extra is not None else []) + [b.G(col, src, k)], 1)
    A = np.concatenate(cols, 1) - 1j*k*bt[:, None]*F
    Aq, rhs = A[:, :-1], -A[:, -1]; nq = Aq.shape[1]
    c, *_ = np.linalg.lstsq(np.vstack([Aq, np.sqrt(cfg.lam_reg)*np.eye(nq)]), np.concatenate([rhs, np.zeros(nq)]), rcond=None)
    res = np.linalg.norm(Aq @ c - rhs)/np.linalg.norm(rhs)
    return dict(Z=Z, extra=extra, c=c, bc_res=float(res))

def field(sol, pts, k):
    cols = [b.G(pts, sol["Z"], k)] + ([sol["extra"].field(pts)] if sol["extra"] is not None else []) + [b.G(pts, src, k)]
    return np.concatenate(cols, 1) @ np.concatenate([sol["c"], [1.0]])

def crb(Hs, ps, sig2s, mode, nshared=12):
    """Hs: list over freqs of (M, 12) complex Jacobians dp/dpsi; ps: list of (M,) fields; sig2s: noise variance per freq.
    Returns CRB std (12,) for the shared parameters with the per-frequency source strength as nuisance.
    nshared=4: walls only (beta assumed known); the beta entries are then nan."""
    nf = len(Hs); nn = 2 if mode == "complex" else 1; Hs = [H[:, :nshared] for H in Hs]; P = nshared + nn*nf; F = np.zeros((P, P))
    for i, (H, p, s2) in enumerate(zip(Hs, ps, sig2s)):
        idx = list(range(nshared)) + [nshared + nn*i + j for j in range(nn)]
        if mode == "complex":
            Hf = np.concatenate([H, p[:, None], 1j*p[:, None]], 1); Fi = (2/s2)*np.real(Hf.conj().T @ Hf)
        else:
            D = np.real(np.conj(p)[:, None]*H)/np.abs(p)[:, None]; Df = np.concatenate([D, np.abs(p)[:, None]], 1); Fi = (2/s2)*(Df.T @ Df)
        F[np.ix_(idx, idx)] += Fi
    try:
        if np.linalg.cond(F) > 1e14: raise np.linalg.LinAlgError
        C = np.linalg.inv(F); d = np.diag(C)[:nshared]
        if np.any(d < 0): raise np.linalg.LinAlgError
        return np.concatenate([np.sqrt(d), np.full(12 - nshared, np.nan)])
    except np.linalg.LinAlgError:
        return np.concatenate([np.full(nshared, np.inf), np.full(12 - nshared, np.nan)])

out = dict(freqs=FREQS, Ms=MS, seeds=SEEDS, snr=SNR, names=NAMES, theta=TH.tolist(), betas=BE.tolist(), per_f={}, joint={})
# microphone pool: the same draws as run_tolerance / run_ident (seed 1000*seed + M)
cfg0 = scene_cfgs([100.0], M=10, src=T["src"])[0]
mic_sets = {}
for M in MS:
    for seed in range(SEEDS):
        rng = np.random.default_rng(1000*seed + M); mic_sets[(M, seed)] = geo_t.sample_interior(M, rng, margin=cfg0.mic_margin, avoid=src[0], avoid_r=cfg0.mic_margin)
pool = np.concatenate([mic_sets[k] for k in sorted(mic_sets)]); off = {}; o = 0
for k in sorted(mic_sets): off[k] = (o, o + len(mic_sets[k])); o += len(mic_sets[k])
JAC = {}   # f -> (p_pool, H_pool (Npool,12), sigma^2 per M/seed)
for f in FREQS:
    cfg = dataclasses.replace(scene_cfgs([float(f)], M=10, src=T["src"])[0], snr_db=SNR, known_strength=False); k = cfg.k
    phi, _ = model(TH, BE); base = phi.geometry(cfg)
    sol0 = bvp(cfg, base, TH, BE); p0 = field(sol0, pool, k)
    # sanity: clean-rectangle BVP vs the FEM of the realistic room (wobble, per-wall beta) at the pool
    fem = get_fem_room(T["name"], T, k); p_fem = cfg.beta_true*b.G(pool, src, k)[:, 0] + fem.reflected(pool)
    H = np.zeros((len(pool), 12), complex)
    for i in range(12):
        pm = []
        for sg in (+1, -1):
            th, be = TH.copy(), BE.copy()
            if i < 4: th[i] += sg*H_TH
            else: be[(i - 4)//2, (i - 4) % 2] += sg*H_BE
            pm.append(field(bvp(cfg, base, th, be), pool, k))
        H[:, i] = (pm[0] - pm[1])/(2*(H_TH if i < 4 else H_BE))
    # FD step check on x1 (half step)
    pm = [field(bvp(cfg, base, TH + sg*np.array([0, 0, H_TH/2, 0]), BE), pool, k) for sg in (+1, -1)]; h2 = (pm[0] - pm[1])/H_TH
    JAC[f] = (p0, H)
    log(f"{f:5d} Hz  B {len(sol0['Z'])}  bc_res {sol0['bc_res']:.1e}  clean-rect vs FEM(real room) {b.nmse_db(cfg.beta_true*p0, p_fem):6.1f} dB  FD step check x1 {np.linalg.norm(H[:, 2] - h2)/np.linalg.norm(H[:, 2]):.1e}")
    per = {}
    for M in MS:
        for seed in range(SEEDS):
            a, z = off[(M, seed)]; p = p0[a:z]; Hm = H[a:z]; s2 = np.mean(np.abs(p)**2)*10**(-SNR/10)
            per[f"{M}_{seed}"] = {mode: crb([Hm], [p], [s2], mode).tolist() for mode in ("complex", "magnitude")}
            per[f"{M}_{seed}"].update({mode + "_wallsonly": crb([Hm], [p], [s2], mode, 4).tolist() for mode in ("complex", "magnitude")})
    out["per_f"][str(f)] = per
    sc = np.median([per[f"10_{s}"]["complex"] for s in range(SEEDS)], 0); sm = np.median([per[f"10_{s}"]["magnitude"] for s in range(SEEDS)], 0)
    log(f"        M10 CRB std  walls(mm) complex {np.round(1e3*sc[:4], 2)}  |p| {np.round(1e3*sm[:4], 2)} | Re beta complex {np.round(sc[4::2], 4)}  |p| {np.round(sm[4::2], 4)}")
# joint bounds over frequency sets
for tag, fs in (("ident", IDENT_FREQS), ("lik", [100, 200, 300, 500, 700, 1000]), ("all", FREQS), ("low", [100, 200, 300]), ("high", [700, 1000, 1250, 1500])):
    per = {}
    for M in MS:
        for seed in range(SEEDS):
            a, z = off[(M, seed)]; Hs = [JAC[f][1][a:z] for f in fs]; ps = [JAC[f][0][a:z] for f in fs]; s2 = [np.mean(np.abs(p)**2)*10**(-SNR/10) for p in ps]
            per[f"{M}_{seed}"] = {mode: crb(Hs, ps, s2, mode).tolist() for mode in ("complex", "magnitude")}
            per[f"{M}_{seed}"].update({mode + "_wallsonly": crb(Hs, ps, s2, mode, 4).tolist() for mode in ("complex", "magnitude")})
    out["joint"][tag] = dict(freqs=fs, per=per)
    sc = np.median([per[f"10_{s}"]["complex"] for s in range(SEEDS)], 0); sm = np.median([per[f"10_{s}"]["magnitude"] for s in range(SEEDS)], 0)
    log(f"joint {tag:6s} {fs}: M10 walls(mm) complex {np.round(1e3*sc[:4], 2)} |p| {np.round(1e3*sm[:4], 2)} | Re beta complex {np.round(sc[4::2], 4)} |p| {np.round(sm[4::2], 4)}")
(HERE/"crb.json").write_text(json.dumps(out, indent=1) + "\n"); log("CRB DONE")

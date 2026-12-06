# EXP8: unknown wall admittance selected by observation residual. EXP9: sensitivity to geometry errors. (Claude, 2026-09-15)
import sys, dataclasses, json, time, numpy as np
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b, method_b_anyroom as A, fem_gt
from geometry_sdf import SDFGeometry, sdf_shoebox, sdf_difference
from corner_basis import solve_esm_aug, corner_bases_from_sdf
from skfem import Basis, ElementTriP2

OUT = sys.argv[1]; RES = {}
def save(): json.dump(RES, open(f"{OUT}/extra_experiments2.json", "w"), indent=1)
def log(s): print(s, flush=True)
MESH = {}
def mesh_basis(room, h):
    if (room, h) not in MESH:
        m = A.ROOMS[room]["mesh"](h); MESH[(room, h)] = (m, Basis(m, ElementTriP2()))
    return MESH[(room, h)]
FEMU = {}
def fem_u(room, h, k, src, beta_imp=0.0):
    key = (room, h, complex(k), tuple(src), beta_imp)
    if key not in FEMU:
        mesh, _ = mesh_basis(room, h); FEMU[key] = fem_gt.FemRoom(mesh, k, src, 1.0+0j, beta_imp=beta_imp).u
    return FEMU[key]
GEO = {r: SDFGeometry(A.ROOMS[r]["sdf"](), A.ROOMS[r]["bbox"]) for r in ("lroom", "pillar")}
SRC = (1.3, 2.1)

def truth(room, cfg, pin, mics):
    src = np.array([cfg.src]); u = fem_u(room, 0.02, cfg.k, cfg.src, cfg.beta_imp); _, basis = mesh_basis(room, 0.02)
    pr = basis.probes(pin.T) @ u
    p_mic = np.zeros(0, complex) if len(mics) == 0 else cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + basis.probes(mics.T) @ u
    return cfg.beta_true*b.G(pin, src, cfg.k)[:, 0] + pr, pr, p_mic

def setup(geo, cfg):
    lam = cfg.wavelength
    Zes, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam)
    col, ncol = geo.level_set(0.0, cfg.col_spacing_frac*lam)
    extra = corner_bases_from_sdf(geo, cfg.k, 2)
    return Zes, col, ncol, extra

def noisy(cfg, p_mic, rng):
    ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
    return p_mic + ns/np.sqrt(2)*(rng.standard_normal(len(p_mic)) + 1j*rng.standard_normal(len(p_mic)))

def solve(cfg, mics, p_obs, S):
    Zes, col, ncol, extra = S
    est, est_grad, beta_hat, _ = solve_esm_aug(dataclasses.replace(cfg, compute_cond=False), mics, p_obs, Zes, col, ncol, extra)
    return est, beta_hat

def nm(est, ref, mask): return float(b.nmse_db(est[mask], ref[mask]))

# ===================== EXP8: unknown admittance =====================
log("== EXP8: wall admittance unknown; select eta by observation residual (loss 0.001, M=10, 5 seeds) ==")
ETAS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]
RES["exp8"] = {}
for room in ("lroom", "pillar"):
    geo = GEO[room]; pts, shp, inside = geo.eval_grid(0.04); pin = pts[inside]
    cfg0 = dataclasses.replace(b.Config(), src=SRC, M=10, loss=0.001, es_spacing_frac=1/4, col_spacing_frac=1/5)
    S = setup(geo, cfg0); src = np.array(SRC); mask = np.linalg.norm(pin - src, axis=1) > cfg0.mask_radius
    RES["exp8"][room] = {}
    for eta_true in (0.05, 0.2):
        ct = dataclasses.replace(cfg0, beta_imp=eta_true)
        p_gt, p_refl_gt, _ = truth(room, ct, pin, np.zeros((0, 2)))
        rows = []
        for s in range(5):
            rng = np.random.default_rng(s); c = dataclasses.replace(ct, seed=s)
            mics = geo.sample_interior(10, rng, margin=c.mic_margin, avoid=src, avoid_r=c.mic_margin)
            _, _, p_mic = truth(room, ct, pin, mics); p_obs = noisy(c, p_mic, rng)
            fit, loo, nmse = [], [], []
            for eta in ETAS:
                cs = dataclasses.replace(c, beta_imp=eta)
                est, bh = solve(cs, mics, p_obs, S)
                fit.append(float(np.linalg.norm(est(mics) - p_obs)/np.linalg.norm(p_obs)))
                e = 0.0
                for m in range(10):
                    keep = np.arange(10) != m
                    est_m, _ = solve(cs, mics[keep], p_obs[keep], S)
                    e += abs(est_m(mics[m:m+1])[0] - p_obs[m])**2
                loo.append(float(np.sqrt(e/np.sum(np.abs(p_obs)**2))))
                nmse.append(nm(est(pin), p_gt, mask))
            i_fit, i_loo = int(np.argmin(fit)), int(np.argmin(loo)); i_true = ETAS.index(eta_true)
            rows.append(dict(seed=s, eta_fit=ETAS[i_fit], eta_loo=ETAS[i_loo], nmse_fit=nmse[i_fit], nmse_loo=nmse[i_loo], nmse_true=nmse[i_true], nmse_rigid=nmse[0], fit=fit, loo=loo, nmse=nmse))
            log(f"  {room:7s} eta_true={eta_true:.2f} seed {s}: eta_hat(fit)={ETAS[i_fit]:.2f} -> {nmse[i_fit]:6.1f} dB | eta_hat(LOO)={ETAS[i_loo]:.2f} -> {nmse[i_loo]:6.1f} dB | true eta -> {nmse[i_true]:6.1f} dB | rigid assumed -> {nmse[0]:6.1f} dB")
        RES["exp8"][room][eta_true] = rows
        a = lambda k: np.array([r[k] for r in rows])
        log(f"  >> {room} eta_true={eta_true:.2f}: median NMSE  fit-selected {np.median(a('nmse_fit')):.1f} | LOO-selected {np.median(a('nmse_loo')):.1f} | true eta {np.median(a('nmse_true')):.1f} | rigid assumed {np.median(a('nmse_rigid')):.1f} dB;  eta_hat(fit) {sorted(a('eta_fit'))}  eta_hat(LOO) {sorted(a('eta_loo'))}")
        save()

# ===================== EXP9: geometry error =====================
log("== EXP9: sensitivity to geometry errors (loss 0.01, rigid, M=10, 5 seeds); truth = FEM on the true room, solver uses a perturbed SDF ==")
RES["exp9"] = {}
def run_perturbed(room, geo_pert, label):
    geo_true = GEO[room]; pts, shp, inside = geo_true.eval_grid(0.04); pin = pts[inside]
    cfg0 = dataclasses.replace(b.Config(), src=SRC, M=10, es_spacing_frac=1/4, col_spacing_frac=1/5)
    S = setup(geo_pert, cfg0); src = np.array(SRC); mask = np.linalg.norm(pin - src, axis=1) > cfg0.mask_radius
    p_gt, _, _ = truth(room, cfg0, pin, np.zeros((0, 2)))
    v, be = [], []
    for s in range(5):
        rng = np.random.default_rng(s); c = dataclasses.replace(cfg0, seed=s)
        mics = geo_true.sample_interior(10, rng, margin=c.mic_margin, avoid=src, avoid_r=c.mic_margin)
        _, _, p_mic = truth(room, c, pin, mics); p_obs = noisy(c, p_mic, rng)
        est, bh = solve(c, mics, p_obs, S); v.append(nm(est(pin), p_gt, mask)); be.append(float(abs(bh-1)))
    RES["exp9"][label] = {"nmse": v, "beta_err": be}
    log(f"  {label:38s}: median {np.median(v):7.2f} [{min(v):6.1f},{max(v):6.1f}] dB  beta_err med {np.median(be):.3f}")

lam = b.Config().wavelength
sdfL = A.ROOMS["lroom"]["sdf"](); bbL = A.ROOMS["lroom"]["bbox"]
for sc in (0.98, 0.99, 1.0, 1.01, 1.02):
    g = SDFGeometry(lambda p, sc=sc: sc*sdfL(p/sc), (bbL[0]-0.2, bbL[1]-0.2, bbL[2]*sc+0.2, bbL[3]*sc+0.2))
    run_perturbed("lroom", g, f"lroom scale x{sc:.2f} (wall err {abs(sc-1)*6*100:.0f} cm max)")
for d in (0.01, 0.02, 0.05, 0.1):
    g = SDFGeometry(lambda p, d=d: sdfL(p - np.array([d, d])), (bbL[0]-0.2, bbL[1]-0.2, bbL[2]+0.2, bbL[3]+0.2))
    run_perturbed("lroom", g, f"lroom shift ({d*100:.0f},{d*100:.0f}) cm (={d*np.sqrt(2)/lam:.2f} lambda)")
for dr in (-0.04, -0.02, 0.0, 0.02, 0.04):
    g = SDFGeometry(sdf_difference(sdf_shoebox(4, 6), lambda p, dr=dr: np.linalg.norm(p - np.array([2.6, 3.8]), axis=1) - (0.4+dr)), (0, 0, 4, 6))
    run_perturbed("pillar", g, f"pillar radius err {dr*100:+.0f} cm")
for dc in (0.02, 0.05):
    g = SDFGeometry(sdf_difference(sdf_shoebox(4, 6), lambda p, dc=dc: np.linalg.norm(p - np.array([2.6+dc, 3.8]), axis=1) - 0.4), (0, 0, 4, 6))
    run_perturbed("pillar", g, f"pillar centre shift {dc*100:.0f} cm")
save(); log("ALL DONE")

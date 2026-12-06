# EXP1b: Helmholtz-constrained kernel ridge regression baseline in the form of Ueno et al. 2018, adapted to 2D with a known-position direct term.
#   model  p(r) = beta G(r,s) + sum_m c_m J0(k0 |r - r_m|),  k0 real
#   objective  ||y - K c - g beta||^2 + lam * c^H K c   (RKHS norm),  lam chosen by leave-one-out on the microphones (practical rule)
#   also reported: lam chosen by test NMSE (oracle upper bound). Rooms: shoebox (image GT), lroom, pillar (FEM GT h=0.02). Random mics, 5 seeds.
import sys, dataclasses, json, numpy as np
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
from scipy.special import jv
import method_b_esm as b, method_b_anyroom as A, fem_gt
from geometry_sdf import SDFGeometry, sdf_shoebox
from corner_basis import solve_esm_aug, corner_bases_from_sdf
from skfem import Basis, ElementTriP2
OUT = sys.argv[1]; RES = {}
def log(s): print(s, flush=True)
MESH = {}; FEMU = {}
def mesh_basis(room, h):
    if (room, h) not in MESH:
        m = A.ROOMS[room]["mesh"](h); MESH[(room, h)] = (m, Basis(m, ElementTriP2()))
    return MESH[(room, h)]
def fem_u(room, k, src):
    key = (room, complex(k), tuple(src))
    if key not in FEMU:
        mesh, _ = mesh_basis(room, 0.02); FEMU[key] = fem_gt.FemRoom(mesh, k, src, 1.0+0j).u
    return FEMU[key]
GEO = {r: SDFGeometry(A.ROOMS[r]["sdf"](), A.ROOMS[r]["bbox"]) for r in ("lroom", "pillar")}; GEO["shoebox"] = SDFGeometry(sdf_shoebox(4, 6), (0, 0, 4, 6))
def truth(room, cfg, pin, mics):
    src = np.array([cfg.src])
    if room == "shoebox":
        Z = b.image_sources(cfg); return b.gt_total(pin, cfg, Z), b.gt_total(mics, cfg, Z)
    u = fem_u(room, cfg.k, cfg.src); _, basis = mesh_basis(room, 0.02)
    return cfg.beta_true*b.G(pin, src, cfg.k)[:, 0] + basis.probes(pin.T) @ u, cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + basis.probes(mics.T) @ u
def noisy(cfg, p, rng):
    ns = np.sqrt(np.mean(np.abs(p)**2))*10**(-cfg.snr_db/20); return p + ns/np.sqrt(2)*(rng.standard_normal(len(p)) + 1j*rng.standard_normal(len(p)))

def krr_fit(K, g, y, lam):
    """min ||y - K c - g beta||^2 + lam c^H K c  ->  normal equations in (c, beta)."""
    M = len(y); Amat = np.concatenate([K, g[:, None]], 1)
    H = Amat.conj().T @ Amat; H[:M, :M] += lam*K; x = np.linalg.solve(H + 1e-14*np.eye(M+1), Amat.conj().T @ y)
    return x[:M], x[M]
def krr(cfg, mics, y, pin, lams):
    k0 = cfg.k0; src = np.array([cfg.src])
    K = jv(0, k0*np.linalg.norm(mics[:, None, :] - mics[None, :, :], axis=-1)); g = b.G(mics, src, cfg.k)[:, 0]
    Kp = jv(0, k0*np.linalg.norm(pin[:, None, :] - mics[None, :, :], axis=-1)); gp = b.G(pin, src, cfg.k)[:, 0]
    sc = np.trace(K)/len(y); out = {}
    for lam in lams:
        c, be = krr_fit(K, g, y, lam*sc); est = Kp @ c + gp*be
        loo = 0.0
        for m in range(len(y)):
            keep = np.arange(len(y)) != m
            cm, bm = krr_fit(K[np.ix_(keep, keep)], g[keep], y[keep], lam*sc)
            loo += abs(K[m, keep] @ cm + g[m]*bm - y[m])**2
        out[lam] = (est, be, loo/np.sum(np.abs(y)**2))
    return out

LAMS = [1e-6, 1e-4, 1e-2, 1e-1, 1e0, 1e1]; Ms = [2, 4, 8, 16, 32, 64]
for room in ("shoebox", "lroom", "pillar"):
    cfg = dataclasses.replace(b.Config(), src=(1.3, 2.1), es_spacing_frac=1/4, col_spacing_frac=1/5)
    geo = GEO[room]; pts, shp, inside = geo.eval_grid(cfg.grid_h); pin = pts[inside]; src = np.array(cfg.src); mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius
    lam = cfg.wavelength; Zes, _ = geo.level_set(cfg.delta_frac*lam, lam/4); col, ncol = geo.level_set(0.0, lam/5); extra = corner_bases_from_sdf(geo, cfg.k, 2)
    RES[room] = {}
    for M in Ms:
        r = {"krr_loo": [], "krr_oracle": [], "lam_loo": [], "proposed": [], "proposed_loo_wbc": []}
        for s in range(5):
            rng = np.random.default_rng(s); c = dataclasses.replace(cfg, M=M, seed=s, compute_cond=False)
            mics = geo.sample_interior(M, rng, margin=c.mic_margin, avoid=src, avoid_r=c.mic_margin)
            p_gt, p_mic = truth(room, c, pin, mics); y = noisy(c, p_mic, rng)
            out = krr(c, mics, y, pin, LAMS)
            nms = {l: float(b.nmse_db(out[l][0][mask], p_gt[mask])) for l in LAMS}
            l_loo = min(LAMS, key=lambda l: out[l][2]); r["krr_loo"].append(nms[l_loo]); r["lam_loo"].append(l_loo); r["krr_oracle"].append(min(nms.values()))
            est, _, bh, _ = solve_esm_aug(c, mics, y, Zes, col, ncol, extra); r["proposed"].append(float(b.nmse_db(est(pin)[mask], p_gt[mask])))
        RES[room][M] = r
        log(f"  {room:8s} M={M:2d}: KRR (lam by LOO) median {np.median(r['krr_loo']):7.2f} [{min(r['krr_loo']):6.1f},{max(r['krr_loo']):6.1f}] | KRR (oracle lam) {np.median(r['krr_oracle']):7.2f} | proposed {np.median(r['proposed']):7.2f} dB | lam_loo {sorted(set(r['lam_loo']))}")
    json.dump(RES, open(f"{OUT}/kernel_baseline.json", "w"), indent=1)
log("ALL DONE")

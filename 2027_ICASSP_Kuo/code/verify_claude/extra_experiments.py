# Additional experiments requested for the ICASSP brush-up (Claude, 2026-09-15).
import sys, dataclasses, json, time, numpy as np
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
from scipy.special import jv
import method_b_esm as b, method_b_anyroom as A, fem_gt
from geometry_sdf import SDFGeometry, sdf_shoebox
from corner_basis import solve_esm_aug, corner_bases_from_sdf
from skfem import Basis, ElementTriP2

OUT = sys.argv[1]; RES = {}
import os
if os.path.exists(f"{OUT}/extra_experiments.json"): RES = json.load(open(f"{OUT}/extra_experiments.json"))
SKIP = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set()
def save(): json.dump(RES, open(f"{OUT}/extra_experiments.json", "w"), indent=1)
def log(s): print(s, flush=True)

# ---------- helpers ----------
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
GEO["shoebox"] = SDFGeometry(sdf_shoebox(4, 6), (0, 0, 4, 6))
SRC = {"lroom": (1.3, 2.1), "pillar": (1.3, 2.1), "shoebox": (1.3, 2.1)}

def truth(room, cfg, pin, mics):
    """(p_gt on pin, p_refl_gt on pin, clean p at mics). shoebox: image sources; others: FEM h=0.02."""
    src = np.array([cfg.src])
    if room == "shoebox":
        Zimg = b.image_sources(cfg)
        p_gt = b.gt_total(pin, cfg, Zimg); p_mic = b.gt_total(mics, cfg, Zimg)
        return p_gt, p_gt - cfg.beta_true*b.G(pin, src, cfg.k)[:, 0], p_mic
    u = fem_u(room, 0.02, cfg.k, cfg.src, cfg.beta_imp); _, basis = mesh_basis(room, 0.02)
    pr = basis.probes(pin.T) @ u
    p_mic = np.zeros(0, complex) if len(mics) == 0 else cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + basis.probes(mics.T) @ u
    return cfg.beta_true*b.G(pin, src, cfg.k)[:, 0] + pr, pr, p_mic

def setup(room, cfg):
    geo = GEO[room]; lam = cfg.wavelength
    Zes, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam)
    col, ncol = geo.level_set(0.0, cfg.col_spacing_frac*lam)
    colH, ncolH = geo.level_set(0.0, cfg.col_spacing_frac*lam, stagger=0.5)
    extra = corner_bases_from_sdf(geo, cfg.k, 2)
    pts, shp, inside = geo.eval_grid(cfg.grid_h); pin = pts[inside]
    return geo, Zes, col, ncol, colH, ncolH, extra, pin

def noisy(cfg, p_mic, rng):
    ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
    return p_mic + ns/np.sqrt(2)*(rng.standard_normal(len(p_mic)) + 1j*rng.standard_normal(len(p_mic)))

def proposed(cfg, room, mics, p_obs, S, use_bc=True, w_bc=None, lam_reg=None):
    geo, Zes, col, ncol, colH, ncolH, extra, pin = S
    c = dataclasses.replace(cfg, use_bc_rows=use_bc, compute_cond=False,
                            w_bc=cfg.w_bc if w_bc is None else w_bc, lam_reg=cfg.lam_reg if lam_reg is None else lam_reg)
    t0 = time.time(); est, est_grad, beta_hat, _ = solve_esm_aug(c, mics, p_obs, Zes, col, ncol, extra); tB = time.time() - t0
    return est, beta_hat, tB

def kernel_interp(cfg, mics, p_obs, pin, lams=(1e-8, 1e-6, 1e-4, 1e-2, 1e0)):
    """Helmholtz-constrained kernel ridge regression (2D kernel J0(k d)) + known-position direct term with unknown beta.
    Returns dict lam -> (p_est on pin, beta_hat). Regularisation scaled by trace(K)/M."""
    src = np.array([cfg.src]); k = cfg.k
    K = jv(0, k*np.linalg.norm(mics[:, None, :] - mics[None, :, :], axis=-1))
    g = b.G(mics, src, k)[:, 0]
    Kp = jv(0, k*np.linalg.norm(pin[:, None, :] - mics[None, :, :], axis=-1))
    gp = b.G(pin, src, k)[:, 0]
    Amat = np.concatenate([K, g[:, None]], axis=1); M = len(mics); sc = np.trace(K).real/M
    out = {}
    for lam in lams:
        D = np.diag(np.r_[np.full(M, lam*sc), 1e-12])
        x = np.linalg.solve(Amat.conj().T @ Amat + D, Amat.conj().T @ p_obs)
        out[lam] = (Kp @ x[:M] + gp*x[M], x[M])
    return out

def nm(est, ref, mask=None):
    return float(b.nmse_db(est[mask], ref[mask])) if mask is not None else float(b.nmse_db(est, ref))

# ===================== 1+2: baselines and regularisation (shoebox, L-room), M sweep =====================
log("== EXP1: kernel interpolation vs ESM(no BC, best lam) vs proposed, random mics, 5 seeds ==")
Ms = [2, 4, 8, 16, 32, 64]; seeds = range(5); lam_grid = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e0)
RES.setdefault("exp1", {})
for room in ([] if "exp1" in SKIP else ("shoebox", "lroom")):
    cfg = dataclasses.replace(b.Config(), src=SRC[room], es_spacing_frac=1/4, col_spacing_frac=1/5)
    S = setup(room, cfg); geo, Zes, col, ncol, colH, ncolH, extra, pin = S
    src = np.array(cfg.src); mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius
    RES["exp1"][room] = {}
    for M in Ms:
        rows = {"kernel_best": [], "kernel_lam1e-4": [], "esm_nobc_best": [], "esm_nobc_default": [], "proposed": [], "proposed_beta_err": []}
        for s in seeds:
            rng = np.random.default_rng(s); c = dataclasses.replace(cfg, M=M, seed=s)
            mics = geo.sample_interior(M, rng, margin=c.mic_margin, avoid=src, avoid_r=c.mic_margin)
            p_gt, p_refl_gt, p_mic = truth(room, c, pin, mics); p_obs = noisy(c, p_mic, rng)
            ki = kernel_interp(c, mics, p_obs, pin)
            rows["kernel_best"].append(min(nm(v[0], p_gt, mask) for v in ki.values())); rows["kernel_lam1e-4"].append(nm(ki[1e-4][0], p_gt, mask))
            vals = []
            for lr in lam_grid:
                est, bh, _ = proposed(c, room, mics, p_obs, S, use_bc=False, lam_reg=lr); vals.append(nm(est(pin), p_gt, mask))
            rows["esm_nobc_best"].append(min(vals)); rows["esm_nobc_default"].append(vals[lam_grid.index(1e-8)])
            est, bh, tB = proposed(c, room, mics, p_obs, S); rows["proposed"].append(nm(est(pin), p_gt, mask)); rows["proposed_beta_err"].append(float(abs(bh - 1)))
        RES["exp1"][room][M] = {k_: [float(v) for v in vv] for k_, vv in rows.items()}
        log(f"  {room:8s} M={M:2d}: kernel(best lam) {np.median(rows['kernel_best']):7.2f} | kernel(lam 1e-4) {np.median(rows['kernel_lam1e-4']):7.2f} | ESM noBC best-lam {np.median(rows['esm_nobc_best']):7.2f} | ESM noBC default {np.median(rows['esm_nobc_default']):7.2f} | proposed {np.median(rows['proposed']):7.2f} dB (beta err med {np.median(rows['proposed_beta_err']):.3f})")
    save()

log("== EXP2: sensitivity of the proposed method to w_bc and lam_reg (L-room, M=10, 5 seeds, median NMSE_total) ==")
room = "lroom"; cfg = dataclasses.replace(b.Config(), src=SRC[room], M=10, es_spacing_frac=1/4, col_spacing_frac=1/5)
S = setup(room, cfg); geo, Zes, col, ncol, colH, ncolH, extra, pin = S; src = np.array(cfg.src); mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius
data = []
for s in ([] if "exp2" in SKIP else seeds):
    rng = np.random.default_rng(s); c = dataclasses.replace(cfg, seed=s)
    mics = geo.sample_interior(10, rng, margin=c.mic_margin, avoid=src, avoid_r=c.mic_margin)
    p_gt, _, p_mic = truth(room, c, pin, mics); data.append((c, mics, noisy(c, p_mic, rng), p_gt))
RES.setdefault("exp2", {"w_bc": {}, "lam_reg": {}})
for w in ([] if "exp2" in SKIP else (0.1, 0.3, 1.0, 3.0, 10.0)):
    v = [nm(proposed(c, room, mics, p_obs, S, w_bc=w)[0](pin), p_gt, mask) for c, mics, p_obs, p_gt in data]
    RES["exp2"]["w_bc"][w] = v; log(f"  w_bc={w:5.1f}: median {np.median(v):7.2f} dB  seeds " + " ".join(f"{x:6.1f}" for x in v))
for lr in ([] if "exp2" in SKIP else (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)):
    v = [nm(proposed(c, room, mics, p_obs, S, lam_reg=lr)[0](pin), p_gt, mask) for c, mics, p_obs, p_gt in data]
    RES["exp2"]["lam_reg"][lr] = v; log(f"  lam_reg={lr:8.0e}: median {np.median(v):7.2f} dB  seeds " + " ".join(f"{x:6.1f}" for x in v))
save()

# ===================== 3: mic sweep in L-room and pillar =====================
log("== EXP3: mic-count sweep, random mics, with/without BC rows, L-room and pillar (paper defaults), 5 seeds ==")
RES["exp3"] = {}
for room in ("lroom", "pillar"):
    cfg = dataclasses.replace(b.Config(), src=SRC[room], es_spacing_frac=1/4, col_spacing_frac=1/5)
    S = setup(room, cfg); geo, Zes, col, ncol, colH, ncolH, extra, pin = S; src = np.array(cfg.src); mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius
    # BVP floor
    cb = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True, compute_cond=False)
    p_gt, p_refl_gt, _ = truth(room, cb, pin, np.zeros((0, 2)))
    est, _, _ = proposed(cb, room, np.zeros((0, 2)), np.zeros(0), S)
    floor = nm(est(pin), p_gt, mask); RES["exp3"][room] = {"bvp_floor": floor}; log(f"  {room}: BVP floor (no mics, known beta) = {floor:.2f} dB")
    for M in [2, 4, 8, 16, 32]:
        rb, rn, be = [], [], []
        for s in seeds:
            rng = np.random.default_rng(s); c = dataclasses.replace(cfg, M=M, seed=s)
            mics = geo.sample_interior(M, rng, margin=c.mic_margin, avoid=src, avoid_r=c.mic_margin)
            p_gt, _, p_mic = truth(room, c, pin, mics); p_obs = noisy(c, p_mic, rng)
            est, bh, _ = proposed(c, room, mics, p_obs, S); rb.append(nm(est(pin), p_gt, mask)); be.append(float(abs(bh-1)))
            est, _, _ = proposed(c, room, mics, p_obs, S, use_bc=False); rn.append(nm(est(pin), p_gt, mask))
        RES["exp3"][room][M] = {"bc": rb, "nobc": rn, "beta_err": be}
        log(f"  {room:7s} M={M:2d}: +BC median {np.median(rb):7.2f} [{min(rb):6.1f},{max(rb):6.1f}]  noBC median {np.median(rn):7.2f}  beta_err med {np.median(be):.3f}")
    save()

# ===================== 4: medium-loss sweep, L-room =====================
log("== EXP4: medium loss sweep, L-room, BVP mode and M=10 (seed 0) ==")
RES["exp4"] = {}
for loss in (0.001, 0.003, 0.01, 0.03, 0.1):
    cfg = dataclasses.replace(b.Config(), src=SRC["lroom"], loss=loss, M=10, es_spacing_frac=1/4, col_spacing_frac=1/5)
    S = setup("lroom", cfg); geo, Zes, col, ncol, colH, ncolH, extra, pin = S; src = np.array(cfg.src); mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius
    cb = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
    p_gt, p_refl_gt, _ = truth("lroom", cb, pin, np.zeros((0, 2)))
    est, _, _ = proposed(cb, "lroom", np.zeros((0, 2)), np.zeros(0), S); bvp = nm(est(pin, with_direct=False), p_refl_gt)
    rng = np.random.default_rng(0); mics = geo.sample_interior(10, rng, margin=cfg.mic_margin, avoid=src, avoid_r=cfg.mic_margin)
    p_gt, _, p_mic = truth("lroom", cfg, pin, mics); p_obs = noisy(cfg, p_mic, rng)
    est, bh, _ = proposed(cfg, "lroom", mics, p_obs, S); e10 = nm(est(pin), p_gt, mask)
    ratio = float(np.sqrt(np.mean(np.abs(p_refl_gt)**2)/np.mean(np.abs(p_gt - p_refl_gt)**2)))
    RES["exp4"][loss] = {"bvp_refl": bvp, "M10_total": e10, "beta_err": float(abs(bh-1)), "refl_over_direct_rms": ratio}
    log(f"  loss={loss:6.3f} (Q~{1/(2*loss):5.0f}): BVP refl {bvp:7.2f} dB | M=10 total {e10:7.2f} dB beta_err {abs(bh-1):.3f} | rms refl/direct {ratio:.2f}")
save()

# ===================== 5: frequency sweep, L-room =====================
log("== EXP5: frequency sweep, L-room, BVP reflected NMSE and M=10 total NMSE (seed 0), FEM h=0.02 ==")
RES["exp5"] = {}
for f in range(400, 1201, 100):
    cfg = dataclasses.replace(b.Config(), src=SRC["lroom"], f=float(f), M=10, es_spacing_frac=1/4, col_spacing_frac=1/5)
    S = setup("lroom", cfg); geo, Zes, col, ncol, colH, ncolH, extra, pin = S; src = np.array(cfg.src); mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius
    cb = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
    p_gt, p_refl_gt, _ = truth("lroom", cb, pin, np.zeros((0, 2)))
    est, _, _ = proposed(cb, "lroom", np.zeros((0, 2)), np.zeros(0), S); bvp = nm(est(pin, with_direct=False), p_refl_gt)
    rng = np.random.default_rng(0); mics = geo.sample_interior(10, rng, margin=cfg.mic_margin, avoid=src, avoid_r=cfg.mic_margin)
    p_gt, _, p_mic = truth("lroom", cfg, pin, mics); p_obs = noisy(cfg, p_mic, rng)
    est, bh, tB = proposed(cfg, "lroom", mics, p_obs, S); e10 = nm(est(pin), p_gt, mask)
    RES["exp5"][f] = {"bvp_refl": bvp, "M10_total": e10, "beta_err": float(abs(bh-1)), "B": int(len(Zes)), "Nc": int(len(col)), "t_B_ms": tB*1e3}
    log(f"  f={f:5d} Hz (lambda/h={cfg.wavelength/0.02:4.1f}): BVP refl {bvp:7.2f} dB | M=10 total {e10:7.2f} dB beta_err {abs(bh-1):.3f} | B={len(Zes)} Nc={len(col)} t_B {tB*1e3:.0f} ms")
save()

# ===================== 6: 20-configuration generalisation, pillar =====================
log("== EXP6: 20 random source/mic configurations, pillar room, M=10, paper defaults ==")
cfg0 = dataclasses.replace(b.Config(), src=SRC["pillar"], M=10, es_spacing_frac=1/4, col_spacing_frac=1/5)
S = setup("pillar", cfg0); geo, Zes, col, ncol, colH, ncolH, extra, pin = S
rng = np.random.default_rng(123); rows = []
mesh, basis = mesh_basis("pillar", 0.02); P_grid = basis.probes(pin.T)
for trial in range(20):
    src = geo.sample_interior(1, rng, margin=0.5)[0]; cfg = dataclasses.replace(cfg0, src=tuple(src), seed=trial)
    mics = geo.sample_interior(10, rng, margin=cfg.mic_margin, avoid=src, avoid_r=cfg.mic_margin)
    t0 = time.time(); fem = fem_gt.FemRoom(mesh, cfg.k, cfg.src, cfg.beta_true); t_fem = time.time() - t0
    p_refl_gt = P_grid @ fem.u; p_gt = cfg.beta_true*b.G(pin, np.array([cfg.src]), cfg.k)[:, 0] + p_refl_gt
    p_mic = cfg.beta_true*b.G(mics, np.array([cfg.src]), cfg.k)[:, 0] + basis.probes(mics.T) @ fem.u; p_obs = noisy(cfg, p_mic, rng)
    est, bh, tB = proposed(cfg, "pillar", mics, p_obs, S); mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius
    r = dict(trial=trial, src=list(map(float, src)), NMSE_total=nm(est(pin), p_gt, mask), NMSE_refl=nm(est(pin, with_direct=False), p_refl_gt), beta_err=float(abs(bh-1)), t_fem=t_fem, t_B=tB)
    rows.append(r); log(f"  trial {trial:2d} src=({src[0]:.2f},{src[1]:.2f}): total {r['NMSE_total']:7.2f} refl {r['NMSE_refl']:7.2f} beta_err {r['beta_err']:.3f} t_FEM {t_fem:.1f}s t_B {tB*1e3:.0f}ms")
a = lambda k: np.array([r[k] for r in rows]); RES["exp6"] = rows
log(f"  pillar 20 configs: total median {np.median(a('NMSE_total')):.2f} [{a('NMSE_total').min():.1f},{a('NMSE_total').max():.1f}] | refl median {np.median(a('NMSE_refl')):.2f} | beta_err max {a('beta_err').max():.3f} | t_B median {np.median(a('t_B'))*1e3:.1f} ms | FEM median {np.median(a('t_fem')):.1f} s")
save()

# ===================== 7: admittance sweep, pillar (and L-room for reference), BVP mode, loss 0.001 =====================
log("== EXP7: wall admittance sweep, BVP reflected NMSE, loss=0.001, pillar and L-room ==")
RES["exp7"] = {}
for room in ("pillar", "lroom"):
    RES["exp7"][room] = {}
    for eta in (0.0, 0.02, 0.05, 0.1, 0.2, 0.4):
        cfg = dataclasses.replace(b.Config(), src=SRC[room], loss=0.001, beta_imp=eta, use_obs_rows=False, known_strength=True, es_spacing_frac=1/4, col_spacing_frac=1/5)
        S = setup(room, cfg); geo, Zes, col, ncol, colH, ncolH, extra, pin = S
        p_gt, p_refl_gt, _ = truth(room, cfg, pin, np.zeros((0, 2)))
        est, _, _ = proposed(cfg, room, np.zeros((0, 2)), np.zeros(0), S); v = nm(est(pin, with_direct=False), p_refl_gt)
        alpha = 1 - abs((1 - eta)/(1 + eta))**2
        RES["exp7"][room][eta] = {"bvp_refl": v, "alpha_normal": alpha}
        log(f"  {room:7s} eta={eta:4.2f} (alpha_n={alpha:.2f}): BVP refl {v:7.2f} dB")
save()
log("ALL DONE")

# Re-run the 20-configuration L-room experiment: (a) code defaults (reproduce), (b) paper defaults (es l/4, col l/5) + auto corner detection.
import sys, dataclasses, json, time, numpy as np
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b, method_b_lroom as L, fem_gt
from corner_basis import CornerBasis, solve_esm_aug, corner_bases_from_sdf
from skfem import Basis, ElementTriP2

def run(es, col, auto_corner, label, n=20, M=10, h=0.02):
    room = L.LRoom(fem_h=h, n_corner=2)
    cfg0 = dataclasses.replace(b.Config(), M=M, es_spacing_frac=es, col_spacing_frac=col)
    lam = cfg0.wavelength; geo = L.setup(cfg0, room); rng = np.random.default_rng(123)
    t0 = time.time()
    Zes, _ = geo.level_set(cfg0.delta_frac*lam, cfg0.es_spacing_frac*lam)
    colp, ncol = geo.level_set(0.0, cfg0.col_spacing_frac*lam)
    colH, ncolH = geo.level_set(0.0, cfg0.col_spacing_frac*lam, stagger=0.5)
    extra = corner_bases_from_sdf(geo, cfg0.k, 2) if auto_corner else CornerBasis((room.cx, room.cy), np.pi/2, 1.5*np.pi, cfg0.k, 2)
    t_geom = time.time() - t0
    pts, shp, inside = geo.eval_grid(cfg0.grid_h); pin = pts[inside]
    mesh = fem_gt.tensor_mesh(room.Lx, room.Ly, room.fem_h, cutout=(room.cx, room.cy)); basis = Basis(mesh, ElementTriP2())
    P_grid = basis.probes(pin.T)
    rows = []
    for trial in range(n):
        src = geo.sample_interior(1, rng, margin=0.5)[0]
        cfg = dataclasses.replace(cfg0, src=tuple(src), seed=trial, compute_cond=False)
        mics = geo.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=src, avoid_r=cfg.mic_margin)
        fem = fem_gt.FemRoom(mesh, cfg.k, cfg.src, cfg.beta_true)
        p_refl_gt = P_grid @ fem.u
        p_gt = cfg.beta_true*b.G(pin, np.array([cfg.src]), cfg.k)[:, 0] + p_refl_gt
        p_mic = cfg.beta_true*b.G(mics, np.array([cfg.src]), cfg.k)[:, 0] + basis.probes(mics.T) @ fem.u
        sig = np.sqrt(np.mean(np.abs(p_mic)**2)); ns = sig*10**(-cfg.snr_db/20)
        p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
        t0 = time.time(); est, est_grad, beta_hat, _ = solve_esm_aug(cfg, mics, p_obs, Zes, colp, ncol, extra); t_B = time.time() - t0
        p_est = est(pin); p_er = est(pin, with_direct=False); mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius
        rows.append(dict(NMSE_total=float(b.nmse_db(p_est[mask], p_gt[mask])), NMSE_refl=float(b.nmse_db(p_er, p_refl_gt)),
                         beta_err=float(abs(beta_hat - cfg.beta_true)), BC_res=float(b.bc_residual(cfg, colH, ncolH, est, est_grad)), t_B=t_B))
    a = lambda k: np.array([r[k] for r in rows])
    print(f"[{label}] B={len(Zes)} Nc={len(colp)} geom {t_geom:.2f}s | NMSE_total median {np.median(a('NMSE_total')):.2f} [{a('NMSE_total').min():.1f},{a('NMSE_total').max():.1f}] | "
          f"NMSE_refl median {np.median(a('NMSE_refl')):.2f} [{a('NMSE_refl').min():.1f},{a('NMSE_refl').max():.1f}] | beta_err median {np.median(a('beta_err')):.4f} max {a('beta_err').max():.4f} | "
          f"BC_res median {np.median(a('BC_res')):.4f} | t_B median {np.median(a('t_B'))*1e3:.1f} ms", flush=True)
    json.dump(rows, open(f"{sys.argv[1]}/gen_{label}.json", "w"), indent=1)

run(1/3, 1/4, False, "code_default_es3_col4_fixedcorner")
run(1/4, 1/5, True,  "paper_default_es4_col5_autocorner")

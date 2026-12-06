# =============================================================================
# Configuration generalization on the L-shaped room (Prof. Yoshii's request):
# same room, random SOURCE position and random MIC positions per trial.
# Method B re-solves in closed form per configuration (no training).
# Reports accuracy distribution and per-configuration wall-clock:
#   FEM (reference solve for that source)  vs  Method B (geometry cached).
# Run: uv run --with numpy --with scipy --with matplotlib --with scikit-fem python exp_generalization.py [--n 20] [--M 10]
# =============================================================================
import argparse, dataclasses, json, time
import numpy as np
import method_b_esm as b
import method_b_lroom as L
import fem_gt
from corner_basis import CornerBasis, solve_esm_aug
from skfem import Basis, ElementTriP2

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--M", type=int, default=10)
ap.add_argument("--h", type=float, default=0.02)
args = ap.parse_args()

room = L.LRoom(fem_h=args.h, n_corner=2)
cfg0 = dataclasses.replace(b.Config(), M=args.M)
lam = cfg0.wavelength
geo = L.setup(cfg0, room)
rng = np.random.default_rng(123)

# geometry (independent of source/mics) -> built once
t0 = time.time()
Zes, _ = geo.level_set(cfg0.delta_frac*lam, cfg0.es_spacing_frac*lam)
col, ncol = geo.level_set(0.0, cfg0.col_spacing_frac*lam)
colH, ncolH = geo.level_set(0.0, cfg0.col_spacing_frac*lam, stagger=0.5)
t_geom = time.time() - t0
pts, shp, inside = geo.eval_grid(cfg0.grid_h); pin = pts[inside]
mesh = fem_gt.tensor_mesh(room.Lx, room.Ly, room.fem_h, cutout=(room.cx, room.cy))
basis = Basis(mesh, ElementTriP2())
P_grid = basis.probes(pin.T)
print(f"geometry from SDF: {t_geom:.2f}s  (B={len(Zes)}, Nc={len(col)});  FEM mesh ndof={basis.N}", flush=True)

rows = []
for trial in range(args.n):
    src = geo.sample_interior(1, rng, margin=0.5)[0]           # random source, >=0.5 m from walls
    cfg = dataclasses.replace(cfg0, src=tuple(src), seed=trial)
    mics = geo.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=src, avoid_r=cfg.mic_margin)
    # --- reference: FEM for this source ---
    t0 = time.time()
    fem = fem_gt.FemRoom(mesh, cfg.k, cfg.src, cfg.beta_true)
    t_fem = time.time() - t0
    p_refl_gt = P_grid @ fem.u
    p_gt = cfg.beta_true*b.G(pin, np.array([cfg.src]), cfg.k)[:, 0] + p_refl_gt
    p_mic = cfg.beta_true*b.G(mics, np.array([cfg.src]), cfg.k)[:, 0] + basis.probes(mics.T) @ fem.u
    sig = np.sqrt(np.mean(np.abs(p_mic)**2)); ns = sig*10**(-cfg.snr_db/20)
    p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
    # --- Method B: closed form for this configuration ---
    extra = CornerBasis((room.cx, room.cy), np.pi/2, 1.5*np.pi, cfg.k, room.n_corner)
    cfgB = dataclasses.replace(cfg, compute_cond=False)
    t0 = time.time()
    est, est_grad, beta_hat, _ = solve_esm_aug(cfgB, mics, p_obs, Zes, col, ncol, extra)
    t_B = time.time() - t0
    p_est = est(pin); p_er = est(pin, with_direct=False)
    mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius
    r = dict(trial=trial, src=list(map(float, src)),
             NMSE_total=float(b.nmse_db(p_est[mask], p_gt[mask])),
             NMSE_refl=float(b.nmse_db(p_er, p_refl_gt)),
             beta_err=float(abs(beta_hat - cfg.beta_true)),
             BC_res=float(b.bc_residual(cfg, colH, ncolH, est, est_grad)),
             t_fem=t_fem, t_B=t_B)
    rows.append(r)
    print(f"  trial {trial:2d} src=({src[0]:.2f},{src[1]:.2f}): NMSE_total={r['NMSE_total']:7.2f}  refl={r['NMSE_refl']:7.2f}  "
          f"beta_err={r['beta_err']:.3f}  t_FEM={t_fem:5.1f}s  t_B={t_B*1e3:6.1f}ms", flush=True)

json.dump(rows, open("results/generalization_lroom.json", "w"), indent=1)
a = lambda k: np.array([r[k] for r in rows])
print("\n=== L-room, random source + mics, n=%d, M=%d ===" % (args.n, args.M))
print(f"  NMSE_total : median {np.median(a('NMSE_total')):7.2f}  [{a('NMSE_total').min():6.1f}, {a('NMSE_total').max():6.1f}] dB")
print(f"  NMSE_refl  : median {np.median(a('NMSE_refl')):7.2f}  [{a('NMSE_refl').min():6.1f}, {a('NMSE_refl').max():6.1f}] dB")
print(f"  beta_err   : median {np.median(a('beta_err')):.4f}  max {a('beta_err').max():.4f}")
print(f"  time/config: FEM {np.median(a('t_fem')):.1f} s   Method B {np.median(a('t_B'))*1e3:.1f} ms   (geometry once: {t_geom:.2f}s)")

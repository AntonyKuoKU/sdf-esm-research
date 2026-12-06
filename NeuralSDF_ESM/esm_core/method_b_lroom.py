# =============================================================================
# Method B on an L-shaped room (no analytic modes, no image sources):
#   geometry  : SDF only (geometry_sdf.SDFGeometry)
#   GT        : FEM reflected field (fem_gt.FemRoom), direct field analytic
#   solver    : method_b_esm.solve_esm unchanged
# Run: uv run --with numpy --with scipy --with matplotlib --with scikit-fem python method_b_lroom.py [--h 0.02] [--f 1000] [--M 10]
# =============================================================================
import argparse, dataclasses, hashlib, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import method_b_esm as b
from geometry_sdf import SDFGeometry, sdf_lroom
import fem_gt
from corner_basis import CornerBasis, solve_esm_aug

CACHE = Path("cache"); CACHE.mkdir(exist_ok=True)
FIGS = Path("figs"); FIGS.mkdir(exist_ok=True)


@dataclasses.dataclass
class LRoom:
    Lx: float = 4.0
    Ly: float = 6.0
    cx: float = 2.0      # corner {x>cx, y>cy} removed
    cy: float = 3.0
    fem_h: float = 0.02
    n_corner: int = 2    # wedge terms at the reentrant corner (0 = plain ESM)


def setup(cfg: b.Config, room: LRoom):
    geo = SDFGeometry(sdf_lroom(room.Lx, room.Ly, room.cx, room.cy), (0, 0, room.Lx, room.Ly))
    return geo


def fem_cached(cfg: b.Config, room: LRoom, pts):
    key = f"L_{room.Lx}_{room.Ly}_{room.cx}_{room.cy}_{room.fem_h}_{cfg.f}_{cfg.loss}_{cfg.src}_{cfg.grid_h}_{cfg.beta_imp}"
    fp = CACHE / f"femL_{hashlib.md5(key.encode()).hexdigest()[:12]}.npz"
    if fp.exists():
        d = np.load(fp); return d["p_refl"], d["u"], int(d["ndof"])
    t0 = time.time()
    mesh = fem_gt.tensor_mesh(room.Lx, room.Ly, room.fem_h, cutout=(room.cx, room.cy))
    fem = fem_gt.FemRoom(mesh, cfg.k, cfg.src, cfg.beta_true, beta_imp=cfg.beta_imp)
    p_refl = fem.reflected(pts)
    print(f"  FEM: ndof={fem.ndof}, {time.time()-t0:.0f}s", flush=True)
    np.savez(fp, p_refl=p_refl, u=fem.u, ndof=fem.ndof)
    return p_refl, fem.u, fem.ndof


def run(cfg: b.Config, room: LRoom, verbose=True, make_plots=True, tag=""):
    rng = np.random.default_rng(cfg.seed)
    lam = cfg.wavelength
    geo = setup(cfg, room)
    src = np.array([cfg.src])
    assert geo.inside(src)[0], "source must be inside the room"

    # geometry from the SDF only
    Zes, _      = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam)
    col, ncol   = geo.level_set(0.0, cfg.col_spacing_frac*lam)
    colH, ncolH = geo.level_set(0.0, cfg.col_spacing_frac*lam, stagger=0.5)
    mics = geo.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=src[0], avoid_r=cfg.mic_margin)

    # evaluation grid + FEM ground truth (reflected part; direct is analytic)
    pts, shp, inside = geo.eval_grid(cfg.grid_h)
    pin = pts[inside]
    p_refl_gt, u_fem, ndof = fem_cached(cfg, room, pin)
    g_direct = cfg.beta_true*b.G(pin, src, cfg.k)[:, 0]
    p_gt = g_direct + p_refl_gt

    # observations: FEM GT at the mics (rebuild a FemRoom only if needed)
    mesh = fem_gt.tensor_mesh(room.Lx, room.Ly, room.fem_h, cutout=(room.cx, room.cy))
    from skfem import Basis, ElementTriP2
    basis = Basis(mesh, ElementTriP2())
    p_mic_clean = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + basis.probes(mics.T) @ u_fem
    sig = np.sqrt(np.mean(np.abs(p_mic_clean)**2)); ns = sig*10**(-cfg.snr_db/20)
    p_obs = p_mic_clean + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))

    # solve: Method B rows + (optional) exact wedge functions at the reentrant
    # corner, whose position/angle follow from the SDF-defined geometry
    extra = CornerBasis((room.cx, room.cy), np.pi/2, 1.5*np.pi, cfg.k, room.n_corner) \
        if room.n_corner > 0 else None
    est, est_grad, beta_hat, diag = solve_esm_aug(cfg, mics, p_obs, Zes, col, ncol, extra)
    p_est = est(pin)
    p_est_refl = est(pin, with_direct=False)
    mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius

    metrics = {
        "NMSE_refl_dB":  b.nmse_db(p_est_refl, p_refl_gt),
        "NMSE_total_dB": b.nmse_db(p_est[mask], p_gt[mask]),
        "beta_err":      abs(beta_hat - cfg.beta_true),
        "BC_res_est":    b.bc_residual(cfg, colH, ncolH, est, est_grad),
        "cond": diag["cond"], "B": diag["n_es"], "n_corner": diag["n_extra"],
        "Nc": diag["n_col"], "M": cfg.M, "fem_ndof": ndof,
    }
    if verbose:
        print(f"--- Method B, L-room (f={cfg.f:.0f} Hz, M={cfg.M}, obs={cfg.use_obs_rows}, "
              f"bc={cfg.use_bc_rows}, known_beta={cfg.known_strength}) ---")
        for k_, v in metrics.items():
            print(f"  {k_:14s}: {v:.4g}" if isinstance(v, float) else f"  {k_:14s}: {v}")
    if make_plots:
        plot(cfg, room, geo, pts, shp, inside, p_gt, p_est, mics, Zes, tag)
    return metrics


def plot(cfg, room, geo, pts, shp, inside, p_gt, p_est, mics, Zes, tag=""):
    def full(v):
        z = np.full(len(pts), np.nan + 0j); z[inside] = v; return z
    err = np.abs(full(p_est) - full(p_gt))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    ext = [0, room.Lx, 0, room.Ly]; vmax = np.percentile(np.abs(p_gt.real), 99)
    for ax, z, ttl, cm, vv in [
        (axes[0], full(p_gt).real.reshape(shp), "Ground truth (FEM)  Re(p)", "RdBu_r", vmax),
        (axes[1], full(p_est).real.reshape(shp), "ESM estimate  Re(p)", "RdBu_r", vmax),
        (axes[2], np.log10(err + 1e-12).reshape(shp), "log10 |error|", "magma", None)]:
        im = ax.imshow(z, origin="lower", extent=ext, cmap=cm, vmin=None if vv is None else -vv, vmax=vv)
        ax.plot(*np.array(cfg.src), marker="*", ms=14, c="k")
        if cfg.use_obs_rows:
            ax.scatter(mics[:, 0], mics[:, 1], marker="x", c="k", s=40)
        ax.scatter(Zes[:, 0], Zes[:, 1], s=4, c="tab:green")
        ax.set_title(ttl); ax.set_xlim(-0.5, room.Lx + 0.5); ax.set_ylim(-0.5, room.Ly + 0.5)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fp = FIGS / f"method_b_lroom{('_' + tag) if tag else ''}.png"
    fig.savefig(fp, dpi=150); print(f"  figure -> {fp}"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=float, default=0.02)
    ap.add_argument("--f", type=float, default=1000.0)
    ap.add_argument("--M", type=int, default=10)
    ap.add_argument("--src", type=float, nargs=2, default=[1.3, 2.1])
    ap.add_argument("--n_corner", type=int, default=2)
    args = ap.parse_args()
    room = LRoom(fem_h=args.h, n_corner=args.n_corner)
    cfg = dataclasses.replace(b.Config(), f=args.f, M=args.M, src=tuple(args.src))
    print(f"lambda = {cfg.wavelength:.3f} m, FEM h = {room.fem_h} ({cfg.wavelength/room.fem_h:.0f} elem/lambda)")
    m0 = run(dataclasses.replace(cfg, use_obs_rows=False, known_strength=True), room, tag="bc_only")
    m1 = run(cfg, room, tag="default")
    m2 = run(dataclasses.replace(cfg, use_bc_rows=False), room, tag="no_bc")
    print("\n=== L-room summary (NMSE_total / NMSE_refl, dB) ===")
    for n, m in (("BC only (BVP)", m0), ("mics + BC", m1), ("mics only", m2)):
        print(f"  {n:16s}: {m['NMSE_total_dB']:7.2f} / {m['NMSE_refl_dB']:7.2f}")

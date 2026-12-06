# %% [markdown]
# =============================================================================
# Method B — Equivalent-Source closed-form BC solver (2D shoebox, known source)
# =============================================================================
# ICASSP sprint / Stage 1.5b skeleton.
#
# Pipeline:
#   [1] Ground truth : image-source method (rigid shoebox, slightly lossy medium
#                      so the image sum converges absolutely; GT is numerically
#                      exact for the SAME lossy wavenumber used by the solver)
#   [2] Geometry     : analytic SDF of the shoebox -> BC collocation points +
#                      outward normals (+ held-out set), equivalent sources on
#                      the offset level set {phi = +delta}
#   [3] Observations : M random mics + complex Gaussian noise (given SNR)
#   [4] Solver       : one weighted, Tikhonov-regularized least-squares system
#                        rows = [observation rows ; w_bc * BC rows]
#                        unknowns = [gamma (B equiv. sources) ; beta (source amp)]
#                      -> closed form, no training, differentiable if needed
#   [5] Evaluation   : NMSE (reflected / total-masked), BC residual on HELD-OUT
#                      collocation points ("physics test error"), cond number
#
# Estimation framing: source POSITION known, complex AMPLITUDE beta unknown
# (realistic: you know where the loudspeaker is, not its exact complex gain).
# Set cfg.known_strength=True to switch to the pure boundary-value-problem mode.
#
# Run:  python method_b_esm.py          (or open as cells in VS Code / Jupyter)
# Deps: numpy, scipy, matplotlib
# =============================================================================

# %% Imports & config
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
from scipy.special import hankel1
import matplotlib.pyplot as plt

CACHE = Path("cache"); CACHE.mkdir(exist_ok=True)
FIGS  = Path("figs");  FIGS.mkdir(exist_ok=True)


@dataclass
class Config:
    # room / medium
    Lx: float = 4.0
    Ly: float = 6.0
    c:  float = 343.0
    f:  float = 1000.0
    loss: float = 0.01          # k = k0*(1+1j*loss); makes image sum converge
    beta_imp: float = 0.0       # specific wall admittance, >0 absorbing (0 = rigid)
    # source (position KNOWN)
    src: tuple = (1.30, 2.10)
    beta_true: complex = 1.0 + 0.0j
    known_strength: bool = False   # False: estimate beta from mics (linear unknown)
    # ground truth
    img_order: int = 15         # images: (2*order+1)^2 * 4 mirror combinations
    # observations
    M: int = 10
    snr_db: float = 30.0
    mic_margin: float = 0.40    # min distance from walls and from the source
    mic_mode: str = "random"    # "random": interior | "shell": inset perimeter
    mic_shell_inset: float = 0.15   # shell = rectangle inset by this (near-wall)
    compute_cond: bool = True   # cond(A) is an extra SVD; disable in sweeps
    # equivalent sources & collocation (fractions of wavelength)
    delta_frac: float = 0.25        # ES offset  delta = delta_frac * lambda
    es_spacing_frac: float = 1/3    # ES spacing along offset perimeter
    col_spacing_frac: float = 1/4   # collocation spacing on the wall
    w_bc: float = 1.0               # BC block weight (obs block weight = 1)
    lam_reg: float = 1e-8           # Tikhonov
    use_obs_rows: bool = True
    use_bc_rows: bool = True
    # evaluation
    grid_h: float = 0.04
    mask_radius: float = 0.25       # exclude disk around source in total-field NMSE
    seed: int = 0

    @property
    def k0(self):  return 2*np.pi*self.f/self.c
    @property
    def k(self):   return self.k0*(1 + 1j*self.loss)
    @property
    def wavelength(self): return self.c/self.f


# %% [1] Physics utilities -----------------------------------------------------
def G(r, z, k):
    """2D free-field Green's function (j/4)H0^(1)(k d).  r:(N,2), z:(B,2) -> (N,B)."""
    d = np.linalg.norm(r[:, None, :] - z[None, :, :], axis=-1)
    return 0.25j * hankel1(0, k*d)


def gradG(r, z, k):
    """Gradient wrt r. -> (N,B,2).  dG/dr = -(j/4) k H1(kd) (r-z)/d."""
    diff = r[:, None, :] - z[None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    coef = -0.25j * k * hankel1(1, k*d) / d
    return coef[..., None] * diff


def field_sum(r, Z, k, chunk=400):
    """sum_b G(r, Z_b) with chunking (memory-safe for thousands of sources)."""
    out = np.zeros(len(r), complex)
    for i in range(0, len(Z), chunk):
        out += G(r, Z[i:i+chunk], k).sum(axis=1)
    return out


def grad_field_sum(r, Z, k, chunk=400):
    out = np.zeros((len(r), 2), complex)
    for i in range(0, len(Z), chunk):
        out += gradG(r, Z[i:i+chunk], k).sum(axis=1)
    return out


def image_sources(cfg: Config):
    """Rigid-wall shoebox images: (2m Lx ± sx, 2n Ly ± sy), all amplitudes +1."""
    sx, sy = cfg.src
    m = np.arange(-cfg.img_order, cfg.img_order+1)
    Zs = []
    for mm in m:
        for nn in m:
            for ax in (+1, -1):
                for ay in (+1, -1):
                    Zs.append((2*mm*cfg.Lx + ax*sx, 2*nn*cfg.Ly + ay*sy))
    return np.array(Zs)                      # includes the true source (m=n=0,+,+)


def gt_total(pts, cfg: Config, Zimg=None):
    """GT total field  beta_true * sum_images G  (exact for rigid, lossy k)."""
    if Zimg is None:
        Zimg = image_sources(cfg)
    return cfg.beta_true * field_sum(pts, Zimg, cfg.k)


def gt_grad_total(pts, cfg: Config, Zimg=None):
    if Zimg is None:
        Zimg = image_sources(cfg)
    return cfg.beta_true * grad_field_sum(pts, Zimg, cfg.k)


# %% [2] Geometry: SDF, collocation, equivalent sources ------------------------
def sdf(r, cfg: Config):
    """Analytic SDF of the shoebox (negative inside). Zero level set = walls."""
    x, y = r[:, 0], r[:, 1]
    return -np.minimum.reduce([x, cfg.Lx - x, y, cfg.Ly - y])


def boundary_points(cfg: Config, spacing, offset=0.0, stagger=0.0):
    """Uniform points on the rectangle expanded outward by `offset`
    (= level set {phi = +offset}; offset=0 -> the wall itself).
    Returns positions (N,2) and OUTWARD unit normals (N,2).
    stagger in [0,1): shift by a fraction of one cell (held-out sets)."""
    x0, y0 = -offset, -offset
    x1, y1 = cfg.Lx + offset, cfg.Ly + offset
    edges = [((x0, y0), (x1, y0), ( 0, -1)),   # bottom
             ((x1, y0), (x1, y1), ( 1,  0)),   # right
             ((x1, y1), (x0, y1), ( 0,  1)),   # top
             ((x0, y1), (x0, y0), (-1,  0))]   # left
    P, N = [], []
    for (xa, ya), (xb, yb), n in edges:
        L = float(np.hypot(xb-xa, yb-ya))
        m = max(int(np.floor(L/spacing)), 1)
        t = ((np.arange(m) + 0.5 + stagger) % m) / m
        P.append(np.stack([xa + (xb-xa)*t, ya + (yb-ya)*t], axis=1))
        N.append(np.tile(np.array(n, float), (m, 1)))
    return np.concatenate(P), np.concatenate(N)


def sample_mics(cfg: Config, rng):
    if cfg.mic_mode == "shell":
        # M points equally spaced along the perimeter of the inset rectangle,
        # with a random start offset per seed
        d = cfg.mic_shell_inset
        x0, y0, x1, y1 = d, d, cfg.Lx - d, cfg.Ly - d
        Lxs, Lys = x1 - x0, y1 - y0
        Ptot = 2*(Lxs + Lys)
        t = ((np.arange(cfg.M)/cfg.M + rng.random()) % 1.0) * Ptot
        pts = []
        for ti in t:
            if   ti < Lxs:           pts.append((x0 + ti, y0))
            elif ti < Lxs + Lys:     pts.append((x1, y0 + ti - Lxs))
            elif ti < 2*Lxs + Lys:   pts.append((x1 - (ti - Lxs - Lys), y1))
            else:                    pts.append((x0, y1 - (ti - 2*Lxs - Lys)))
        return np.array(pts)
    src = np.array(cfg.src)
    lo = np.array([cfg.mic_margin]*2)
    hi = np.array([cfg.Lx, cfg.Ly]) - cfg.mic_margin
    mics = []
    while len(mics) < cfg.M:
        p = lo + (hi-lo)*rng.random(2)
        if np.linalg.norm(p - src) > cfg.mic_margin:
            mics.append(p)
    return np.array(mics)


# %% [3] Observations ----------------------------------------------------------
def make_observations(cfg: Config, mics, Zimg, rng):
    p_clean = gt_total(mics, cfg, Zimg)
    sig = np.sqrt(np.mean(np.abs(p_clean)**2))
    ns = sig * 10**(-cfg.snr_db/20)
    noise = ns/np.sqrt(2) * (rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
    return p_clean + noise


# %% [4] Solver: closed-form weighted LS ---------------------------------------
def beta_at(cfg: Config, pts):
    """Specific admittance at boundary points: cfg.beta_imp is a scalar, or a callable beta(pts) -> (n,)
    (per-wall / per-object admittance).  Returns a scalar or an (n,) array."""
    bi = cfg.beta_imp
    return np.asarray(bi(np.atleast_2d(pts))) if callable(bi) else bi


def bc_rows(pts, nrm, Z, cfg: Config):
    """Rows of the boundary operator  L[p] = dp/dn - j k beta_imp p  (beta_imp>0 absorbing)
    for unit sources at Z, evaluated at pts (with outward normals nrm)."""
    rows = np.einsum('cbd,cd->cb', gradG(pts, Z, cfg.k), nrm)
    bi = beta_at(cfg, pts)
    if np.any(bi != 0.0):
        bi = bi[:, None] if np.ndim(bi) else bi
        rows = rows - 1j*cfg.k*bi*G(pts, Z, cfg.k)
    return rows


def solve_esm(cfg: Config, mics, p_obs, Zes, col, ncol):
    """Assemble [obs ; w_bc*BC] rows and solve regularized LS in closed form.
    Unknowns: gamma (B,) and, if not known_strength, beta (1,)."""
    src = np.array([cfg.src])
    blocks_A, blocks_b = [], []

    if cfg.use_obs_rows:
        A_obs = G(mics, Zes, cfg.k)                        # (M,B)
        b_obs = p_obs.copy()
        if cfg.known_strength:
            b_obs = b_obs - cfg.beta_true*G(mics, src, cfg.k)[:, 0]
        else:
            A_obs = np.concatenate([A_obs, G(mics, src, cfg.k)], axis=1)
        s = 1.0/np.sqrt(len(mics))
        blocks_A.append(s*A_obs); blocks_b.append(s*b_obs)

    if cfg.use_bc_rows:
        A_bc = bc_rows(col, ncol, Zes, cfg)                # (Nc,B)
        b_bc = np.zeros(len(col), complex)
        if cfg.known_strength:
            b_bc = -cfg.beta_true*bc_rows(col, ncol, src, cfg)[:, 0]
        else:
            A_bc = np.concatenate([A_bc, bc_rows(col, ncol, src, cfg)], axis=1)
        s = cfg.w_bc/(cfg.k0*np.sqrt(len(col)))            # 1/k0 -> pressure units
        blocks_A.append(s*A_bc); blocks_b.append(s*b_bc)

    # pad obs block if beta column missing there but present in BC block etc.
    n_unk = max(A.shape[1] for A in blocks_A)
    blocks_A = [np.pad(A, ((0, 0), (0, n_unk - A.shape[1]))) for A in blocks_A]

    A = np.vstack(blocks_A)
    b = np.concatenate(blocks_b)
    condA = np.linalg.cond(A) if cfg.compute_cond else np.nan

    Aaug = np.vstack([A, np.sqrt(cfg.lam_reg)*np.eye(n_unk)])
    baug = np.concatenate([b, np.zeros(n_unk)])
    x, *_ = np.linalg.lstsq(Aaug, baug, rcond=None)

    if cfg.known_strength:
        gamma, beta_hat = x, cfg.beta_true
    else:
        gamma, beta_hat = x[:-1], x[-1]
    return gamma, beta_hat, {"cond": condA, "n_es": Zes.shape[0], "n_col": col.shape[0]}


def est_total(pts, gamma, beta_hat, Zes, cfg: Config):
    src = np.array([cfg.src])
    return G(pts, Zes, cfg.k) @ gamma + beta_hat*G(pts, src, cfg.k)[:, 0]


def est_grad_total(pts, gamma, beta_hat, Zes, cfg: Config):
    src = np.array([cfg.src])
    return (np.einsum('nbd,b->nd', gradG(pts, Zes, cfg.k), gamma)
            + beta_hat*gradG(pts, src, cfg.k)[:, 0, :])


# %% [5] Evaluation ------------------------------------------------------------
def eval_grid(cfg: Config):
    xs = np.arange(cfg.grid_h/2, cfg.Lx, cfg.grid_h)
    ys = np.arange(cfg.grid_h/2, cfg.Ly, cfg.grid_h)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel()], axis=1), X.shape


def gt_grid_cached(cfg: Config, pts):
    key = f"{cfg.Lx}_{cfg.Ly}_{cfg.f}_{cfg.loss}_{cfg.src}_{cfg.img_order}_{cfg.grid_h}"
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    fp = CACHE / f"gt_{h}.npz"
    if fp.exists():
        return np.load(fp)["p"]
    p = gt_total(pts, cfg)
    np.savez(fp, p=p)
    return p


def nmse_db(est, ref):
    return 10*np.log10(np.sum(np.abs(est-ref)**2)/np.sum(np.abs(ref)**2))


def bc_residual(cfg: Config, colH, ncolH, field_fn, gradfield_fn):
    """Dimensionless BC residual on held-out points:
       rms( dp/dn - j k beta_imp p ) / ( k0 * rms(p) ).
    Works for ANY method exposing field/grad callables (Method A plugs in here)."""
    p  = field_fn(colH)
    gp = gradfield_fn(colH)
    r  = np.einsum('nd,nd->n', gp, ncolH) - 1j*cfg.k*beta_at(cfg, colH)*p
    return np.sqrt(np.mean(np.abs(r)**2)) / (cfg.k0*np.sqrt(np.mean(np.abs(p)**2)))


# %% Main experiment -----------------------------------------------------------
def run(cfg: Config, verbose=True, make_plots=True, tag=""):
    rng  = np.random.default_rng(cfg.seed)
    lam  = cfg.wavelength
    Zimg = image_sources(cfg)

    # geometry
    Zes, _     = boundary_points(cfg, cfg.es_spacing_frac*lam, offset=cfg.delta_frac*lam)
    col, ncol  = boundary_points(cfg, cfg.col_spacing_frac*lam, 0.0)
    colH, ncolH = boundary_points(cfg, cfg.col_spacing_frac*lam, 0.0, stagger=0.5)
    mics = sample_mics(cfg, rng)

    # observations & solve
    p_obs = make_observations(cfg, mics, Zimg, rng)
    gamma, beta_hat, diag = solve_esm(cfg, mics, p_obs, Zes, col, ncol)

    # fields on grid
    pts, shp = eval_grid(cfg)
    p_gt  = gt_grid_cached(cfg, pts)
    p_est = est_total(pts, gamma, beta_hat, Zes, cfg)

    src = np.array([cfg.src])
    g_direct_gt  = cfg.beta_true*G(pts, src, cfg.k)[:, 0]
    p_gt_refl  = p_gt  - g_direct_gt
    p_est_refl = est_total(pts, gamma, 0.0, Zes, cfg)          # gamma part only

    mask = np.linalg.norm(pts - src, axis=1) > cfg.mask_radius

    metrics = {
        "NMSE_refl_dB":  nmse_db(p_est_refl, p_gt_refl),
        "NMSE_total_dB": nmse_db(p_est[mask], p_gt[mask]),
        "beta_err":      abs(beta_hat - cfg.beta_true),
        "BC_res_est":    bc_residual(cfg, colH, ncolH,
                                     lambda q: est_total(q, gamma, beta_hat, Zes, cfg),
                                     lambda q: est_grad_total(q, gamma, beta_hat, Zes, cfg)),
        "BC_res_GTfloor": bc_residual(cfg, colH, ncolH,
                                      lambda q: gt_total(q, cfg, Zimg),
                                      lambda q: gt_grad_total(q, cfg, Zimg)),
        "cond":  diag["cond"], "B": diag["n_es"], "Nc": diag["n_col"], "M": cfg.M,
    }

    if verbose:
        print(f"--- Method B  (f={cfg.f:.0f} Hz, M={cfg.M}, "
              f"obs={cfg.use_obs_rows}, bc={cfg.use_bc_rows}) ---")
        for k_, v in metrics.items():
            print(f"  {k_:14s}: {v:.4g}" if isinstance(v, float) else f"  {k_:14s}: {v}")

    if make_plots:
        plot_fields(cfg, pts, shp, p_gt, p_est, mics, Zes, col, tag=tag)
    return metrics


def plot_fields(cfg, pts, shp, p_gt, p_est, mics, Zes, col, tag=""):
    err = np.abs(p_est - p_gt)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    ext = [0, cfg.Lx, 0, cfg.Ly]
    vmax = np.percentile(np.abs(p_gt.real), 99)
    for ax, z, ttl, cm, vv in [
        (axes[0], p_gt.real.reshape(shp),  "Ground truth  Re(p)", "RdBu_r", vmax),
        (axes[1], p_est.real.reshape(shp), "ESM estimate  Re(p)", "RdBu_r", vmax),
        (axes[2], np.log10(err+1e-12).reshape(shp), "log10 |error|", "magma", None)]:
        im = ax.imshow(z, origin="lower", extent=ext, cmap=cm,
                       vmin=None if vv is None else -vv, vmax=vv)
        ax.plot(*np.array(cfg.src), marker="*", ms=14, c="k")
        ax.scatter(mics[:, 0], mics[:, 1], marker="x", c="k", s=40)
        ax.scatter(Zes[:, 0], Zes[:, 1], s=4, c="tab:green")
        ax.set_title(ttl); ax.set_xlim(-0.5, cfg.Lx+0.5); ax.set_ylim(-0.5, cfg.Ly+0.5)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fp = FIGS / f"method_b{('_'+tag) if tag else ''}.png"
    fig.savefig(fp, dpi=150); print(f"  figure -> {fp}")
    plt.close(fig)


# %% Experiment sweeps (call these for the paper tables/curves) -----------------
def sweep_bc_only(cfg: Config):
    """Sanity #1: BC rows ONLY (no mics, known strength) must match the GT.
    This is the pure boundary-value-problem check of the ESM machinery."""
    import dataclasses
    c2 = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
    return run(c2, tag="bc_only")


def sweep_M(cfg: Config, Ms=(1, 3, 5, 10, 20)):
    import dataclasses
    out = {}
    for M in Ms:
        m = run(dataclasses.replace(cfg, M=M), verbose=False, make_plots=False)
        out[M] = m["NMSE_total_dB"]
        print(f"M={M:3d}  NMSE={m['NMSE_total_dB']:7.2f} dB  BCres={m['BC_res_est']:.3g}")
    return out


def sweep_frequency(cfg: Config, f_lo=200, f_hi=1200, n=41):
    """Spurious-resonance hunt: watch for isolated NMSE/cond spikes."""
    import dataclasses
    fs = np.linspace(f_lo, f_hi, n)
    res = []
    for f in fs:
        m = run(dataclasses.replace(cfg, f=float(f)), verbose=False, make_plots=False)
        res.append((f, m["NMSE_total_dB"], m["cond"], m["BC_res_est"]))
        print(f"f={f:7.1f}  NMSE={m['NMSE_total_dB']:7.2f} dB  cond={m['cond']:.3g}")
    res = np.array(res)
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(res[:, 0], res[:, 1], "o-", label="NMSE [dB]")
    ax1.set_xlabel("f [Hz]"); ax1.set_ylabel("NMSE [dB]")
    ax2 = ax1.twinx(); ax2.semilogy(res[:, 0], res[:, 2], "s--", c="tab:red", label="cond")
    ax2.set_ylabel("cond(A)")
    fig.tight_layout(); fig.savefig(FIGS/"sweep_frequency.png", dpi=150)
    return res


# %% Entry point ---------------------------------------------------------------
if __name__ == "__main__":
    cfg = Config()
    print(f"lambda = {cfg.wavelength:.3f} m,  k0 = {cfg.k0:.2f} rad/m")

    # Sanity #1 : pure-BVP mode must reproduce the image-source GT
    m0 = sweep_bc_only(cfg)

    # Default estimation run (mics + BC, beta unknown)
    m1 = run(cfg, tag="default")

    # Ablation: mics only, no BC rows -> shows the value of boundary information
    import dataclasses
    m2 = run(dataclasses.replace(cfg, use_bc_rows=False), tag="no_bc")

    print("\n=== summary (NMSE_total, dB) ===")
    print(f"  BC only (BVP check) : {m0['NMSE_total_dB']:7.2f}")
    print(f"  mics + BC (default) : {m1['NMSE_total_dB']:7.2f}")
    print(f"  mics only (no BC)   : {m2['NMSE_total_dB']:7.2f}")
    # Expected: BC-only ~ very low; mics+BC low; mics-only clearly worse.

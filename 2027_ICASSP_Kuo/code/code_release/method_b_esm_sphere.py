# %% [markdown]
# =============================================================================
# Method B — Equivalent-Source closed-form BC solver (3D SPHERICAL room)
# =============================================================================
# Adapted from method_b_esm.py (2D shoebox).  Changes for the sphere:
#
#   [1] Ground truth : image sources do NOT exist for a sphere -> replaced by
#                      the exact modal solution for a rigid sphere of radius a:
#                        p = beta * [ e^{ikR}/(4 pi R)                (direct)
#                            + ik sum_l (2l+1)/(4pi) * (-h_l'(ka)/j_l'(ka))
#                                * j_l(k r_s) j_l(k r) P_l(cos gamma) ]  (scattered)
#                      Same lossy wavenumber k = k0(1+i*loss) as the solver,
#                      which keeps j_l'(ka) away from its (real) zeros.
#   [2] Geometry     : analytic SDF  phi(x) = |x - c| - a  (negative inside).
#                      Equivalent sources on the offset level set {phi=+delta}
#                      (sphere of radius a+delta), collocation on {phi=0}.
#                      Near-uniform sampling via Fibonacci sphere; outward
#                      normals are simply radial.
#   [3] Physics      : 2D Hankel Green's function -> 3D free-field
#                        G = e^{ikd}/(4 pi d).
#   [4] Solver       : IDENTICAL machinery (weighted Tikhonov LS, closed form).
#   [5] Evaluation   : NMSE on the z = z_src slice, BC residual on a held-out
#                      (rotated) collocation set.  BC_res_GTfloor doubles as a
#                      self-check of the modal ground truth (truncation error).
#
# Run:  uv run --with numpy --with scipy --with matplotlib python method_b_esm_sphere.py
# =============================================================================

# %% Imports & config
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
from scipy.special import jv, hankel1
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE = Path("cache_sphere"); CACHE.mkdir(exist_ok=True)
FIGS  = Path("figs");         FIGS.mkdir(exist_ok=True)


@dataclass
class Config:
    # room / medium  (sphere centred at the origin)
    radius: float = 1.5
    c:  float = 343.0
    f:  float = 800.0
    loss: float = 0.01          # k = k0*(1+1j*loss); keeps ka off resonances
    beta_imp: float = 0.0       # specific wall admittance, >0 absorbing (0 = rigid)
    # source (position KNOWN, strictly inside)
    src: tuple = (0.50, -0.55, 0.30)
    beta_true: complex = 1.0 + 0.0j
    known_strength: bool = False
    # ground truth (modal series truncation: l_max = ceil(k0*a) + l_extra)
    l_extra: int = 40
    # observations
    M: int = 15
    snr_db: float = 30.0
    mic_margin: float = 0.30    # min distance from wall and from the source
    mic_mode: str = "random"    # "random": volume | "shell": inset boundary layer
    mic_shell_inset: float = 0.15   # shell radius = a - inset (near-wall mics)
    compute_cond: bool = True   # cond(A) is an extra SVD; disable in sweeps
    # equivalent sources & collocation (fractions of wavelength)
    delta_frac: float = 0.25
    es_spacing_frac: float = 1/3
    col_spacing_frac: float = 1/4
    w_bc: float = 1.0
    lam_reg: float = 1e-8
    use_obs_rows: bool = True
    use_bc_rows: bool = True
    # evaluation (slice z = src_z)
    grid_h: float = 0.03
    mask_radius: float = 0.25
    seed: int = 0

    @property
    def k0(self):  return 2*np.pi*self.f/self.c
    @property
    def k(self):   return self.k0*(1 + 1j*self.loss)
    @property
    def wavelength(self): return self.c/self.f
    @property
    def l_max(self): return int(np.ceil(self.k0*self.radius)) + self.l_extra


# %% [1] Physics utilities -----------------------------------------------------
def G(r, z, k):
    """3D free-field Green's function e^{ikd}/(4 pi d).  r:(N,3), z:(B,3) -> (N,B)."""
    d = np.linalg.norm(r[:, None, :] - z[None, :, :], axis=-1)
    return np.exp(1j*k*d) / (4*np.pi*d)


def gradG(r, z, k):
    """Gradient wrt r -> (N,B,3).  dG/dr = G * (ik - 1/d) * (r-z)/d."""
    diff = r[:, None, :] - z[None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    coef = np.exp(1j*k*d)/(4*np.pi*d) * (1j*k - 1/d) / d
    return coef[..., None] * diff


# ---- modal ground truth for the rigid sphere ---------------------------------
def sph_bessel_matrix(kind, L, z):
    """Spherical j_l(z) or h_l^(1)(z), l = 0..L, complex z:(N,) -> (N, L+1)."""
    l = np.arange(L+1)
    Z = np.asarray(z, complex)[:, None]
    f = jv if kind == "j" else hankel1
    return np.sqrt(np.pi/(2*Z)) * f(l[None, :] + 0.5, Z)


def sph_deriv(F, z):
    """f_l'(z) from the table F:(N,L+1) via f_l' = f_{l-1} - (l+1)/z f_l."""
    Z = np.asarray(z, complex)[:, None]
    l = np.arange(F.shape[1])
    Fp = np.empty_like(F)
    Fp[:, 0]  = -F[:, 1]
    Fp[:, 1:] = F[:, :-1] - (l[None, 1:] + 1)/Z * F[:, 1:]
    return Fp


def legendre_matrix(L, u):
    """P_l(u), l = 0..L, u:(N,) -> (N, L+1) by upward recurrence."""
    P = np.empty((len(u), L+1))
    P[:, 0] = 1.0
    if L >= 1:
        P[:, 1] = u
    for l in range(1, L):
        P[:, l+1] = ((2*l+1)*u*P[:, l] - l*P[:, l-1]) / (l+1)
    return P


def modal_coeffs(cfg: Config):
    """c_l = ik (2l+1)/(4pi) * (-h_l'(ka)/j_l'(ka)) * j_l(k r_s).
    Scattered field inside:  p_sc(x) = sum_l c_l j_l(k r) P_l(cos gamma)."""
    k, a = cfg.k, cfg.radius
    rs = np.linalg.norm(cfg.src)
    L = cfg.l_max
    ja  = sph_bessel_matrix("j", L, np.array([k*a]))
    ha  = sph_bessel_matrix("h", L, np.array([k*a]))
    jpa = sph_deriv(ja, np.array([k*a]))[0]
    hpa = sph_deriv(ha, np.array([k*a]))[0]
    jrs = sph_bessel_matrix("j", L, np.array([k*rs]))[0]
    l = np.arange(L+1)
    return 1j*k*(2*l+1)/(4*np.pi) * (-hpa/jpa) * jrs


def _polar_wrt_source(pts, cfg: Config):
    """r = |x| and u = cos(angle between x and the source direction)."""
    x = np.asarray(pts, float)
    r = np.linalg.norm(x, axis=1)
    s = np.asarray(cfg.src, float)
    rs = np.linalg.norm(s)
    u = (x @ s) / np.maximum(r*rs, 1e-300)
    return r, np.clip(u, -1.0, 1.0)


def gt_total(pts, cfg: Config, coeffs=None):
    """Exact (lossy-k) total field in the rigid sphere: direct + modal scattered."""
    if coeffs is None:
        coeffs = modal_coeffs(cfg)
    r, u = _polar_wrt_source(pts, cfg)
    Jr = sph_bessel_matrix("j", cfg.l_max, cfg.k*r)
    P  = legendre_matrix(cfg.l_max, u)
    p_sc = (Jr * P) @ coeffs
    src = np.array([cfg.src])
    return cfg.beta_true * (G(pts, src, cfg.k)[:, 0] + p_sc)


def gt_dpdn(pts, nrm, cfg: Config, coeffs=None):
    """Normal derivative of the GT at boundary points (nrm must be RADIAL,
    which holds on the sphere): dp/dn = grad(direct).n + k * d/dr(scattered)."""
    if coeffs is None:
        coeffs = modal_coeffs(cfg)
    r, u = _polar_wrt_source(pts, cfg)
    Jr  = sph_bessel_matrix("j", cfg.l_max, cfg.k*r)
    Jrp = sph_deriv(Jr, cfg.k*r)
    P   = legendre_matrix(cfg.l_max, u)
    dsc = cfg.k * ((Jrp * P) @ coeffs)
    src = np.array([cfg.src])
    ddir = np.einsum("nd,nd->n", gradG(pts, src, cfg.k)[:, 0, :], nrm)
    return cfg.beta_true * (ddir + dsc)


# %% [2] Geometry: SDF, collocation, equivalent sources ------------------------
def sdf(r, cfg: Config):
    """Analytic SDF of the sphere (negative inside). Zero level set = wall."""
    return np.linalg.norm(r, axis=1) - cfg.radius


def _fib_dirs(n, phase=0.0):
    """Near-uniform unit vectors on the sphere (Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    zc = 1 - 2*i/n
    phi = np.pi*(1 + np.sqrt(5))*i + phase
    s = np.sqrt(np.maximum(1 - zc**2, 0.0))
    return np.stack([s*np.cos(phi), s*np.sin(phi), zc], axis=1)


def _rot(axis, ang):
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang)*K + (1 - np.cos(ang))*(K @ K)


def boundary_points(cfg: Config, spacing, offset=0.0, heldout=False):
    """Near-uniform points on the level set {phi = +offset} (sphere radius
    a+offset).  Returns positions (N,3) and OUTWARD (radial) normals (N,3).
    heldout=True: rotated + phase-shifted lattice (disjoint from the base set)."""
    R = cfg.radius + offset
    n = max(int(np.ceil(4*np.pi*R**2 / spacing**2)), 16)
    d = _fib_dirs(n, phase=0.5*np.pi*(1 + np.sqrt(5)) if heldout else 0.0)
    if heldout:
        d = d @ _rot((1.0, 1.0, 1.0), 0.7).T
    return R*d, d


def sample_mics(cfg: Config, rng):
    if cfg.mic_mode == "shell":
        # near-uniform coverage of the inset sphere r = a - inset,
        # randomly rotated per seed
        d = _fib_dirs(cfg.M, phase=2*np.pi*rng.random())
        d = d @ _rot(rng.standard_normal(3), 2*np.pi*rng.random()).T
        return (cfg.radius - cfg.mic_shell_inset) * d
    src = np.array(cfg.src)
    mics = []
    while len(mics) < cfg.M:
        p = (2*rng.random(3) - 1) * cfg.radius
        if (np.linalg.norm(p) < cfg.radius - cfg.mic_margin
                and np.linalg.norm(p - src) > cfg.mic_margin):
            mics.append(p)
    return np.array(mics)


# %% [3] Observations ----------------------------------------------------------
def make_observations(cfg: Config, mics, coeffs, rng):
    p_clean = gt_total(mics, cfg, coeffs)
    sig = np.sqrt(np.mean(np.abs(p_clean)**2))
    ns = sig * 10**(-cfg.snr_db/20)
    noise = ns/np.sqrt(2) * (rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
    return p_clean + noise


# %% [4] Solver: closed-form weighted LS (unchanged machinery) -----------------
def bc_rows(pts, nrm, Z, cfg: Config):
    """Rows of  L[p] = dp/dn - j k beta_imp p  (beta_imp>0 absorbing) for unit sources at Z."""
    rows = np.einsum('cbd,cd->cb', gradG(pts, Z, cfg.k), nrm)
    if cfg.beta_imp != 0.0:
        rows = rows - 1j*cfg.k*cfg.beta_imp*G(pts, Z, cfg.k)
    return rows


def solve_esm(cfg: Config, mics, p_obs, Zes, col, ncol):
    src = np.array([cfg.src])
    blocks_A, blocks_b = [], []

    if cfg.use_obs_rows:
        A_obs = G(mics, Zes, cfg.k)
        b_obs = p_obs.copy()
        if cfg.known_strength:
            b_obs = b_obs - cfg.beta_true*G(mics, src, cfg.k)[:, 0]
        else:
            A_obs = np.concatenate([A_obs, G(mics, src, cfg.k)], axis=1)
        s = 1.0/np.sqrt(len(mics))
        blocks_A.append(s*A_obs); blocks_b.append(s*b_obs)

    if cfg.use_bc_rows:
        A_bc = bc_rows(col, ncol, Zes, cfg)
        b_bc = np.zeros(len(col), complex)
        if cfg.known_strength:
            b_bc = -cfg.beta_true*bc_rows(col, ncol, src, cfg)[:, 0]
        else:
            A_bc = np.concatenate([A_bc, bc_rows(col, ncol, src, cfg)], axis=1)
        s = cfg.w_bc/(cfg.k0*np.sqrt(len(col)))
        blocks_A.append(s*A_bc); blocks_b.append(s*b_bc)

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


def est_total(pts, gamma, beta_hat, Zes, cfg: Config, chunk=400):
    src = np.array([cfg.src])
    out = np.zeros(len(pts), complex)
    for i in range(0, len(Zes), chunk):
        out += G(pts, Zes[i:i+chunk], cfg.k) @ gamma[i:i+chunk]
    return out + beta_hat*G(pts, src, cfg.k)[:, 0]


def est_dpdn(pts, nrm, gamma, beta_hat, Zes, cfg: Config, chunk=400):
    src = np.array([cfg.src])
    out = np.zeros(len(pts), complex)
    for i in range(0, len(Zes), chunk):
        g = np.einsum('nbd,nd->nb', gradG(pts, Zes[i:i+chunk], cfg.k), nrm)
        out += g @ gamma[i:i+chunk]
    return out + beta_hat*np.einsum('nd,nd->n', gradG(pts, src, cfg.k)[:, 0, :], nrm)


# %% [5] Evaluation ------------------------------------------------------------
def eval_grid(cfg: Config):
    """Cartesian grid on the slice z = z_src; `inside` marks points in the room."""
    a, h = cfg.radius, cfg.grid_h
    xs = np.arange(-a + h/2, a, h)
    X, Y = np.meshgrid(xs, xs)
    pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, cfg.src[2])], axis=1)
    inside = np.linalg.norm(pts, axis=1) < a - 1e-9
    return pts, X.shape, inside


def gt_grid_cached(cfg: Config, pts):
    key = f"{cfg.radius}_{cfg.f}_{cfg.loss}_{cfg.src}_{cfg.l_max}_{cfg.grid_h}"
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    fp = CACHE / f"gt_{h}.npz"
    if fp.exists():
        return np.load(fp)["p"]
    p = gt_total(pts, cfg)
    np.savez(fp, p=p)
    return p


def nmse_db(est, ref):
    return 10*np.log10(np.sum(np.abs(est-ref)**2)/np.sum(np.abs(ref)**2))


def bc_residual(cfg: Config, colH, ncolH, field_fn, dpdn_fn):
    """Dimensionless BC residual on held-out points:
       rms( dp/dn - j k beta_imp p ) / ( k0 * rms(p) )."""
    p = field_fn(colH)
    r = dpdn_fn(colH, ncolH) - 1j*cfg.k*cfg.beta_imp*p
    return np.sqrt(np.mean(np.abs(r)**2)) / (cfg.k0*np.sqrt(np.mean(np.abs(p)**2)))


# %% Main experiment -----------------------------------------------------------
def run(cfg: Config, verbose=True, make_plots=True, tag=""):
    rng = np.random.default_rng(cfg.seed)
    lam = cfg.wavelength
    coeffs = modal_coeffs(cfg)

    # geometry
    Zes, _      = boundary_points(cfg, cfg.es_spacing_frac*lam, offset=cfg.delta_frac*lam)
    col, ncol   = boundary_points(cfg, cfg.col_spacing_frac*lam, 0.0)
    colH, ncolH = boundary_points(cfg, cfg.col_spacing_frac*lam, 0.0, heldout=True)
    mics = sample_mics(cfg, rng)

    # observations & solve
    p_obs = make_observations(cfg, mics, coeffs, rng)
    gamma, beta_hat, diag = solve_esm(cfg, mics, p_obs, Zes, col, ncol)

    # fields on the evaluation slice
    pts, shp, inside = eval_grid(cfg)
    pin = pts[inside]
    p_gt  = gt_grid_cached(cfg, pin)
    p_est = est_total(pin, gamma, beta_hat, Zes, cfg)

    src = np.array([cfg.src])
    g_direct_gt = cfg.beta_true*G(pin, src, cfg.k)[:, 0]
    p_gt_refl   = p_gt - g_direct_gt
    p_est_refl  = est_total(pin, gamma, 0.0, Zes, cfg)

    mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius

    metrics = {
        "NMSE_refl_dB":  nmse_db(p_est_refl, p_gt_refl),
        "NMSE_total_dB": nmse_db(p_est[mask], p_gt[mask]),
        "beta_err":      abs(beta_hat - cfg.beta_true),
        "BC_res_est":    bc_residual(cfg, colH, ncolH,
                                     lambda q: est_total(q, gamma, beta_hat, Zes, cfg),
                                     lambda q, n: est_dpdn(q, n, gamma, beta_hat, Zes, cfg)),
        "BC_res_GTfloor": bc_residual(cfg, colH, ncolH,
                                      lambda q: gt_total(q, cfg, coeffs),
                                      lambda q, n: gt_dpdn(q, n, cfg, coeffs)),
        "cond":  diag["cond"], "B": diag["n_es"], "Nc": diag["n_col"], "M": cfg.M,
    }

    if verbose:
        print(f"--- Method B sphere  (f={cfg.f:.0f} Hz, a={cfg.radius}, M={cfg.M}, "
              f"obs={cfg.use_obs_rows}, bc={cfg.use_bc_rows}) ---")
        for k_, v in metrics.items():
            print(f"  {k_:14s}: {v:.4g}" if isinstance(v, float) else f"  {k_:14s}: {v}")

    if make_plots:
        plot_fields(cfg, pts, shp, inside, p_gt, p_est, mics, tag=tag)
    return metrics


def plot_fields(cfg, pts, shp, inside, p_gt, p_est, mics, tag=""):
    def full(v):
        z = np.full(len(pts), np.nan+0j); z[inside] = v
        return z
    a = cfg.radius
    z0 = cfg.src[2]
    rw  = np.sqrt(max(a**2 - z0**2, 0))                       # wall circle on slice
    re_ = np.sqrt(max((a + cfg.delta_frac*cfg.wavelength)**2 - z0**2, 0))
    err = np.abs(full(p_est) - full(p_gt))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    ext = [-a, a, -a, a]
    vmax = np.percentile(np.abs(p_gt.real), 99)
    th = np.linspace(0, 2*np.pi, 200)
    for ax, z, ttl, cm, vv in [
        (axes[0], full(p_gt).real.reshape(shp),  "Ground truth  Re(p)  (slice z=z_src)", "RdBu_r", vmax),
        (axes[1], full(p_est).real.reshape(shp), "ESM estimate  Re(p)", "RdBu_r", vmax),
        (axes[2], np.log10(err+1e-12).reshape(shp), "log10 |error|", "magma", None)]:
        im = ax.imshow(z, origin="lower", extent=ext, cmap=cm,
                       vmin=None if vv is None else -vv, vmax=vv)
        ax.plot(rw*np.cos(th),  rw*np.sin(th),  c="k",         lw=1.0)   # wall
        ax.plot(re_*np.cos(th), re_*np.sin(th), c="tab:green", lw=0.8, ls="--")  # ES shell
        ax.plot(cfg.src[0], cfg.src[1], marker="*", ms=14, c="k")
        # all mics projected onto the slice; opacity/size encode distance to it
        dz = np.abs(mics[:, 2] - z0)
        w = np.clip(1 - dz/a, 0, 1)
        ax.scatter(mics[:, 0], mics[:, 1], marker="x", c="k",
                   s=15 + 45*w, alpha=0.25 + 0.75*w, linewidths=1.5)
        ax.set_title(ttl); ax.set_xlim(-a-0.3, a+0.3); ax.set_ylim(-a-0.3, a+0.3)
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fp = FIGS / f"method_b_sphere{('_'+tag) if tag else ''}.png"
    fig.savefig(fp, dpi=150); print(f"  figure -> {fp}")
    plt.close(fig)


# %% Experiment sweeps ---------------------------------------------------------
def sweep_bc_only(cfg: Config):
    """Sanity #1: BC rows ONLY (no mics, known strength) must match the GT."""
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


# %% Entry point ---------------------------------------------------------------
if __name__ == "__main__":
    cfg = Config()
    print(f"lambda = {cfg.wavelength:.3f} m,  k0 = {cfg.k0:.2f} rad/m,  "
          f"k0*a = {cfg.k0*cfg.radius:.1f},  l_max = {cfg.l_max}")

    # Sanity #1 : pure-BVP mode must reproduce the modal GT
    m0 = sweep_bc_only(cfg)

    # Default estimation run (mics + BC, beta unknown)
    m1 = run(cfg, tag="default")

    # Ablation: mics only, no BC rows
    import dataclasses
    m2 = run(dataclasses.replace(cfg, use_bc_rows=False), tag="no_bc")

    print("\n=== summary (NMSE_total, dB) ===")
    print(f"  BC only (BVP check) : {m0['NMSE_total_dB']:7.2f}")
    print(f"  mics + BC (default) : {m1['NMSE_total_dB']:7.2f}")
    print(f"  mics only (no BC)   : {m2['NMSE_total_dB']:7.2f}")
    # Expected: BC-only ~ very low; mics+BC low; mics-only clearly worse.

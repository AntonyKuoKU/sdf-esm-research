# %% [markdown]
# =============================================================================
# Method A — true PINN (SIREN field) for the 2D shoebox, known source
# =============================================================================
# Counterpart of method_b_esm.py (Method B, analytical ESM).  Design:
#
#   Representation:   p_hat(r) = beta * G(r, s)  +  N_theta(r)
#     - direct field: analytic 2D Green's fn, KNOWN position, beta learnable
#       (2 real params = complex amplitude; same unknown semantics as B)
#     - reflected field: SIREN network (sin activations), input = 2D coords
#       normalised to [-1,1]^2, output = (Re, Im).  The network only carries
#       the HOMOGENEOUS part -> no source singularity to learn.
#
#   Loss (all physics is SOFT, unlike B):
#     L = (1/M) sum_m |p_hat(r_m) - p_obs_m|^2                     (obs)
#       + lam_pde * (1/Np) sum |(lap + k^2) N_theta|^2 / k0^4      (PDE, resampled
#                                                                   interior pts)
#       + lam_bc  * (1/Nc) sum |d p_hat / dn|^2 / k0^2             (rigid BC, resampled
#                                                                   SDF wall pts)
#     PDE loss exists only in A: B's basis satisfies Helmholtz by construction.
#     Laplacian & normal derivatives of N_theta via autodiff; direct-field
#     terms are precomputed analytic constants.
#
#   PINN-standard training aids (all optional, see PinnConfig):
#     - interior points resampled every iteration, with a fraction drawn from
#       a thin wall layer (prevents the "N=0 + boundary layer" escape)
#     - wall points resampled every iteration from a dense SDF pool (a SIREN
#       can otherwise satisfy the BC only AT a fixed collocation set)
#     - first-layer frequencies optionally initialised on the dispersion
#       circle |omega| = k  (Fourier-feature style; layer stays trainable)
#     - Adam (warmup + cosine) followed by full-batch L-BFGS refinement
#
#   Evaluation: EXACTLY B's interface -- same image-source GT, same NMSE grid
#   and mask, same held-out collocation points through b.bc_residual().
#
# Run:  uv run --with numpy --with scipy --with matplotlib --with torch \
#         python method_a_pinn.py [--iters 20000] [--lam_bc 1.0] [--M 10] [--bvp] ...
# =============================================================================

# %% Imports & config
import argparse
import dataclasses
from dataclasses import dataclass
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import method_b_esm as b

FIGS  = b.FIGS
CACHE = b.CACHE


@dataclass
class PinnConfig:
    # network
    width: int = 128
    depth: int = 3              # hidden layers
    w0_first: float = 90.0      # first-layer sin frequency (must span k0 in
                                # normalised coords: k0*L/2 ~ 37-55 rad/unit)
    w0_hidden: float = 30.0
    disp_frac: float = 0.0      # fraction of first-layer neurons initialised on
                                # the dispersion circle |omega| = k0
    out_scale: float = None     # output nondimensionalisation N = out_scale * net;
                                # None -> rms |G(wall, src)| (direct-field scale)
    # loss weights (dimensionless thanks to the k0 normalisations above)
    lam_pde: float = 1.0
    lam_bc: float = 1.0
    # sampling
    n_int: int = 1024           # interior pts per iter (resampled)
    wall_frac: float = 0.0      # fraction of interior pts drawn in a wall layer
    wall_layer_frac: float = 0.5    # layer thickness = wall_layer_frac * lambda
    n_bc: int = 512             # wall pts per iter, drawn from a dense pool
    bc_pool_frac: float = 1/100 # pool spacing = bc_pool_frac * lambda
    # Adam stage
    iters: int = 20000
    lr: float = 3e-4
    beta_lr_mult: float = 10.0  # beta must travel O(1); larger lr for it
    warmup: int = 500
    # L-BFGS refinement stage (0 = off); full batch on fixed point sets
    lbfgs_iters: int = 0
    lbfgs_n_int: int = 4096
    lbfgs_n_bc: int = 2048
    # misc
    device: str = "cpu"
    dtype: str = "float32"      # "float64" halves the Laplacian's cancellation noise
    seed: int = 0
    log_every: int = 1000
    save: bool = True


# %% SIREN ---------------------------------------------------------------------
class Siren(nn.Module):
    """SIREN mapping physical coords (metres) -> (Re N, Im N).
    Coordinates are normalised to [-1,1]^2 inside forward()."""

    def __init__(self, cfg: b.Config, pc: PinnConfig):
        super().__init__()
        dt = torch.get_default_dtype()
        self.register_buffer("L", torch.tensor([cfg.Lx, cfg.Ly], dtype=dt))
        self.register_buffer("out_scale", torch.tensor(1.0, dtype=dt))
        self.w0_first, self.w0_hidden = pc.w0_first, pc.w0_hidden
        dims = [2] + [pc.width]*pc.depth + [2]
        self.lins = nn.ModuleList(nn.Linear(dims[i], dims[i+1])
                                  for i in range(len(dims)-1))
        with torch.no_grad():
            for i, lin in enumerate(self.lins):
                fan = lin.weight.shape[1]
                if i == 0:
                    bound = 1.0/fan
                else:
                    w0 = self.w0_hidden if i < len(self.lins)-1 else 1.0
                    bound = np.sqrt(6.0/fan)/max(w0, 1.0)
                lin.weight.uniform_(-bound, bound)
                lin.bias.uniform_(-bound, bound)
            # dispersion-matched init: sin(w0 (W t + b)) with t = 2x/L - 1
            # -> spatial wavevector = 2 w0 W / L ; set |wavevector| = k0
            n_d = int(round(pc.disp_frac*pc.width))
            if n_d > 0:
                th = torch.rand(n_d)*2*np.pi
                kvec = cfg.k0*torch.stack([torch.cos(th), torch.sin(th)], 1)
                W = kvec*(self.L/2.0)/self.w0_first
                self.lins[0].weight[:n_d] = W
                self.lins[0].bias[:n_d] = (torch.rand(n_d)*2-1)*np.pi/self.w0_first

    def forward(self, x):                       # x: (N,2) physical coords
        t = 2.0*x/self.L - 1.0
        for i, lin in enumerate(self.lins[:-1]):
            w0 = self.w0_first if i == 0 else self.w0_hidden
            t = torch.sin(w0*lin(t))
        return self.out_scale*self.lins[-1](t)  # (N,2) = (u, v)


def _dirs(y, x):
    """autograd gradient of scalar y.sum() wrt x, keeping the graph."""
    return torch.autograd.grad(y.sum(), x, create_graph=True)[0]


def laplacian(out, xy):
    """Laplacian of both channels of out=(N,2) wrt xy=(N,2) -> (N,), (N,)."""
    laps = []
    for c in range(2):
        g = _dirs(out[:, c], xy)                # (N,2)
        gxx = _dirs(g[:, 0], xy)[:, 0]
        gyy = _dirs(g[:, 1], xy)[:, 1]
        laps.append(gxx + gyy)
    return laps


def sample_interior(n, wall_frac, layer, Lroom, dev):
    """n interior pts: (1-wall_frac) uniform in the room, wall_frac uniform in
    a layer of thickness `layer` along the four walls."""
    n_w = int(round(n*wall_frac)); n_u = n - n_w
    xy_u = torch.rand(n_u, 2, device=dev)*Lroom
    if n_w == 0:
        return xy_u
    Lx, Ly = Lroom[0], Lroom[1]
    e = torch.randint(4, (n_w,), device=dev)
    t = torch.rand(n_w, device=dev)
    d = torch.rand(n_w, device=dev)*layer
    x = torch.where(e == 0, t*Lx, torch.where(e == 1, Lx-d, torch.where(e == 2, t*Lx, d)))
    y = torch.where(e == 0, d,    torch.where(e == 1, t*Ly, torch.where(e == 2, Ly-d, t*Ly)))
    return torch.cat([xy_u, torch.stack([x, y], 1)])


# %% Training ------------------------------------------------------------------
def train(cfg: b.Config, pc: PinnConfig, verbose=True, gt=None):
    """gt: optional callable pts->total field (e.g. FEM); default image-source GT."""
    dev = torch.device(pc.device)
    torch.set_default_dtype(torch.float64 if pc.dtype == "float64" else torch.float32)
    torch.manual_seed(pc.seed)
    rng = np.random.default_rng(cfg.seed)

    # ---- problem setup: identical to Method B -------------------------------
    mics = b.sample_mics(cfg, rng)
    if gt is None:
        p_obs = b.make_observations(cfg, mics, b.image_sources(cfg), rng)
    else:
        p_clean = gt(mics)
        ns = np.sqrt(np.mean(np.abs(p_clean)**2))*10**(-cfg.snr_db/20)
        p_obs = p_clean + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
    pool, npool = b.boundary_points(cfg, pc.bc_pool_frac*cfg.wavelength, 0.0)

    # ---- precomputed analytic direct-field constants ------------------------
    src = np.array([cfg.src])
    g_mic = b.G(mics, src, cfg.k)[:, 0]                                       # (M,)
    dGdn  = np.einsum('nd,nd->n', b.gradG(pool, src, cfg.k)[:, 0, :], npool)  # (Npool,)
    if cfg.beta_imp != 0.0:                       # impedance wall: L[p] = dp/dn - i k beta_imp p
        dGdn = dGdn - 1j*cfg.k*cfg.beta_imp*b.G(pool, src, cfg.k)[:, 0]

    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.get_default_dtype(), device=dev)
    gr, gi   = T(g_mic.real), T(g_mic.imag)
    obr, obi = T(p_obs.real), T(p_obs.imag)
    dgr_pool, dgi_pool = T(dGdn.real), T(dGdn.imag)
    mic_t   = T(mics)
    pool_t  = T(pool)
    npool_t = T(npool)
    Lroom   = T([cfg.Lx, cfg.Ly])
    layer   = pc.wall_layer_frac*cfg.wavelength
    k2 = cfg.k**2
    k2r, k2i = float(k2.real), float(k2.imag)
    k0 = cfg.k0

    net = Siren(cfg, pc).to(dev)
    # nondimensionalise the network output to the physical pressure scale, so
    # the physics losses are O(1) at init and the trivial N=0 is not a trap
    scale = pc.out_scale if pc.out_scale is not None else \
        float(np.sqrt(np.mean(np.abs(b.G(pool, src, cfg.k)[:, 0])**2)))
    with torch.no_grad():
        net.out_scale.fill_(scale)
    if verbose:
        print(f"  out_scale = {scale:.4f}", flush=True)
    if cfg.known_strength:                                # pure-BVP mode (cf. B's bc_only)
        beta = torch.tensor([cfg.beta_true.real, cfg.beta_true.imag], device=dev)
        learn_beta = False
    else:
        beta = nn.Parameter(torch.zeros(2, device=dev))   # (Re, Im), learned
        learn_beta = True

    def losses(xy, col, ncol, dgr, dgi):
        """xy, col must require grad. Returns (L_obs, L_pde, L_bc)."""
        if cfg.use_obs_rows:
            Nm = net(mic_t)
            pr = beta[0]*gr - beta[1]*gi + Nm[:, 0]
            pi = beta[0]*gi + beta[1]*gr + Nm[:, 1]
            L_obs = ((pr-obr)**2 + (pi-obi)**2).mean()
        else:
            L_obs = torch.zeros((), device=dev)
        out = net(xy)
        lap_u, lap_v = laplacian(out, xy)
        ru = lap_u + k2r*out[:, 0] - k2i*out[:, 1]
        rv = lap_v + k2r*out[:, 1] + k2i*out[:, 0]
        L_pde = ((ru**2 + rv**2).mean())/k0**4
        oc = net(col)
        dNu = (_dirs(oc[:, 0], col)*ncol).sum(1)
        dNv = (_dirs(oc[:, 1], col)*ncol).sum(1)
        if cfg.beta_imp != 0.0:                   # -i k b (u + i v), complex k = kr + i ki
            kr_, ki_, bimp = float(cfg.k.real), float(cfg.k.imag), cfg.beta_imp
            dNu = dNu + bimp*(kr_*oc[:, 1] + ki_*oc[:, 0])
            dNv = dNv + bimp*(-kr_*oc[:, 0] + ki_*oc[:, 1])
        bru = beta[0]*dgr - beta[1]*dgi + dNu
        brv = beta[0]*dgi + beta[1]*dgr + dNv
        L_bc = ((bru**2 + brv**2).mean())/k0**2
        return L_obs, L_pde, L_bc

    def draw_batch(n_int, n_bc):
        xy = sample_interior(n_int, pc.wall_frac, layer, Lroom, dev).requires_grad_(True)
        idx = torch.randint(len(pool_t), (n_bc,), device=dev)
        col = pool_t[idx].detach().requires_grad_(True)
        return xy, col, npool_t[idx], dgr_pool[idx], dgi_pool[idx]

    # ---- stage 1: Adam --------------------------------------------------------
    groups = [{"params": net.parameters(), "lr_scale": 1.0}]
    if learn_beta:
        groups.append({"params": [beta], "lr_scale": pc.beta_lr_mult})
    opt = torch.optim.Adam(groups, lr=pc.lr)

    hist = []
    t0 = time.time()
    for it in range(pc.iters):
        s = min(1.0, (it+1)/pc.warmup) * 0.5*(1 + np.cos(np.pi*it/pc.iters))
        for gparam in opt.param_groups:
            gparam["lr"] = pc.lr*s*gparam.get("lr_scale", 1.0)
        L_obs, L_pde, L_bc = losses(*draw_batch(pc.n_int, pc.n_bc))
        loss = L_obs + pc.lam_pde*L_pde + pc.lam_bc*L_bc
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and ((it+1) % pc.log_every == 0 or it == 0):
            hist.append((it+1, L_obs.item(), L_pde.item(), L_bc.item()))
            print(f"  it {it+1:6d}  L_obs={L_obs.item():.3e}  "
                  f"L_pde={L_pde.item():.3e}  L_bc={L_bc.item():.3e}  "
                  f"beta=({beta[0].item():+.3f},{beta[1].item():+.3f})", flush=True)

    # ---- stage 2: L-BFGS on fixed (large) point sets -------------------------
    if pc.lbfgs_iters > 0:
        xy_f, col_f, ncol_f, dgr_f, dgi_f = draw_batch(pc.lbfgs_n_int, pc.lbfgs_n_bc)
        xy_f, col_f = xy_f.detach(), col_f.detach()
        params = list(net.parameters()) + ([beta] if learn_beta else [])
        lb = torch.optim.LBFGS(params, lr=1.0, max_iter=pc.lbfgs_iters,
                               history_size=50, line_search_fn="strong_wolfe",
                               tolerance_grad=1e-12, tolerance_change=1e-14)
        n_eval = [0]

        def closure():
            lb.zero_grad()
            L_obs, L_pde, L_bc = losses(xy_f.clone().requires_grad_(True),
                                        col_f.clone().requires_grad_(True),
                                        ncol_f, dgr_f, dgi_f)
            loss = L_obs + pc.lam_pde*L_pde + pc.lam_bc*L_bc
            loss.backward()
            n_eval[0] += 1
            if verbose and n_eval[0] % 200 == 0:
                print(f"  lbfgs eval {n_eval[0]:5d}  L_obs={L_obs.item():.3e}  "
                      f"L_pde={L_pde.item():.3e}  L_bc={L_bc.item():.3e}  "
                      f"beta=({beta[0].item():+.3f},{beta[1].item():+.3f})", flush=True)
            return loss
        lb.step(closure)

    train_s = time.time() - t0
    beta_hat = complex(beta[0].item(), beta[1].item())
    return net, beta_hat, {"mics": mics, "train_s": train_s, "hist": hist}


# %% Field callables (plug into Method B's evaluation) -------------------------
def make_field_fns(net, beta_hat, cfg: b.Config, dev="cpu", chunk=4096):
    src = np.array([cfg.src])
    dt = net.L.dtype

    def field_fn(pts):
        out = np.empty(len(pts), complex)
        with torch.no_grad():
            for i in range(0, len(pts), chunk):
                o = net(torch.tensor(pts[i:i+chunk], dtype=dt,
                                     device=dev)).cpu().numpy()
                out[i:i+chunk] = o[:, 0] + 1j*o[:, 1]
        return out + beta_hat*b.G(pts, src, cfg.k)[:, 0]

    def gradfield_fn(pts):
        out = np.empty((len(pts), 2), complex)
        for i in range(0, len(pts), chunk):
            x = torch.tensor(pts[i:i+chunk], dtype=dt,
                             device=dev).requires_grad_(True)
            o = net(x)
            gu = torch.autograd.grad(o[:, 0].sum(), x, retain_graph=True)[0]
            gv = torch.autograd.grad(o[:, 1].sum(), x)[0]
            out[i:i+chunk] = gu.cpu().numpy() + 1j*gv.cpu().numpy()
        return out + beta_hat*b.gradG(pts, src, cfg.k)[:, 0, :]

    return field_fn, gradfield_fn


# %% Main experiment -----------------------------------------------------------
def run(cfg: b.Config, pc: PinnConfig, verbose=True, make_plots=True, tag="", gt=None):
    if verbose:
        print(f"--- Method A PINN  (f={cfg.f:.0f} Hz, M={cfg.M}, obs={cfg.use_obs_rows}, "
              f"known_beta={cfg.known_strength}, lam_pde={pc.lam_pde}, "
              f"lam_bc={pc.lam_bc}, iters={pc.iters}+{pc.lbfgs_iters} lbfgs, "
              f"{pc.depth}x{pc.width}, disp_frac={pc.disp_frac}, "
              f"wall_frac={pc.wall_frac}) ---", flush=True)
    net, beta_hat, info = train(cfg, pc, verbose=verbose, gt=gt)
    if pc.save and tag:
        torch.save({"state_dict": net.state_dict(), "beta": beta_hat,
                    "cfg": dataclasses.asdict(cfg), "pc": dataclasses.asdict(pc)},
                   CACHE / f"pinn_{tag}.pt")
    field_fn, gradfield_fn = make_field_fns(net, beta_hat, cfg, dev=pc.device)

    # evaluation: identical grid / mask / held-out points as Method B
    pts, shp = b.eval_grid(cfg)
    p_gt  = b.gt_grid_cached(cfg, pts) if gt is None else gt(pts)
    p_est = field_fn(pts)

    src = np.array([cfg.src])
    g_direct = cfg.beta_true*b.G(pts, src, cfg.k)[:, 0]
    p_gt_refl  = p_gt - g_direct
    p_est_refl = p_est - beta_hat*b.G(pts, src, cfg.k)[:, 0]
    mask = np.linalg.norm(pts - src, axis=1) > cfg.mask_radius

    colH, ncolH = b.boundary_points(cfg, cfg.col_spacing_frac*cfg.wavelength,
                                    0.0, stagger=0.5)
    metrics = {
        "NMSE_refl_dB":  b.nmse_db(p_est_refl, p_gt_refl),
        "NMSE_total_dB": b.nmse_db(p_est[mask], p_gt[mask]),
        "beta_err":      abs(beta_hat - cfg.beta_true),
        "BC_res_est":    b.bc_residual(cfg, colH, ncolH, field_fn, gradfield_fn),
        "train_s":       info["train_s"], "M": cfg.M,
        "lam_pde": pc.lam_pde, "lam_bc": pc.lam_bc, "iters": pc.iters,
    }
    if verbose:
        for k_, v in metrics.items():
            print(f"  {k_:14s}: {v:.4g}" if isinstance(v, float) else f"  {k_:14s}: {v}")

    if make_plots:
        plot_fields(cfg, pts, shp, p_gt, p_est, info["mics"], tag=tag)
    return metrics


def plot_fields(cfg, pts, shp, p_gt, p_est, mics, tag=""):
    err = np.abs(p_est - p_gt)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    ext = [0, cfg.Lx, 0, cfg.Ly]
    vmax = np.percentile(np.abs(p_gt.real), 99)
    for ax, z, ttl, cm, vv in [
        (axes[0], p_gt.real.reshape(shp),  "Ground truth  Re(p)", "RdBu_r", vmax),
        (axes[1], p_est.real.reshape(shp), "PINN estimate  Re(p)", "RdBu_r", vmax),
        (axes[2], np.log10(err+1e-12).reshape(shp), "log10 |error|", "magma", None)]:
        im = ax.imshow(z, origin="lower", extent=ext, cmap=cm,
                       vmin=None if vv is None else -vv, vmax=vv)
        ax.plot(*np.array(cfg.src), marker="*", ms=14, c="k")
        if cfg.use_obs_rows:
            ax.scatter(mics[:, 0], mics[:, 1], marker="x", c="k", s=40)
        ax.set_title(ttl); ax.set_xlim(-0.5, cfg.Lx+0.5); ax.set_ylim(-0.5, cfg.Ly+0.5)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fp = FIGS / f"method_a{('_'+tag) if tag else ''}.png"
    fig.savefig(fp, dpi=150); print(f"  figure -> {fp}")
    plt.close(fig)


# %% Sweeps (paper tables) -----------------------------------------------------
def sweep_lam_bc(cfg, pc, lams=(0.0, 0.1, 1.0, 10.0, 100.0)):
    out = {}
    for lam in lams:
        m = run(cfg, dataclasses.replace(pc, lam_bc=lam),
                verbose=False, make_plots=False, tag=f"lambc{lam:g}")
        out[lam] = m
        print(f"lam_bc={lam:7g}  NMSE={m['NMSE_total_dB']:7.2f} dB  "
              f"BCres={m['BC_res_est']:.3g}  beta_err={m['beta_err']:.3g}", flush=True)
    return out


def sweep_M(cfg, pc, Ms=(5, 10, 20)):
    out = {}
    for M in Ms:
        m = run(dataclasses.replace(cfg, M=M), pc, verbose=False, make_plots=False,
                tag=f"M{M}")
        out[M] = m
        print(f"M={M:3d}  NMSE={m['NMSE_total_dB']:7.2f} dB  "
              f"BCres={m['BC_res_est']:.3g}  beta_err={m['beta_err']:.3g}", flush=True)
    return out


# %% Entry point ---------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--lbfgs", type=int, default=0)
    ap.add_argument("--M", type=int, default=10)
    ap.add_argument("--f", type=float, default=None, help="override frequency [Hz]")
    ap.add_argument("--loss", type=float, default=None, help="override medium loss")
    ap.add_argument("--beta_imp", type=float, default=0.0, help="wall admittance (>0 absorbing); uses FEM GT")
    ap.add_argument("--fem_h", type=float, default=0.02)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--lam_pde", type=float, default=1.0)
    ap.add_argument("--lam_bc", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--w0_first", type=float, default=90.0)
    ap.add_argument("--disp_frac", type=float, default=0.0)
    ap.add_argument("--out_scale", type=float, default=None)
    ap.add_argument("--wall_frac", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta_lr_mult", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--sweep", choices=["lam_bc", "M"], default=None)
    ap.add_argument("--bvp", action="store_true",
                    help="pure BVP check: known beta, no observations (cf. B bc_only)")
    args = ap.parse_args()

    cfg = dataclasses.replace(b.Config(), M=args.M, seed=args.seed,
                              known_strength=args.bvp, use_obs_rows=not args.bvp)
    if args.f is not None:
        cfg = dataclasses.replace(cfg, f=args.f)
    if args.loss is not None:
        cfg = dataclasses.replace(cfg, loss=args.loss)
    gt = None
    if args.beta_imp != 0.0:
        import fem_gt
        cfg = dataclasses.replace(cfg, beta_imp=args.beta_imp)
        fem = fem_gt.FemRoom(fem_gt.tensor_mesh(cfg.Lx, cfg.Ly, args.fem_h), cfg.k, cfg.src,
                             cfg.beta_true, beta_imp=cfg.beta_imp)
        gt = fem.total
        print(f"FEM GT with impedance walls: beta_imp={cfg.beta_imp}, ndof={fem.ndof}", flush=True)
    pc = PinnConfig(iters=args.iters, lbfgs_iters=args.lbfgs,
                    lam_pde=args.lam_pde, lam_bc=args.lam_bc,
                    width=args.width, depth=args.depth,
                    w0_first=args.w0_first, disp_frac=args.disp_frac,
                    out_scale=args.out_scale,
                    wall_frac=args.wall_frac, lr=args.lr,
                    beta_lr_mult=args.beta_lr_mult, device=args.device,
                    dtype=args.dtype, seed=args.seed)
    print(f"lambda = {cfg.wavelength:.3f} m,  k0 = {cfg.k0:.2f} rad/m", flush=True)

    if args.sweep == "lam_bc":
        sweep_lam_bc(cfg, pc)
    elif args.sweep == "M":
        sweep_M(cfg, pc)
    else:
        run(cfg, pc, tag=args.tag, gt=gt)

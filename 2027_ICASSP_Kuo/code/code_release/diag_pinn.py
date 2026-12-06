# Diagnostics for a saved Method-A model (cache/pinn_<tag>.pt):
#   panel 1: GT reflected field Re(p_refl)          panel 2: network N_theta Re
#   panel 3: |(lap + k^2) N| / k0^2 (PDE residual map, log10)
#   panel 4: |d p_hat/dn| / k0 along the wall perimeter (BC residual profile)
# Prints energy ratios so "N ~ 0 + boundary layer" type failures are obvious.
#
# Run: uv run --with numpy --with scipy --with matplotlib --with torch python diag_pinn.py <tag> [<tag> ...]
import sys
import dataclasses
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import method_b_esm as b
import method_a_pinn as a


def load(tag):
    ck = torch.load(a.CACHE / f"pinn_{tag}.pt", weights_only=False)
    cfg = b.Config(**ck["cfg"])
    pc = a.PinnConfig(**ck["pc"])
    net = a.Siren(cfg, pc)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return cfg, pc, net, ck["beta"]


def pde_residual(net, pts, cfg, chunk=4096):
    k2 = cfg.k**2
    out = np.empty(len(pts), complex)
    for i in range(0, len(pts), chunk):
        x = torch.tensor(pts[i:i+chunk], dtype=torch.float32).requires_grad_(True)
        o = net(x)
        lu, lv = a.laplacian(o, x)
        N = (o[:, 0] + 1j*o[:, 1]).detach().numpy()
        lap = (lu + 1j*lv).detach().numpy()
        out[i:i+chunk] = lap + k2*N
    return out / cfg.k0**2


def main(tag):
    cfg, pc, net, beta_hat = load(tag)
    field_fn, gradfield_fn = a.make_field_fns(net, beta_hat, cfg)
    pts, shp = b.eval_grid(cfg)
    src = np.array([cfg.src])

    p_gt = b.gt_grid_cached(cfg, pts)
    p_refl_gt = p_gt - cfg.beta_true*b.G(pts, src, cfg.k)[:, 0]
    N = field_fn(pts) - beta_hat*b.G(pts, src, cfg.k)[:, 0]
    res = pde_residual(net, pts, cfg)

    # BC residual profile along the wall (dense, ordered by perimeter)
    wall, nw = b.boundary_points(cfg, cfg.wavelength/50, 0.0)
    dpdn = np.einsum('nd,nd->n', gradfield_fn(wall), nw)/cfg.k0
    p_wall = field_fn(wall)

    rms = lambda z: np.sqrt(np.mean(np.abs(z)**2))
    print(f"=== {tag} ===  beta_hat={beta_hat:.3f}")
    print(f"  rms |p_refl GT|      = {rms(p_refl_gt):.4f}")
    print(f"  rms |N_theta|        = {rms(N):.4f}   (ratio {rms(N)/rms(p_refl_gt):.3f})")
    print(f"  rms |N - p_refl|     = {rms(N-p_refl_gt):.4f}   NMSE_refl = {b.nmse_db(N, p_refl_gt):.2f} dB")
    print(f"  rms PDE res /k0^2    = {rms(res):.2e}  (relative to rms N: {rms(res)/max(rms(N),1e-12):.2e})")
    # is the residual concentrated near the walls?
    d_wall = -b.sdf(pts, cfg)
    near = d_wall < 0.5*cfg.wavelength
    print(f"  PDE res rms  near-wall(<lambda/2) / interior = "
          f"{rms(res[near]):.2e} / {rms(res[~near]):.2e}")
    print(f"  wall: rms |dp/dn|/k0 = {rms(dpdn):.2e},  rms |p| = {rms(p_wall):.4f},  "
          f"ratio = {rms(dpdn)/rms(p_wall):.3f}")

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4), constrained_layout=True)
    ext = [0, cfg.Lx, 0, cfg.Ly]
    vmax = np.percentile(np.abs(p_refl_gt.real), 99)
    for ax, z, ttl, cm, vv in [
        (axes[0], p_refl_gt.real.reshape(shp), "GT reflected  Re", "RdBu_r", vmax),
        (axes[1], N.real.reshape(shp), r"$N_\theta$  Re (same scale)", "RdBu_r", vmax),
        (axes[2], np.log10(np.abs(res)+1e-12).reshape(shp),
         r"log10 |($\nabla^2+k^2$)N| / k0$^2$", "magma", None)]:
        im = ax.imshow(z, origin="lower", extent=ext, cmap=cm,
                       vmin=None if vv is None else -vv, vmax=vv)
        ax.plot(*np.array(cfg.src), marker="*", ms=12, c="k")
        ax.set_title(ttl); fig.colorbar(im, ax=ax, shrink=0.85)
    s = np.arange(len(wall))/len(wall)*2*(cfg.Lx+cfg.Ly)
    axes[3].semilogy(s, np.abs(dpdn), lw=0.8, label=r"|$\partial\hat p/\partial n$|/k0")
    axes[3].semilogy(s, np.abs(p_wall), lw=0.8, alpha=0.6, label=r"|$\hat p$| on wall")
    axes[3].set_xlabel("perimeter coordinate [m]"); axes[3].legend(fontsize=8)
    axes[3].set_title("BC residual along the wall"); axes[3].grid(alpha=0.3)
    fp = a.FIGS / f"diag_{tag}.png"
    fig.savefig(fp, dpi=140); plt.close(fig)
    print(f"  figure -> {fp}")


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        main(tag)

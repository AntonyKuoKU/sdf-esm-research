# =============================================================================
# Reproduces the two overview figures of the paper:
#   paper/figs/fig1_overview.png  (user view: SDF -> field, L-room and pillar room)
#   paper/figs/fig2_pipeline.png  (technical view: level sets / basis / linear system)
# Run: uv run --with numpy --with scipy --with matplotlib --with scikit-fem --with gmsh python make_paper_figs.py
# =============================================================================
import dataclasses, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Arc
import method_b_esm as b, method_b_anyroom as A
from geometry_sdf import SDFGeometry, detect_corners
from corner_basis import solve_esm_aug, corner_bases_from_sdf
from skfem import Basis, ElementTriP2
import fem_gt
os.makedirs("paper/figs", exist_ok=True); os.makedirs("cache", exist_ok=True)

def solve_room(room, h, seed):
    """10 mics, lambda/4 sources, auto corners; FEM reference at mesh h. Cached."""
    R = A.ROOMS[room]; geo = SDFGeometry(R["sdf"](), R["bbox"])
    cfg = dataclasses.replace(b.Config(), M=10, src=R["src"], es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=False)
    lam = cfg.wavelength; src = np.array([cfg.src]); rng = np.random.default_rng(seed)
    mics = geo.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=src[0], avoid_r=cfg.mic_margin)
    Zes, _ = geo.level_set(cfg.delta_frac*lam, lam/4); col, ncol = geo.level_set(0.0, lam/5)
    pts, shp, inside = geo.eval_grid(0.03); pin = pts[inside]
    cache = f"cache/fig1_{room}.npz"
    if os.path.exists(cache):
        d = np.load(cache); return geo, cfg, d["mics"], pts, shp, inside, d["p_gt"], d["p_est"], Zes
    mesh = R["mesh"](h); basis = Basis(mesh, ElementTriP2()); fem = fem_gt.FemRoom(mesh, cfg.k, cfg.src, cfg.beta_true)
    p_gt = cfg.beta_true*b.G(pin, src, cfg.k)[:, 0] + basis.probes(pin.T) @ fem.u
    p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + basis.probes(mics.T) @ fem.u
    ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
    p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
    est, grad, bh, _ = solve_esm_aug(cfg, mics, p_obs, Zes, col, ncol, corner_bases_from_sdf(geo, cfg.k, 2))
    p_est = est(pin); np.savez(cache, p_gt=p_gt, p_est=p_est, mics=mics)
    return geo, cfg, mics, pts, shp, inside, p_gt, p_est, Zes

data = {r: solve_room(r, h, s) for r, h, s in [("lroom", 0.02, 3), ("pillar", 0.04, 5)]}
xs = np.arange(-0.7, 4.7, 0.02); ys = np.arange(-0.7, 6.7, 0.02); X, Y = np.meshgrid(xs, ys)

# ---------------- Fig. 1: user view --------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.9))
for j, (room, (geo, cfg, mics, pts, shp, inside, p_gt, p_est, Zes)) in enumerate(data.items()):
    src = np.array(cfg.src); mask = np.linalg.norm(pts[inside]-src, axis=1) > cfg.mask_radius
    nm = b.nmse_db(p_est[mask], p_gt[mask]); print(f"Fig.1 {room}: NMSE_total = {nm:.1f} dB")
    PHI = geo.sdf(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
    ax = axes[2*j]
    ax.imshow(PHI, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="coolwarm", vmin=-1.5, vmax=1.5, alpha=0.9)
    ax.contour(X, Y, PHI, levels=[0.0], colors="k", linewidths=2)
    ax.contour(X, Y, PHI, levels=[-1.0, -0.5, 0.5, 1.0], colors="white", linewidths=0.5, alpha=0.6)
    ax.scatter(mics[:, 0], mics[:, 1], marker="x", c="k", s=45, lw=1.8); ax.plot(src[0], src[1], "*", ms=13, c="yellow", mec="k")
    q = np.array([1.0, 1.0]) if room == "lroom" else np.array([1.0, 4.8])
    ax.annotate("", xy=(0.0, q[1]), xytext=q, arrowprops=dict(arrowstyle="<->", color="k", lw=1.4))
    ax.text(q[0]/2, q[1]+0.22, r"$\phi(\mathbf{r})$", ha="center", fontsize=10)
    ax.set_title(("Input: room as an SDF $\\phi(\\mathbf{r})$\n= signed distance to the wall,\n$\\phi<0$ inside, $\\phi=0$ on the wall" if j == 0
                  else "Another shape: only $\\phi$ changes\n(shoebox with a pillar)"), fontsize=9)
    ax.set_aspect("equal"); ax.set_xlim(-0.7, 4.7); ax.set_ylim(-0.7, 6.7); ax.axis("off")
    ax = axes[2*j+1]
    def full(v):
        z = np.full(len(pts), np.nan); z[inside] = v; return z.reshape(shp)
    vmax = np.percentile(np.abs(p_gt.real), 99)
    ax.imshow(full(p_est.real), origin="lower", extent=[0, 4, 0, 6], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.contour(X, Y, PHI, levels=[0.0], colors="k", linewidths=2)
    ax.scatter(mics[:, 0], mics[:, 1], marker="x", c="k", s=35, lw=1.4); ax.plot(src[0], src[1], "*", ms=11, c="yellow", mec="k")
    ax.set_title(("Output: sound field everywhere\nclosed form, 19 ms, no mesh, no training\nNMSE vs FEM: $%.0f$ dB" % nm) if j == 0
                 else "Same solver, same code\nNMSE vs FEM: $%.0f$ dB" % nm, fontsize=9)
    ax.set_aspect("equal"); ax.set_xlim(-0.7, 4.7); ax.set_ylim(-0.7, 6.7); ax.axis("off")
fig.subplots_adjust(wspace=0.02, left=0.005, right=0.995, top=0.84, bottom=0.03)
for x0, x1 in ((0.245, 0.275), (0.745, 0.775)):
    fig.patches.append(FancyArrowPatch((x0, 0.47), (x1, 0.47), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=26, lw=2.5, color="tab:blue"))
fig.text(0.26, 0.55, "10 mics\n+ $\\phi$", ha="center", va="bottom", fontsize=8.5, color="tab:blue")
fig.text(0.76, 0.55, "10 mics\n+ $\\phi$", ha="center", va="bottom", fontsize=8.5, color="tab:blue")
fig.savefig("paper/figs/fig1_overview.png", dpi=200); print("saved paper/figs/fig1_overview.png")

# ---------------- Fig. 2: technical pipeline -----------------------------------
geo, cfg, mics, pts, shp, inside, p_gt, p_est, Zes = data["lroom"]; lam = cfg.wavelength
fig = plt.figure(figsize=(9.6, 3.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.85, 1.15], wspace=0.06, left=0.01, right=0.99, top=0.9, bottom=0.03)
ax = fig.add_subplot(gs[0])
xs2 = np.arange(-0.6, 4.6, 0.02); ys2 = np.arange(-0.6, 6.6, 0.02); X2, Y2 = np.meshgrid(xs2, ys2)
PHI = geo.sdf(np.stack([X2.ravel(), Y2.ravel()], 1)).reshape(X2.shape)
ax.imshow(PHI, origin="lower", extent=[xs2[0], xs2[-1], ys2[0], ys2[-1]], cmap="coolwarm", vmin=-1.2, vmax=1.2, alpha=0.8)
ax.contour(X2, Y2, PHI, levels=[0.0], colors="k", linewidths=2)
ax.contour(X2, Y2, PHI, levels=[cfg.delta_frac*lam], colors="tab:green", linewidths=1.6, linestyles="--")
ax.scatter(Zes[::2, 0], Zes[::2, 1], s=6, c="tab:green")
colq, ncolq = geo.level_set(0.0, 0.45); ax.quiver(colq[:, 0], colq[:, 1], ncolq[:, 0], ncolq[:, 1], scale=14, width=0.006, color="tab:red")
c = [c for c in detect_corners(geo) if c["reentrant"]][0]
ax.add_patch(Arc(c["pos"], 0.9, 0.9, angle=0, theta1=90, theta2=360, color="tab:purple", lw=2)); ax.plot(*c["pos"], "o", ms=7, c="tab:purple")
ax.text(1.0, 2.2, r"$\alpha=270^\circ$" "\n" r"where $\nabla\phi$ jumps", color="tab:purple", fontsize=8.5, ha="center", va="center")
ax.text(4.75, 4.6, r"$\{\phi=0\}$: collocation" "\n" r"$\nabla\phi$: normals", fontsize=8.5, ha="left", va="center")
ax.text(4.75, 1.6, r"$\{\phi=+\delta\}$:" "\n" "equivalent\nsources", fontsize=8.5, ha="left", va="center", color="tab:green")
ax.text(3.0, 4.6, r"$\phi>0$", fontsize=9, ha="center", color="white"); ax.text(1.0, 0.7, r"$\phi<0$", fontsize=9, ha="center", color="white")
ax.set_title("(a) geometry from the SDF $\\phi$ only", fontsize=10); ax.set_aspect("equal"); ax.set_xlim(-0.6, 7.2); ax.set_ylim(-0.6, 6.6); ax.axis("off")
ax = fig.add_subplot(gs[1]); ax.axis("off"); ax.set_title("(b) exact Helmholtz basis", fontsize=10)
ax.text(0.5, 0.86, r"$\hat p(\mathbf{r})=\beta\,G(\mathbf{r},\mathbf{s})$", fontsize=11, ha="center", transform=ax.transAxes)
ax.text(0.5, 0.72, r"$+\sum_b \gamma_b\,G(\mathbf{r},\mathbf{z}_b)$", fontsize=11, ha="center", transform=ax.transAxes, color="tab:green")
ax.text(0.5, 0.58, r"$+\sum_n c_n\,J_{\nu_n}(kr)\cos(\nu_n\varphi)$", fontsize=11, ha="center", transform=ax.transAxes, color="tab:purple")
ax.text(0.5, 0.42, "direct field (known position)\nequivalent sources on $\\{\\phi=+\\delta\\}$\nwedge functions at detected corners", fontsize=8.5, ha="center", va="top", transform=ax.transAxes)
ax.text(0.5, 0.1, "every term solves\n$(\\nabla^2+k^2)p=0$ exactly", fontsize=9, ha="center", transform=ax.transAxes, bbox=dict(boxstyle="round", fc="#fff5d6", ec="tab:orange"))
ax = fig.add_subplot(gs[2]); ax.axis("off"); ax.set_title("(c) one closed-form linear solve", fontsize=10); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
ax.add_patch(Rectangle((0.3, 6.2), 4.2, 1.6, fc="#dbe9ff", ec="k")); ax.text(2.4, 7.0, r"$\mathbf{A}_{\mathrm{obs}}$: $G$ at microphones", ha="center", va="center", fontsize=8)
ax.add_patch(Rectangle((0.3, 2.2), 4.2, 4.0, fc="#ffe3e3", ec="k")); ax.text(2.4, 4.2, r"$\mathbf{A}_{\mathrm{bc}}$: $(\partial_n-\mathrm{i}k\eta)$" "\n" r"at $\{\phi=0\}$ with $\nabla\phi$", ha="center", va="center", fontsize=8)
ax.add_patch(Rectangle((4.9, 2.2), 1.0, 5.6, fc="#eeeeee", ec="k")); ax.text(5.4, 5.0, r"$\mathbf{x}$", ha="center", va="center", fontsize=11)
ax.text(5.4, 1.5, r"$[\boldsymbol{\gamma};\mathbf{c};\beta]$", ha="center", va="center", fontsize=9)
ax.text(6.35, 5.0, "=", fontsize=14, ha="center", va="center")
ax.add_patch(Rectangle((6.9, 6.2), 1.0, 1.6, fc="#dbe9ff", ec="k")); ax.text(7.4, 7.0, r"$\tilde{\mathbf{p}}$", ha="center", va="center", fontsize=11)
ax.add_patch(Rectangle((6.9, 2.2), 1.0, 4.0, fc="#ffe3e3", ec="k")); ax.text(7.4, 4.2, r"$\mathbf{0}$", ha="center", va="center", fontsize=11)
ax.text(8.1, 7.0, "$M$ mics", fontsize=8.5, va="center"); ax.text(8.1, 4.2, "$N_c$ wall\npoints", fontsize=8.5, va="center")
ax.text(4.4, 0.4, "weighted least squares, closed form (ms);\nnew source/mic layout = re-solve only", ha="center", fontsize=8.5)
fig.savefig("paper/figs/fig2_pipeline.png", dpi=200); print("saved paper/figs/fig2_pipeline.png")

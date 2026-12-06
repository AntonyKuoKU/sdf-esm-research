# =============================================================================
# Method B on ANY room given only (a) an SDF and (b) a reference FEM mesh.
#   geometry  : SDFGeometry  -> collocation, normals, equivalent sources,
#               re-entrant corners (auto-detected) -> wedge bases
#   reference : FEM (fem_gt.FemRoom) on a boundary-conforming mesh
#   solver    : corner_basis.solve_esm_aug  (Method B rows + wedge columns)
# Rooms: "lroom" (tensor mesh), "pillar" (shoebox minus a cylinder, gmsh mesh)
# Run: uv run --with numpy --with scipy --with matplotlib --with scikit-fem --with gmsh python method_b_anyroom.py --room pillar [--h 0.02] [--M 10] [--check_mesh]
# =============================================================================
import argparse, dataclasses, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skfem import MeshTri, Basis, ElementTriP2

import method_b_esm as b
import fem_gt
from geometry_sdf import SDFGeometry, sdf_shoebox, sdf_lroom, sdf_difference, detect_corners
from corner_basis import solve_esm_aug, corner_bases_from_sdf

FIGS = Path("figs"); FIGS.mkdir(exist_ok=True)


def gmsh_mesh(h, Lx=4.0, Ly=6.0, holes=()):
    """Boundary-conforming triangulation of [0,Lx]x[0,Ly] minus circular holes."""
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    rect = gmsh.model.occ.addRectangle(0, 0, 0, Lx, Ly)
    cut = [(2, gmsh.model.occ.addDisk(cx, cy, 0, r, r)) for cx, cy, r in holes]
    if cut:
        gmsh.model.occ.cut([(2, rect)], cut)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", h); gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    p = np.array(coords).reshape(-1, 3)[:, :2]
    _, elts, nodes = gmsh.model.mesh.getElements(2)
    t = np.array(nodes[0]).reshape(-1, 3) - 1
    remap = {tag: i for i, tag in enumerate(tags)}
    t = np.vectorize(lambda x: remap[x+1])(t)
    gmsh.finalize()
    return MeshTri(p.T.copy(), t.T.copy())


ROOMS = {
    "lroom": dict(sdf=lambda: sdf_lroom(4, 6, 2, 3), bbox=(0, 0, 4, 6), src=(1.3, 2.1),
                  mesh=lambda h: fem_gt.tensor_mesh(4, 6, h, cutout=(2, 3)),
                  outline=[(0,0),(4,0),(4,3),(2,3),(2,6),(0,6),(0,0)]),
    "pillar": dict(sdf=lambda: sdf_difference(sdf_shoebox(4, 6),
                                              lambda p: np.linalg.norm(p - np.array([2.6, 3.8]), axis=1) - 0.4),
                   bbox=(0, 0, 4, 6), src=(1.3, 2.1),
                   mesh=lambda h: gmsh_mesh(h, holes=[(2.6, 3.8, 0.4)]),
                   outline=[(0,0),(4,0),(4,6),(0,6),(0,0)], hole=(2.6, 3.8, 0.4)),
}


def run(cfg, room, h=0.02, n_corner=2, verbose=True, make_plots=True, tag="", basis_cache={}):
    rng = np.random.default_rng(cfg.seed)
    lam = cfg.wavelength
    R = ROOMS[room]
    geo = SDFGeometry(R["sdf"](), R["bbox"])
    src = np.array([cfg.src])
    assert geo.inside(src)[0]

    # --- geometry from the SDF only ---
    t0 = time.time()
    Zes, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam)
    col, ncol = geo.level_set(0.0, cfg.col_spacing_frac*lam)
    colH, ncolH = geo.level_set(0.0, cfg.col_spacing_frac*lam, stagger=0.5)
    extra = corner_bases_from_sdf(geo, cfg.k, n_corner) if n_corner > 0 else None
    t_geo = time.time() - t0
    mics = geo.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=src[0], avoid_r=cfg.mic_margin)

    # --- FEM reference (mesh cached per room/h) ---
    key = (room, h)
    if key not in basis_cache:
        mesh = R["mesh"](h); basis_cache[key] = (mesh, Basis(mesh, ElementTriP2()))
    mesh, basis = basis_cache[key]
    t0 = time.time()
    fem = fem_gt.FemRoom(mesh, cfg.k, cfg.src, cfg.beta_true, beta_imp=cfg.beta_imp)
    t_fem = time.time() - t0
    pts, shp, inside = geo.eval_grid(cfg.grid_h); pin = pts[inside]
    p_refl_gt = basis.probes(pin.T) @ fem.u
    p_gt = cfg.beta_true*b.G(pin, src, cfg.k)[:, 0] + p_refl_gt
    p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + basis.probes(mics.T) @ fem.u
    ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
    p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))

    # --- Method B ---
    t0 = time.time()
    est, est_grad, beta_hat, diag = solve_esm_aug(cfg, mics, p_obs, Zes, col, ncol, extra)
    t_B = time.time() - t0
    p_est = est(pin); p_er = est(pin, with_direct=False)
    mask = np.linalg.norm(pin - src, axis=1) > cfg.mask_radius
    metrics = {"NMSE_refl_dB": b.nmse_db(p_er, p_refl_gt), "NMSE_total_dB": b.nmse_db(p_est[mask], p_gt[mask]),
               "beta_err": abs(beta_hat - cfg.beta_true),
               "BC_res_est": b.bc_residual(cfg, colH, ncolH, est, est_grad),
               "cond": diag["cond"], "B": diag["n_es"], "n_corner_fn": diag["n_extra"], "Nc": diag["n_col"],
               "M": cfg.M, "fem_ndof": fem.ndof, "t_geo_s": t_geo, "t_fem_s": t_fem, "t_B_s": t_B}
    if verbose:
        print(f"--- Method B, {room} (f={cfg.f:.0f} Hz, M={cfg.M}, obs={cfg.use_obs_rows}, bc={cfg.use_bc_rows}, "
              f"known_beta={cfg.known_strength}, beta_imp={cfg.beta_imp}) ---")
        for k_, v in metrics.items():
            print(f"  {k_:14s}: {v:.4g}" if isinstance(v, float) else f"  {k_:14s}: {v}")
    if make_plots:
        plot(cfg, R, pts, shp, inside, p_gt, p_est, mics, Zes, f"{room}_{tag}" if tag else room)
    return metrics


def plot(cfg, R, pts, shp, inside, p_gt, p_est, mics, Zes, tag):
    def full(v):
        z = np.full(len(pts), np.nan + 0j); z[inside] = v; return z
    x0, y0, x1, y1 = R["bbox"]
    err = np.abs(full(p_est) - full(p_gt))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    vmax = np.percentile(np.abs(p_gt.real), 99)
    for ax, z, ttl, cm, vv in [
        (axes[0], full(p_gt).real.reshape(shp), "Ground truth (FEM)  Re(p)", "RdBu_r", vmax),
        (axes[1], full(p_est).real.reshape(shp), "ESM estimate  Re(p)", "RdBu_r", vmax),
        (axes[2], np.log10(err + 1e-12).reshape(shp), "log10 |error|", "magma", None)]:
        im = ax.imshow(z, origin="lower", extent=[x0, x1, y0, y1], cmap=cm, vmin=None if vv is None else -vv, vmax=vv)
        ax.plot(*np.array(cfg.src), marker="*", ms=14, c="k")
        if cfg.use_obs_rows: ax.scatter(mics[:, 0], mics[:, 1], marker="x", c="k", s=40)
        ax.scatter(Zes[:, 0], Zes[:, 1], s=4, c="tab:green")
        ax.set_title(ttl); ax.set_xlim(x0-0.5, x1+0.5); ax.set_ylim(y0-0.5, y1+0.5)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fp = FIGS / f"method_b_{tag}.png"; fig.savefig(fp, dpi=150); print(f"  figure -> {fp}"); plt.close(fig)


def check_mesh(room, cfg, hs=(0.04, 0.02)):
    R = ROOMS[room]; geo = SDFGeometry(R["sdf"](), R["bbox"])
    pts, shp, inside = geo.eval_grid(cfg.grid_h); pin = pts[geo.inside(pts, margin=0.03)]
    sols = []
    for h in hs:
        t0 = time.time(); mesh = R["mesh"](h); fem = fem_gt.FemRoom(mesh, cfg.k, cfg.src, cfg.beta_true)
        sols.append(fem.reflected(pin)); print(f"  {room}: FEM h={h} ndof={fem.ndof} [{time.time()-t0:.0f}s]", flush=True)
    print(f"  {room}: NMSE(h={hs[0]} vs h={hs[1]}) = {b.nmse_db(sols[0], sols[1]):.2f} dB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", default="pillar", choices=list(ROOMS))
    ap.add_argument("--h", type=float, default=0.02)
    ap.add_argument("--M", type=int, default=10)
    ap.add_argument("--n_corner", type=int, default=2)
    ap.add_argument("--check_mesh", action="store_true")
    args = ap.parse_args()
    cfg = dataclasses.replace(b.Config(), M=args.M, src=ROOMS[args.room]["src"])
    geo = SDFGeometry(ROOMS[args.room]["sdf"](), ROOMS[args.room]["bbox"])
    cs = detect_corners(geo)
    print(f"{args.room}: corners detected from the SDF: " +
          ", ".join(f"({c['pos'][0]:.2f},{c['pos'][1]:.2f}) {np.rad2deg(c['alpha']):.0f}°" + ("*" if c["reentrant"] else "") for c in cs) + "   (* = re-entrant -> wedge basis)")
    if args.check_mesh:
        check_mesh(args.room, cfg)
    m0 = run(dataclasses.replace(cfg, use_obs_rows=False, known_strength=True), args.room, args.h, args.n_corner, tag="bc_only")
    m1 = run(cfg, args.room, args.h, args.n_corner, tag="default")
    m2 = run(dataclasses.replace(cfg, use_bc_rows=False), args.room, args.h, args.n_corner, tag="no_bc")
    print(f"\n=== {args.room} summary (NMSE_total / NMSE_refl, dB) ===")
    for n, m in (("BC only (BVP)", m0), ("mics + BC", m1), ("mics only", m2)):
        print(f"  {n:16s}: {m['NMSE_total_dB']:7.2f} / {m['NMSE_refl_dB']:7.2f}")

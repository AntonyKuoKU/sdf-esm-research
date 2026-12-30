# 3-D FEM truth for the shoebox room 5 x 4 x 3 m (admittances and source of 09_3d_shoebox) with BOTH a smooth wall feature (12_3d_bump)
# and one rigid spherical object (15_3d_object) - the truth of the all-at-once identification (run_ident_all3d.py).
# Mesh: the unstructured mesh of the box minus the sphere of 15_3d_object/mesh_obj.py (h in the room, h / 2 on the sphere), raised to
# quadratic (isoparametric) tetrahedra; every node is then moved by the smooth map of 12_3d_bump/fem3d_bump.py that pushes the wall to
# its deformed position and decays linearly to zero at depth D = 1.5 m (the object must lie deeper than D, so it is not moved).
# Reflected-field formulation and solver as in 09_3d_shoebox/fem3d.py; beta = 0 on the object.
#   python fem3d_all.py --mesh mesh_obj_c3.3-2.5-1.4R0.4_h0.1.npz --feats "0:2.2:1.4:0.7:0.30" --freqs 100,200
#   feature = face:c1:c2:W:a  (face 0 x = 0 / 1 x = 5 / 2 y = 0 / 3 y = 4 / 4 floor / 5 ceiling; centre in the two in-plane coordinates;
#   W = radius [m]; a = height [m], > 0 into the room)
import argparse, time
from pathlib import Path
import numpy as np, scipy.sparse.linalg as spla
from skfem import MeshTet, MeshTet2, Basis, FacetBasis, ElementTetP2, BilinearForm, LinearForm, asm
from skfem.helpers import dot, grad
ap = argparse.ArgumentParser(); ap.add_argument("--mesh", required=True); ap.add_argument("--feats", default="0:2.2:1.4:0.7:0.30"); ap.add_argument("--freqs", default="100,200")
ap.add_argument("--solver", default="mumps", choices=["mumps", "splu"]); ap.add_argument("--tag", default="")
args = ap.parse_args(); HERE = Path(__file__).resolve().parent
mf = next(q for q in (Path(args.mesh), HERE/args.mesh, HERE.parent/"15_3d_object"/args.mesh) if q.exists()); md = np.load(mf); OBJ = md["obj"]; C, R = OBJ[:3], float(OBJ[3]); h = float(md["h"])
L = np.array([5.0, 4.0, 3.0]); SRC = np.array([1.1, 1.4, 1.2]); C0 = 343.0; D = 1.5
BETA = np.array([0.01 + 0.0j, 0.03 + 0.03j, 0.10 + 0.05j, 0.02 + 0.01j, 0.05 + 0.0j, 0.015 + 0.02j, 0.0j])   # faces x0, x1, y0, y1, z0, z1, object
FEATS = [(int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])) for p in (s.split(":") for s in args.feats.split(";"))]
NAME = "_".join(f"f{f}c{c1:g}-{c2:g}W{W:g}a{100*a:+.0f}" for f, c1, c2, W, a in FEATS) + f"_c{C[0]:g}-{C[1]:g}-{C[2]:g}R{R:g}"
for f, c1, c2, W, a in FEATS:                                   # the object must be outside the deformed layer of every feature
    ax, side = f//2, f % 2; assert (C[ax] - R if side == 0 else L[ax] - C[ax] - R) >= D, "the object lies inside the deformed layer of a feature"


def profile(rho, W, a):
    u = rho/W; out = np.zeros_like(u); m = u < 1; out[m] = a*np.exp(1.0 - 1.0/(1.0 - u[m]**2)); return out
def height(x, feat):
    f, c1, c2, W, a = feat; i, j = [q for q in range(3) if q != f//2]; return profile(np.hypot(x[:, i] - c1, x[:, j] - c2), W, a)
def deform(X):
    """reference coordinates (box minus sphere) -> physical coordinates"""
    x = X.copy()
    for feat in FEATS:
        ax, side = feat[0]//2, feat[0] % 2; hh = height(x, feat); s = x[:, ax] if side == 0 else L[ax] - x[:, ax]; s2 = s + hh*np.clip(1 - s/D, 0, None); x[:, ax] = s2 if side == 0 else L[ax] - s2
    return x
def undeform(x):
    X = x.copy()
    for feat in FEATS[::-1]:
        ax, side = feat[0]//2, feat[0] % 2; hh = height(X, feat); s2 = X[:, ax] if side == 0 else L[ax] - X[:, ax]; s = np.where(s2 < D, (s2 - hh)/(1 - hh/D), s2); X[:, ax] = s if side == 0 else L[ax] - s
    return X
def Gf(x, k): r = np.linalg.norm(x - SRC, axis=-1); return np.exp(1j*k*r)/(4*np.pi*r)
def face_of(x):                                                # physical boundary points -> face index (6 = object), through the reference domain
    X = undeform(x); d = np.stack([np.abs(X[:, 0]), np.abs(X[:, 0] - L[0]), np.abs(X[:, 1]), np.abs(X[:, 1] - L[1]), np.abs(X[:, 2]), np.abs(X[:, 2] - L[2]), np.abs(np.linalg.norm(X - C, axis=1) - R)], 1); return np.argmin(d, 1)
def wall_dist(x): X = undeform(x); return np.minimum(X, L - X).min(1)
def probe_points():
    rng = np.random.default_rng(0); mics = []
    while len(mics) < 200:
        p = 0.4 + rng.random(3)*(L - 0.8)                       # candidate sequence of 09; dropped: closer than 0.4 m to the source, a feature surface or the object
        if np.linalg.norm(p - SRC) > 0.4 and wall_dist(p[None])[0] >= 0.4 and np.linalg.norm(p - C) >= R + 0.4: mics.append(p)
    g = [np.arange(0.137, L[i], 0.2) for i in range(3)]; ev = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3); U = undeform(ev)
    return np.array(mics), ev[(np.linalg.norm(ev - SRC, axis=1) > 0.25) & np.all(U > 0.02, 1) & np.all(U < L - 0.02, 1) & (np.linalg.norm(ev - C, axis=1) > R + 0.05)]

t0 = time.time(); lin = MeshTet(md["p"], md["t"].astype(np.int64)); ref = MeshTet2.from_mesh(lin); mesh = MeshTet2(deform(ref.doflocs.T).T, ref.t)
blin = Basis(lin, ElementTetP2()); basis = Basis(mesh, ElementTetP2()); fb = FacetBasis(mesh, ElementTetP2())
assert np.array_equal(blin.element_dofs, basis.element_dofs) and np.allclose(blin.doflocs, ref.doflocs), "dof numbering of the straight and the deformed mesh differs"
K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), basis); Mm = asm(BilinearForm(lambda u, v, w: u*v), basis)
def beta_w(w): x = np.stack([c.ravel() for c in w.x], 1); return BETA[face_of(x)].reshape(w.x[0].shape)
Mbr = asm(BilinearForm(lambda u, v, w: np.real(beta_w(w))*u*v), fb); Mbi = asm(BilinearForm(lambda u, v, w: np.imag(beta_w(w))*u*v), fb)
vol = float(asm(LinearForm(lambda v, w: v), basis).sum()); area = [float(asm(LinearForm(lambda v, w: v*(face_of(np.stack([c.ravel() for c in w.x], 1)) == j).reshape(w.x[0].shape)), fb).sum()) for j in range(7)]
# probes: the point is pulled back to the reference domain and located in the straight mesh; the isoparametric element interpolates the
# deformation map to O(h^3), so the evaluation point is off by far less than a millimetre (as fem3d_bump.py)
mics, ev = probe_points(); t1 = time.time(); Pm = blin.probes(undeform(mics).T); Xe = undeform(ev); Pe = [blin.probes(Xe[i:i + 500].T) for i in range(0, len(ev), 500)]
chk = lambda x: np.cos(1.3*x[0] + 0.7*x[1])*np.sin(0.9*x[2] + 0.2)
print(f"mesh h {h} ({mf.name}), room {NAME}: {mesh.t.shape[1]} tets, {basis.N} dofs; assembly {t1 - t0:.0f} s, probes ({len(mics)} mic candidates, {len(ev)} evaluation points) {time.time() - t1:.0f} s; "
      f"volume {vol:.5f}, face areas {np.round(area, 4)} (sphere exact {4*np.pi*R**2:.4f}); probe check {np.abs(np.concatenate([P @ chk(basis.doflocs) for P in Pe]) - chk(ev.T)).max():.1e}", flush=True)
for f in [float(x) for x in args.freqs.split(",")]:
    k = 2*np.pi*f/C0*(1 + 0.01j); t0 = time.time()
    def g(w):
        x = np.stack([c.ravel() for c in w.x], 1); nn = np.stack([c.ravel() for c in w.n], 1); d = x - SRC; r = np.linalg.norm(d, axis=1); G = np.exp(1j*k*r)/(4*np.pi*r)
        return (-((1j*k - 1/r)*G*np.einsum("nd,nd->n", d, nn)/r - 1j*k*BETA[face_of(x)]*G)).reshape(w.x[0].shape)
    rhs = asm(LinearForm(lambda v, w: v*np.real(g(w))), fb) + 1j*asm(LinearForm(lambda v, w: v*np.imag(g(w))), fb)
    A = ((K - k**2*Mm) - 1j*k*(Mbr + 1j*Mbi)).tocsc().astype(complex); how = args.solver
    if how == "mumps":
        try:
            import mumps
            ctx = mumps.Context(); ctx.set_matrix(A); ctx.factor(); u = ctx.solve(rhs)
        except Exception as e: print("MUMPS failed, falling back to SuperLU:", repr(e)[:200], flush=True); how = "splu"
    if how == "splu": u = spla.splu(A).solve(rhs)
    res = np.linalg.norm(A @ u - rhs)/np.linalg.norm(rhs); pm = Pm @ u; pe = np.concatenate([P @ u for P in Pe])
    out = HERE/f"fem_all_{NAME}_f{f:.0f}_h{h}{args.tag}.npz"
    np.savez(out, f=f, k=k, h=h, ndof=basis.N, L=L, src=SRC, beta=BETA[:6], feats=np.array(FEATS), obj=OBJ, mics=mics, p_mic=pm + Gf(mics, k), ev=ev, p_ev=pe + Gf(ev, k))
    print(f"[{f:.0f} Hz] {how}: solved in {time.time() - t0:.0f} s, residual {res:.1e}, |p_refl| rms at mics {np.sqrt(np.mean(np.abs(pm)**2)):.3e} -> {out.name}", flush=True)

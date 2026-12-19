# 3-D FEM truth for the shoebox room 5 x 4 x 3 m (same admittances and source as 09_3d_shoebox) with smooth wall features: bumps into the
# room (a > 0) or dents (a < 0) on any face.  3-D counterpart of lib/rooms_feat.py; the profile is the same C-infinity bump
#     h(rho) = a exp(1 - 1 / (1 - (rho / W)^2)),  rho = in-plane distance from the feature centre  (0 for rho >= W).
# Mesh: tensor grid of the box, quadratic (isoparametric) tetrahedra; every node is moved by the smooth map that pushes the wall to its
# deformed position and decays linearly to zero at depth D = 1.5 m:  s' = s + h (1 - s / D)  (s = distance from the wall).
# Reflected-field formulation and solver as in 09_3d_shoebox/fem3d.py.
#   python fem3d_bump.py --feats "2:2.6:1.4:0.5:0.20" --freqs 100,200 --h 0.1
#   feature = face:c1:c2:W:a   face 0 x = 0 / 1 x = 5 / 2 y = 0 / 3 y = 4 / 4 floor / 5 ceiling; (c1, c2) = centre in the two in-plane
#   coordinates (increasing axis order); W = radius [m]; a = height [m]
import argparse, time
from pathlib import Path
import numpy as np, scipy.sparse.linalg as spla
from scipy.sparse import coo_matrix
from skfem import MeshTet, MeshTet2, Basis, FacetBasis, ElementTetP2, BilinearForm, LinearForm, asm
from skfem.helpers import dot, grad
ap = argparse.ArgumentParser(); ap.add_argument("--feats", default="2:2.6:1.4:0.5:0.20"); ap.add_argument("--freqs", default="100,200"); ap.add_argument("--h", type=float, default=0.10)
ap.add_argument("--solver", default="mumps", choices=["mumps", "splu"]); ap.add_argument("--tag", default="")
args = ap.parse_args(); HERE = Path(__file__).resolve().parent
L = np.array([5.0, 4.0, 3.0]); SRC = np.array([1.1, 1.4, 1.2]); C0 = 343.0; D = 1.5
BETA = np.array([0.01 + 0.0j, 0.03 + 0.03j, 0.10 + 0.05j, 0.02 + 0.01j, 0.05 + 0.0j, 0.015 + 0.02j])       # faces x0, x1, y0, y1, z0, z1
FEATS = [(int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])) for p in (s.split(":") for s in args.feats.split(";"))]
NAME = "_".join(f"f{f}c{c1:g}-{c2:g}W{W:g}a{100*a:+.0f}" for f, c1, c2, W, a in FEATS)


def profile(rho, W, a):
    u = rho/W; out = np.zeros_like(u); m = u < 1; out[m] = a*np.exp(1.0 - 1.0/(1.0 - u[m]**2)); return out
def height(x, feat):
    f, c1, c2, W, a = feat; i, j = [q for q in range(3) if q != f//2]; return profile(np.hypot(x[:, i] - c1, x[:, j] - c2), W, a)
def deform(X):
    """reference box coordinates -> physical coordinates"""
    x = X.copy()
    for feat in FEATS:
        ax, side = feat[0]//2, feat[0] % 2; h = height(x, feat); s = x[:, ax] if side == 0 else L[ax] - x[:, ax]; s2 = s + h*np.clip(1 - s/D, 0, None); x[:, ax] = s2 if side == 0 else L[ax] - s2
    return x
def undeform(x):
    X = x.copy()
    for feat in FEATS[::-1]:
        ax, side = feat[0]//2, feat[0] % 2; h = height(X, feat); s2 = X[:, ax] if side == 0 else L[ax] - X[:, ax]; s = np.where(s2 < D, (s2 - h)/(1 - h/D), s2); X[:, ax] = s if side == 0 else L[ax] - s
    return X
def Gf(x, k): r = np.linalg.norm(x - SRC, axis=-1); return np.exp(1j*k*r)/(4*np.pi*r)
def face_of(x):                                                # physical boundary points -> face index (through the reference box)
    X = undeform(x); d = np.stack([np.abs(X[:, 0]), np.abs(X[:, 0] - L[0]), np.abs(X[:, 1]), np.abs(X[:, 1] - L[1]), np.abs(X[:, 2]), np.abs(X[:, 2] - L[2])], 1); return np.argmin(d, 1)
def wall_dist(x): X = undeform(x); return np.minimum(X, L - X).min(1)       # distance to the walls measured in the reference box (exact away from the features)

def probe_points():
    rng = np.random.default_rng(0); mics = []
    while len(mics) < 200:
        p = 0.4 + rng.random(3)*(L - 0.8)                       # same candidate sequence as 09; points closer than 0.4 m to a feature surface are dropped
        if np.linalg.norm(p - SRC) > 0.4 and wall_dist(p[None])[0] >= 0.4: mics.append(p)
    g = [np.arange(0.137, L[i], 0.2) for i in range(3)]; ev = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    return np.array(mics), ev[(np.linalg.norm(ev - SRC, axis=1) > 0.25) & np.all(undeform(ev) > 0.02, 1) & np.all(undeform(ev) < L - 0.02, 1)]

t0 = time.time(); n = np.round(L/args.h).astype(int); gl = [np.linspace(0, L[i], n[i] + 1) for i in range(3)]
ref = MeshTet2.from_mesh(MeshTet.init_tensor(*gl)); mesh = MeshTet2(deform(ref.doflocs.T).T, ref.t)
bref = Basis(ref, ElementTetP2()); basis = Basis(mesh, ElementTetP2()); fb = FacetBasis(mesh, ElementTetP2()); assert np.array_equal(bref.element_dofs, basis.element_dofs)

# probes: locate the point in the reference tensor mesh (6 tets per cell) and use the reference local coordinates; the isoparametric
# element interpolates the deformation map to O(h^3), so the evaluation point is off by far less than a millimetre
V4 = ref.doflocs[:, ref.t]; cen = V4.mean(1); cid = ((np.searchsorted(gl[0], cen[0]) - 1)*len(gl[1]) + (np.searchsorted(gl[1], cen[1]) - 1))*len(gl[2]) + (np.searchsorted(gl[2], cen[2]) - 1)
order = np.argsort(cid, kind="stable"); cid_s = cid[order]
def probes(x):
    X = undeform(x); c = ((np.searchsorted(gl[0], X[:, 0]) - 1)*len(gl[1]) + (np.searchsorted(gl[1], X[:, 1]) - 1))*len(gl[2]) + (np.searchsorted(gl[2], X[:, 2]) - 1); i0 = np.searchsorted(cid_s, c)
    assert np.all(cid_s[i0] == c) and np.all(cid_s[i0 + 5] == c), "probe point outside the mesh"
    cand = order[i0[:, None] + np.arange(6)[None, :]]; V = V4[:, :, cand]                                  # (3, 4, N, 6)
    T = np.moveaxis(V[:, 1:] - V[:, :1], (0, 1), (-2, -1)); lam = np.linalg.solve(T, np.moveaxis(X.T[:, None, :, None] - V[:, :1], (0, 1), (-2, -1)))[..., 0]   # (N, 6, 3)
    score = np.minimum(lam.min(-1), 1 - lam.sum(-1)); best = score.argmax(1); assert score.max(1).min() > -1e-9, "no containing tetrahedron"
    cells = cand[np.arange(len(x)), best]; pts = lam[np.arange(len(x)), best].T[:, :, None]                # reference local coordinates (3, N, 1)
    phis = np.array([basis.elem.gbasis(bref.mapping, pts, j, tind=cells)[0].value for j in range(basis.Nbfun)]).reshape(basis.Nbfun, -1).flatten()
    return coo_matrix((phis, (np.tile(np.arange(len(x)), basis.Nbfun), basis.element_dofs[:, cells].flatten())), shape=(len(x), basis.N)).tocsr()

K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), basis); Mm = asm(BilinearForm(lambda u, v, w: u*v), basis)
def beta_w(w): x = np.stack([c.ravel() for c in w.x], 1); return BETA[face_of(x)].reshape(w.x[0].shape)
Mbr = asm(BilinearForm(lambda u, v, w: np.real(beta_w(w))*u*v), fb); Mbi = asm(BilinearForm(lambda u, v, w: np.imag(beta_w(w))*u*v), fb)
vol = float(asm(LinearForm(lambda v, w: v), basis).sum()); area = np.array([float(asm(LinearForm(lambda v, w: v*(face_of(np.stack([c.ravel() for c in w.x], 1)) == j).reshape(w.x[0].shape)), fb).sum()) for j in range(6)])
mics, ev = probe_points(); t1 = time.time(); Pm = probes(mics); Pe = probes(ev)
# check of the probe operator: the P2 interpolant of a smooth function evaluated at the probe points
print(f"mesh h {args.h}, features {NAME}: {mesh.t.shape[1]} tets, {basis.N} dofs; assembly {t1 - t0:.0f} s, probes ({len(mics)} mic candidates, {len(ev)} evaluation points) {time.time() - t1:.0f} s; "
      f"volume {vol:.5f} (box {np.prod(L):.0f}), face areas {np.round(area, 4)}; probe check {np.abs(Pe @ (np.cos(1.3*basis.doflocs[0] + 0.7*basis.doflocs[1])*np.sin(0.9*basis.doflocs[2] + 0.2)) - np.cos(1.3*ev[:, 0] + 0.7*ev[:, 1])*np.sin(0.9*ev[:, 2] + 0.2)).max():.1e}", flush=True)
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
    res = np.linalg.norm(A @ u - rhs)/np.linalg.norm(rhs); pm = Pm @ u; pe = Pe @ u
    out = HERE/f"fem_bump_{NAME}_f{f:.0f}_h{args.h}{args.tag}.npz"
    np.savez(out, f=f, k=k, h=args.h, ndof=basis.N, L=L, src=SRC, beta=BETA, feats=np.array(FEATS), mics=mics, p_mic_refl=pm, p_mic=pm + Gf(mics, k), ev=ev, p_ev_refl=pe, p_ev=pe + Gf(ev, k))
    print(f"[{f:.0f} Hz] {how}: solved in {time.time() - t0:.0f} s, residual {res:.1e}, |p_refl| rms at mics {np.sqrt(np.mean(np.abs(pm)**2)):.3e} -> {out.name}", flush=True)

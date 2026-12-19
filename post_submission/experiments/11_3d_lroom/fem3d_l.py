# 3-D FEM truth for the L-shaped room: floor plan 4 x 6 m with a 2 x 3 m notch (x > 2, y > 3) removed (= the 2-D L room of
# lib/rooms_real.make_lroom, without wobble and objects), height 3 m, one admittance per face (six side walls, floor, ceiling).
# Same reflected-field formulation as 09_3d_shoebox/fem3d.py:
#     lap p_r + k^2 p_r = 0,   dp_r/dn - i k beta p_r = -(dG/dn - i k beta G)   on the walls,
# P2 tetrahedra on a tensor mesh; the grid lines are graded geometrically toward the re-entrant edge (x = 2, y = 3), where the field
# has an r^(2/3) singularity, down to h / 2^grade.  Sparse direct solve (MUMPS).
# Output: fem_l_f<freq>_h<h>.npz with the total field at 200 candidate microphone positions (>= 0.4 m from walls and source) and on an
# evaluation grid (0.2 m pitch).
#   python fem3d_l.py --freqs 100,200,300 --h 0.1
import argparse, time
from pathlib import Path
import numpy as np, scipy.sparse.linalg as spla
from scipy.sparse import coo_matrix
from skfem import MeshTet, Basis, FacetBasis, ElementTetP2, BilinearForm, LinearForm, asm
from skfem.helpers import dot, grad
ap = argparse.ArgumentParser(); ap.add_argument("--freqs", default="100,200,300"); ap.add_argument("--h", type=float, default=0.10); ap.add_argument("--grade", type=int, default=4)
ap.add_argument("--solver", default="mumps", choices=["mumps", "splu"]); ap.add_argument("--tag", default="")
args = ap.parse_args(); HERE = Path(__file__).resolve().parent
TH = np.array([0.0, 0.0, 4.0, 6.0, 2.0, 3.0, 0.0, 3.0])                  # x0, y0, x1, y1, cx, cy, z0, z1  ((cx, cy) = re-entrant edge)
X0, Y0, X1, Y1, CX, CY, Z0, Z1 = TH; SRC = np.array([1.3, 2.1, 1.2]); C0 = 343.0
# faces: 0 x = x0, 1 y = y0, 2 x = x1 (y < cy), 3 y = cy (x > cx), 4 x = cx (y > cy), 5 y = y1 (x < cx), 6 floor, 7 ceiling
BETA = np.array([0.01 + 0.0j, 0.03 + 0.03j, 0.10 + 0.05j, 0.02 + 0.01j, 0.05 + 0.0j, 0.015 + 0.02j, 0.04 + 0.02j, 0.02 + 0.0j])
INF = 1e9


def Gf(x, k): r = np.linalg.norm(x - SRC, axis=-1); return np.exp(1j*k*r)/(4*np.pi*r)
def face_of(x):
    X, Y, Z = x[:, 0], x[:, 1], x[:, 2]
    d = np.stack([np.abs(X - X0), np.abs(Y - Y0), np.where(Y < CY, np.abs(X - X1), INF), np.where(X > CX, np.abs(Y - CY), INF), np.where(Y > CY, np.abs(X - CX), INF),
                  np.abs(Y - Y1), np.abs(Z - Z0), np.abs(Z - Z1)], 1); return np.argmin(d, 1)
def inside(p, m=0.0): return (p[:, 0] > X0 + m) & (p[:, 0] < X1 - m) & (p[:, 1] > Y0 + m) & (p[:, 1] < Y1 - m) & (p[:, 2] > Z0 + m) & (p[:, 2] < Z1 - m) & ~((p[:, 0] > CX - m) & (p[:, 1] > CY - m))

def probe_points():
    rng = np.random.default_rng(0); mics = []
    while len(mics) < 200:
        p = np.array([X0, Y0, Z0]) + rng.random(3)*np.array([X1 - X0, Y1 - Y0, Z1 - Z0])
        if inside(p[None], 0.4)[0] and np.linalg.norm(p - SRC) > 0.4: mics.append(p)
    g = [np.arange(0.137, L, 0.2) for L in (X1, Y1, Z1)]; ev = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    return np.array(mics), ev[inside(ev) & (np.linalg.norm(ev - SRC, axis=1) > 0.25)]

def lines(a, b, c=None):
    g = np.linspace(a, b, int(round((b - a)/args.h)) + 1)
    if c is not None: g = np.unique(np.round(np.concatenate([g] + [[c - args.h/2**j, c + args.h/2**j] for j in range(1, args.grade + 1)]), 12))
    return g

t0 = time.time(); gx, gy, gz = lines(X0, X1, CX), lines(Y0, Y1, CY), lines(Z0, Z1); m0 = MeshTet.init_tensor(gx, gy, gz); cen = m0.p[:, m0.t].mean(1)
mesh = m0.remove_elements(np.nonzero((cen[0] > CX) & (cen[1] > CY))[0]); basis = Basis(mesh, ElementTetP2()); fb = FacetBasis(mesh, ElementTetP2())

# point location through the tensor structure (the default finder is unreliable on the thin graded cells): every grid cell holds 6 tets
cen = mesh.p[:, mesh.t].mean(1); cid = ((np.searchsorted(gx, cen[0]) - 1)*len(gy) + (np.searchsorted(gy, cen[1]) - 1))*len(gz) + (np.searchsorted(gz, cen[2]) - 1)
order = np.argsort(cid, kind="stable"); cid_s = cid[order]
def locate(x):
    c = ((np.searchsorted(gx, x[:, 0]) - 1)*len(gy) + (np.searchsorted(gy, x[:, 1]) - 1))*len(gz) + (np.searchsorted(gz, x[:, 2]) - 1); i0 = np.searchsorted(cid_s, c)
    assert np.all(cid_s[i0] == c) and np.all(cid_s[i0 + 5] == c), "probe point outside the mesh"
    cand = order[i0[:, None] + np.arange(6)[None, :]]; V = mesh.p[:, mesh.t[:, cand]]                      # (3, 4, N, 6)
    T = np.moveaxis(V[:, 1:] - V[:, :1], (0, 1), (-2, -1)); lam = np.linalg.solve(T, np.moveaxis(x.T[:, None, :, None] - V[:, :1], (0, 1), (-2, -1)))[..., 0]   # (N, 6, 3)
    score = np.minimum(lam.min(-1), 1 - lam.sum(-1)); best = score.argmax(1); assert score.max(1).min() > -1e-9, "no containing tetrahedron"
    return cand[np.arange(len(x)), best]
def probes(x):
    cells = locate(x); pts = basis.mapping.invF(x.T[:, :, None], tind=cells); phis = np.array([basis.elem.gbasis(basis.mapping, pts, j, tind=cells)[0] for j in range(basis.Nbfun)]).flatten()
    return coo_matrix((phis, (np.tile(np.arange(len(x)), basis.Nbfun), basis.element_dofs[:, cells].flatten())), shape=(len(x), basis.N)).tocsr()

K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), basis); Mm = asm(BilinearForm(lambda u, v, w: u*v), basis)
def beta_w(w): x = np.stack([c.ravel() for c in w.x], 1); return BETA[face_of(x)].reshape(w.x[0].shape)
Mbr = asm(BilinearForm(lambda u, v, w: np.real(beta_w(w))*u*v), fb); Mbi = asm(BilinearForm(lambda u, v, w: np.imag(beta_w(w))*u*v), fb)
area = np.array([float(asm(LinearForm(lambda v, w: v*(face_of(np.stack([c.ravel() for c in w.x], 1)) == j).reshape(w.x[0].shape)), fb).sum()) for j in range(8)])
mics, ev = probe_points(); t1 = time.time(); Pm = probes(mics); Pe = probes(ev)
print(f"mesh h {args.h}, graded to {args.h/2**args.grade:g} at the edge: {mesh.t.shape[1]} tets, {basis.N} dofs; assembly {t1 - t0:.0f} s, probes ({len(mics)} mic candidates, {len(ev)} evaluation points) "
      f"{time.time() - t1:.0f} s; face areas {np.round(area, 3)}", flush=True)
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
    out = HERE/f"fem_l_f{f:.0f}_h{args.h}{args.tag}.npz"
    np.savez(out, f=f, k=k, h=args.h, grade=args.grade, ndof=basis.N, theta=TH, src=SRC, beta=BETA, mics=mics, p_mic_refl=pm, p_mic=pm + Gf(mics, k), ev=ev, p_ev_refl=pe, p_ev=pe + Gf(ev, k))
    print(f"[{f:.0f} Hz] {how}: solved in {time.time() - t0:.0f} s, residual {res:.1e}, |p_refl| rms at mics {np.sqrt(np.mean(np.abs(pm)**2)):.3e} -> {out.name}", flush=True)

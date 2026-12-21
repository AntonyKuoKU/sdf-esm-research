# 3-D FEM truth for the shoebox room 5 x 4 x 3 m (same admittances and source as 09_3d_shoebox) with one rigid spherical object.
# Mesh from mesh_obj.py (gmsh, unstructured, h / 2 on the sphere); P2 tetrahedra; reflected-field formulation and solver as in
# 09_3d_shoebox/fem3d.py:  lap p_r + k^2 p_r = 0,  dp_r/dn - i k beta p_r = -(dG/dn - i k beta G)  on the walls and on the object
# (beta = 0 on the object, n = outward normal of the air domain).
# Output: fem_obj_<object>_f<freq>_h<h>.npz with the total field at 200 candidate microphone positions (>= 0.4 m from the walls, the
# source and the object) and on an evaluation grid (0.2 m pitch, outside the object).
#   python fem3d_obj.py --mesh mesh_obj_c3.3-2.5-1.4R0.4_h0.1.npz --freqs 100,200
import argparse, time
from pathlib import Path
import numpy as np, scipy.sparse.linalg as spla
from skfem import MeshTet, Basis, FacetBasis, ElementTetP2, BilinearForm, LinearForm, asm
from skfem.helpers import dot, grad
ap = argparse.ArgumentParser(); ap.add_argument("--mesh", required=True); ap.add_argument("--freqs", default="100,200"); ap.add_argument("--solver", default="mumps", choices=["mumps", "splu"]); ap.add_argument("--tag", default="")
args = ap.parse_args(); HERE = Path(__file__).resolve().parent; md = np.load(HERE/args.mesh); OBJ = md["obj"]; C, R = OBJ[:3], float(OBJ[3]); h = float(md["h"]); NAME = f"c{C[0]:g}-{C[1]:g}-{C[2]:g}R{R:g}"
L = np.array([5.0, 4.0, 3.0]); SRC = np.array([1.1, 1.4, 1.2]); C0 = 343.0
BETA = np.array([0.01 + 0.0j, 0.03 + 0.03j, 0.10 + 0.05j, 0.02 + 0.01j, 0.05 + 0.0j, 0.015 + 0.02j, 0.0j])   # faces x0, x1, y0, y1, z0, z1, object

def Gf(x, k): r = np.linalg.norm(x - SRC, axis=-1); return np.exp(1j*k*r)/(4*np.pi*r)
def face_of(x):   # (N,3) boundary points -> face index (6 = object)
    d = np.stack([np.abs(x[:, 0]), np.abs(x[:, 0] - L[0]), np.abs(x[:, 1]), np.abs(x[:, 1] - L[1]), np.abs(x[:, 2]), np.abs(x[:, 2] - L[2]), np.abs(np.linalg.norm(x - C, axis=1) - R)], 1); return np.argmin(d, 1)
def probe_points():
    rng = np.random.default_rng(0); mics = []
    while len(mics) < 200:
        p = 0.4 + rng.random(3)*(L - 0.8)                      # same candidate sequence as 09; candidates closer than 0.4 m to the object are dropped
        if np.linalg.norm(p - SRC) > 0.4 and np.linalg.norm(p - C) >= R + 0.4: mics.append(p)
    g = [np.arange(0.137, L[i], 0.2) for i in range(3)]; ev = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    return np.array(mics), ev[(np.linalg.norm(ev - SRC, axis=1) > 0.25) & (np.linalg.norm(ev - C, axis=1) > R + 0.05)]

t0 = time.time(); mesh = MeshTet(md["p"], md["t"].astype(np.int64)); basis = Basis(mesh, ElementTetP2()); fb = FacetBasis(mesh, ElementTetP2())
K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), basis); Mm = asm(BilinearForm(lambda u, v, w: u*v), basis)
def beta_w(w): x = np.stack([c.ravel() for c in w.x], 1); return BETA[face_of(x)].reshape(w.x[0].shape)
Mbr = asm(BilinearForm(lambda u, v, w: np.real(beta_w(w))*u*v), fb); Mbi = asm(BilinearForm(lambda u, v, w: np.imag(beta_w(w))*u*v), fb)
area = [float(asm(LinearForm(lambda v, w: v*(face_of(np.stack([c.ravel() for c in w.x], 1)).reshape(w.x[0].shape) == j)), fb).sum()) for j in range(7)]
mics, ev = probe_points(); t1 = time.time(); Pm = basis.probes(mics.T); Pe = [basis.probes(ev[i:i + 500].T) for i in range(0, len(ev), 500)]
print(f"mesh h {h}, object {NAME}: {mesh.t.shape[1]} tets, {basis.N} dofs; assembly {t1 - t0:.0f} s, probes ({len(mics)} mic candidates, {len(ev)} evaluation points) {time.time() - t1:.0f} s; "
      f"face areas {np.round(area, 4)} (sphere exact {4*np.pi*R**2:.4f})", flush=True)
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
    out = HERE/f"fem_obj_{NAME}_f{f:.0f}_h{h}{args.tag}.npz"
    np.savez(out, f=f, k=k, h=h, ndof=basis.N, L=L, src=SRC, beta=BETA[:6], obj=OBJ, mics=mics, p_mic=pm + Gf(mics, k), ev=ev, p_ev=pe + Gf(ev, k))
    print(f"[{f:.0f} Hz] {how}: solved in {time.time() - t0:.0f} s, residual {res:.1e}, |p_refl| rms at mics {np.sqrt(np.mean(np.abs(pm)**2)):.3e} -> {out.name}", flush=True)

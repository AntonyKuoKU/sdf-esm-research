# 3-D FEM truth for the shoebox room with one admittance per face (and, optionally, a smooth +-1 cm wobble of the walls).
# Same formulation as the 2-D lib/fem_gt.FemRoom: solve for the REFLECTED field p_r (the point source is subtracted analytically),
#     lap p_r + k^2 p_r = 0,   dp_r/dn - i k beta p_r = -(dG/dn - i k beta G)   on the walls,
# P2 tetrahedra on a tensor mesh of cube size h, sparse direct solve (MUMPS; scipy SuperLU as fallback).
# Output: fem_box_f<freq>_h<h>.npz with the reflected and total field at a pool of 200 candidate microphone positions (>= 0.4 m from the
# walls and from the source) and on an evaluation grid (0.2 m pitch, off the mesh planes).  The dof vector is NOT stored.
# Wall wobble (--wobble amp, --wseed): every face is displaced along its inward normal by a smooth random field, a double sine series
# (zero on the edges of the face, so the corners and edges stay where they are), modes with half-wavelength >= 0.3 m, amplitude
# ~ 1/sqrt(m^2 + n^2), scaled to max |displacement| = amp: the 3-D version of the +-1 cm wobble of the 2-D rooms (lib/rooms_real._profile).
# The tensor mesh is deformed by a smooth map (linear blending of the six face fields between opposite faces), so the mesh stays valid.
#   python fem3d.py --freqs 100,200,300 --h 0.10            python fem3d.py --freqs 100,200 --h 0.1 --wobble 0.01 --wseed 0
import argparse, time, math
from pathlib import Path
import numpy as np, scipy.sparse.linalg as spla
from skfem import MeshTet, Basis, FacetBasis, ElementTetP2, BilinearForm, LinearForm, asm
from skfem.helpers import dot, grad
ap = argparse.ArgumentParser(); ap.add_argument("--freqs", default="100,200,300"); ap.add_argument("--h", type=float, default=0.10)
ap.add_argument("--solver", default="mumps", choices=["mumps", "splu"]); ap.add_argument("--tag", default="")
ap.add_argument("--wobble", type=float, default=0.0, help="max |normal displacement| of the walls [m] (0 = flat walls)"); ap.add_argument("--wseed", type=int, default=0)
args = ap.parse_args(); HERE = Path(__file__).resolve().parent
if args.wobble > 0 and not args.tag: args.tag = f"_wob{1e3*args.wobble:g}s{args.wseed}"
L = np.array([5.0, 4.0, 3.0]); SRC = np.array([1.1, 1.4, 1.2]); C0 = 343.0
BETA = np.array([0.01 + 0.0j, 0.03 + 0.03j, 0.10 + 0.05j, 0.02 + 0.01j, 0.05 + 0.0j, 0.015 + 0.02j])       # faces x0, x1, y0, y1, z0, z1

def Gf(x, k): r = np.linalg.norm(x - SRC, axis=-1); return np.exp(1j*k*r)/(4*np.pi*r)
def face_of(x):   # (N,3) boundary points -> face index
    d = np.stack([np.abs(x[:, 0]), np.abs(x[:, 0] - L[0]), np.abs(x[:, 1]), np.abs(x[:, 1] - L[1]), np.abs(x[:, 2]), np.abs(x[:, 2] - L[2])], 1); return np.argmin(d, 1)

AX = [(1, 2), (1, 2), (0, 2), (0, 2), (0, 1), (0, 1)]      # in-plane axes (a, b) of faces x0, x1, y0, y1, z0, z1
def wobble_fields(amp, seed, corr=0.30):
    """per face: coefficients of the double sine series, scaled to max |d| = amp on a 5 mm grid; d > 0 = into the room"""
    rng = np.random.default_rng(seed); out = []
    for f in range(6):
        a, b = AX[f]; Ma, Mb = max(2, int(2*L[a]/corr)), max(2, int(2*L[b]/corr)); m, n = np.meshgrid(np.arange(1, Ma + 1), np.arange(1, Mb + 1), indexing="ij")
        C = rng.standard_normal((Ma, Mb))/np.sqrt(m**2 + n**2); ga, gb = np.arange(0, L[a] + 1e-9, 0.005), np.arange(0, L[b] + 1e-9, 0.005)
        d = np.sin(np.pi*np.outer(ga, np.arange(1, Ma + 1))/L[a]) @ C @ np.sin(np.pi*np.outer(np.arange(1, Mb + 1), gb)/L[b]); C *= amp/np.abs(d).max()
        out.append(dict(C=C, mean=float((np.sin(np.pi*np.outer(ga, np.arange(1, Ma + 1))/L[a]) @ C @ np.sin(np.pi*np.outer(np.arange(1, Mb + 1), gb)/L[b])).mean()),
                        rms=float(np.sqrt(((np.sin(np.pi*np.outer(ga, np.arange(1, Ma + 1))/L[a]) @ C @ np.sin(np.pi*np.outer(np.arange(1, Mb + 1), gb)/L[b]))**2).mean()))))
    return out
def face_disp(W, f, pa, pb):
    a, b = AX[f]; C = W[f]["C"]; Ma, Mb = C.shape
    return np.einsum("im,mn,in->i", np.sin(np.pi*np.outer(pa, np.arange(1, Ma + 1))/L[a]), C, np.sin(np.pi*np.outer(pb, np.arange(1, Mb + 1))/L[b]))
def deform(P, W):
    """P (3, N) vertices of the box mesh -> deformed vertices: x += d_x0(y,z) (1 - x/Lx) - d_x1(y,z) x/Lx, likewise for y and z"""
    Q = P.copy()
    for ax in range(3):
        a, b = [i for i in range(3) if i != ax]; t = P[ax]/L[ax]
        Q[ax] += face_disp(W, 2*ax, P[a], P[b])*(1 - t) - face_disp(W, 2*ax + 1, P[a], P[b])*t
    return Q

def probe_points():
    rng = np.random.default_rng(0); mics = []
    while len(mics) < 200:
        p = 0.4 + rng.random(3)*(L - 0.8)
        if np.linalg.norm(p - SRC) > 0.4: mics.append(p)
    g = [np.arange(0.137, L[i], 0.2) for i in range(3)]; ev = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    return np.array(mics), ev[np.linalg.norm(ev - SRC, axis=1) > 0.25]

t0 = time.time(); n = np.round(L/args.h).astype(int); mesh = MeshTet.init_tensor(*[np.linspace(0, L[i], n[i] + 1) for i in range(3)])
W = None
if args.wobble > 0:
    W = wobble_fields(args.wobble, args.wseed); v0 = mesh.p[:, mesh.t]; mesh = MeshTet(deform(mesh.p, W), mesh.t); v = mesh.p[:, mesh.t]
    vol = lambda V: np.einsum("in,in->n", np.cross((V[:, 1] - V[:, 0]).T, (V[:, 2] - V[:, 0]).T).T, V[:, 3] - V[:, 0])/6
    r = vol(v)/vol(v0); print(f"wall wobble +-{1e3*args.wobble:g} mm (seed {args.wseed}): mean inward displacement per face [mm] {np.round([1e3*w['mean'] for w in W], 2)}, rms {np.round([1e3*w['rms'] for w in W], 2)}; "
                              f"tet volume ratio {r.min():.3f}..{r.max():.3f}", flush=True); assert r.min() > 0.5
basis = Basis(mesh, ElementTetP2()); fb = FacetBasis(mesh, ElementTetP2())
K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), basis); Mm = asm(BilinearForm(lambda u, v, w: u*v), basis)
def beta_w(w): x = np.stack([c.ravel() for c in w.x], 1); return BETA[face_of(x)].reshape(w.x[0].shape)
Mbr = asm(BilinearForm(lambda u, v, w: np.real(beta_w(w))*u*v), fb); Mbi = asm(BilinearForm(lambda u, v, w: np.imag(beta_w(w))*u*v), fb)
mics, ev = probe_points(); t1 = time.time(); Pm = basis.probes(mics.T)
Pe = [basis.probes(ev[i:i + 500].T) for i in range(0, len(ev), 500)]
print(f"mesh h {args.h}: {mesh.t.shape[1]} tets, {basis.N} dofs; assembly {t1 - t0:.0f} s, probes ({len(mics)} mic candidates, {len(ev)} evaluation points) {time.time() - t1:.0f} s", flush=True)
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
    out = HERE/f"fem_box_f{f:.0f}_h{args.h}{args.tag}.npz"
    np.savez(out, f=f, k=k, h=args.h, ndof=basis.N, L=L, src=SRC, beta=BETA, mics=mics, p_mic_refl=pm, p_mic=pm + Gf(mics, k), ev=ev, p_ev_refl=pe, p_ev=pe + Gf(ev, k),
             wobble=args.wobble, wseed=args.wseed, wobble_mean=np.array([w["mean"] for w in W]) if W else np.zeros(6), wobble_rms=np.array([w["rms"] for w in W]) if W else np.zeros(6))
    print(f"[{f:.0f} Hz] {how}: solved in {time.time() - t0:.0f} s, residual {res:.1e}, |p_refl| rms at mics {np.sqrt(np.mean(np.abs(pm)**2)):.3e} -> {out.name}", flush=True)

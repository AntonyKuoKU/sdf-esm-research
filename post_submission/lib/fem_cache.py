# Disk cache of FEM reference solutions (mesh + dof vector) so that geometry
# experiments do not pay 15 s (L-room) / 5 min (pillar) per FEM solve.
import sys, time
from pathlib import Path
import numpy as np
from skfem import MeshTri, Basis, ElementTriP2
sys.path.insert(0, ".")
import method_b_anyroom as A, fem_gt

CACHE = Path(__file__).resolve().parents[1] / "fem_cache"; CACHE.mkdir(exist_ok=True)  # post_submission/fem_cache (not in git)


class FemRef:
    def __init__(self, p, t, u):
        self.mesh = MeshTri(p, t); self.basis = Basis(self.mesh, ElementTriP2()); self.u = u
        self.ndof = len(u)
    def reflected(self, pts, chunk=1000):
        """p_r at interior points. skfem's probes() is superlinear in the number of points
        (14 750 points at once: 13 GB, 7 min on a 320k-dof mesh) -> evaluate in chunks."""
        P = np.asarray(pts, float); out = np.empty(len(P), complex)
        for i in range(0, len(P), chunk):
            out[i:i+chunk] = self.basis.probes(P[i:i+chunk].T) @ self.u
        return out


def get_fem(room, k, h=0.02, src=None, tag=""):
    """FEM reference for ROOMS[room] at complex wavenumber k (rigid walls)."""
    src = A.ROOMS[room]["src"] if src is None else src
    f = CACHE / f"{room}_h{h}_k{k.real:.6f}_{k.imag:.6f}_src{src[0]}_{src[1]}{tag}.npz"
    if f.exists():
        d = np.load(f); return FemRef(d["p"], d["t"], d["u"])
    t0 = time.time(); mesh = A.ROOMS[room]["mesh"](h); fem = fem_gt.FemRoom(mesh, k, src)
    print(f"[fem_cache] {room} h={h} k={k:.4g}: ndof={fem.ndof} solved in {time.time()-t0:.1f}s -> {f.name}", flush=True)
    np.savez(f, p=mesh.p, t=mesh.t, u=fem.u)
    ref = FemRef(mesh.p, mesh.t, fem.u)
    chk = np.array([src, [0.5, 0.5]]); assert np.allclose(ref.reflected(chk), fem.reflected(chk)), "dof order mismatch"
    return ref


def get_fem_room(name, room, k, h=0.02):
    """Same as get_fem for a room dict not in ROOMS (needs room['mesh'](h), room['src']).
    Optional room['beta_imp'] (scalar or callable beta(pts)) = wall admittance; room['fem_tag'] must then
    identify the admittance configuration in the cache file name."""
    src = room["src"]; bimp = room.get("beta_imp", 0.0); tag = room.get("fem_tag", "")
    assert tag or not (callable(bimp) or bimp != 0.0), "room with admittance needs room['fem_tag']"
    f = CACHE / f"{name}_h{h}_k{k.real:.6f}_{k.imag:.6f}_src{src[0]}_{src[1]}{tag}.npz"
    if f.exists():
        d = np.load(f); return FemRef(d["p"], d["t"], d["u"])
    t0 = time.time(); mesh = room["mesh"](h); fem = fem_gt.FemRoom(mesh, k, src, beta_imp=bimp)
    print(f"[fem_cache] {name} h={h} k={k:.4g}: ndof={fem.ndof} solved in {time.time()-t0:.1f}s -> {f.name}", flush=True)
    np.savez(f, p=mesh.p, t=mesh.t, u=fem.u)
    ref = FemRef(mesh.p, mesh.t, fem.u)
    chk = np.array([src, room.get("chk_pt", (0.5, 0.5))]); assert np.allclose(ref.reflected(chk), fem.reflected(chk)), "dof order mismatch"
    return ref

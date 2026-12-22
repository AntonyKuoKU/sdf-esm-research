# Tetrahedral mesh of the shoebox room 5 x 4 x 3 m with one rigid rounded box removed (gmsh; run on a machine that has gmsh, the mesh file
# is then copied to the solver machine).  Element size h in the room, h / 2 on the object, growing back to h within 0.3 m of it.
#   python mesh_shape.py --shape 3.3:2.5:1.4:0.8:0.6:0.5:0.1:20 --h 0.1   -> mesh_shape_<name>_h0.1.npz  (p (3, N), t (4, Nt))
import argparse, math, time
from pathlib import Path
import numpy as np, gmsh
import shape3d as S
ap = argparse.ArgumentParser(); ap.add_argument("--shape", default="3.3:2.5:1.4:0.8:0.6:0.5:0.1:20"); ap.add_argument("--h", type=float, default=0.10); args = ap.parse_args()
HERE = Path(__file__).resolve().parent; L = (5.0, 4.0, 3.0); s = S.parse(args.shape); c, z = s["c"], s["size"]; NAME = S.name(args.shape); t0 = time.time()
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); gmsh.model.add("room")
room = gmsh.model.occ.addBox(0, 0, 0, *L); ob = gmsh.model.occ.addBox(*(c - z/2), *z); gmsh.model.occ.synchronize()
fcs = gmsh.model.getBoundary([(3, ob)], combined=False, oriented=False); edges = sorted({abs(t) for d, t in gmsh.model.getBoundary(fcs, combined=False, oriented=False) if d == 1}); assert len(edges) == 12, edges
rb = gmsh.model.occ.fillet([ob], edges, [s["r"]], removeVolume=True); gmsh.model.occ.synchronize(); rb = [t for d, t in rb if d == 3]
gmsh.model.occ.rotate([(3, t) for t in rb], *c, 0, 0, 1, math.radians(s["deg"]))
gmsh.model.occ.cut([(3, room)], [(3, t) for t in rb]); gmsh.model.occ.synchronize()
surf = [t for _, t in gmsh.model.getEntities(2)]
def on_wall(t):
    b = gmsh.model.getBoundingBox(2, t); return any(abs(b[i] - b[i + 3]) < 1e-6 and (abs(b[i]) < 1e-6 or abs(b[i] - L[i]) < 1e-6) for i in range(3))
obj_s = [t for t in surf if not on_wall(t)]; assert len(surf) - len(obj_s) == 6, (len(surf), len(obj_s))
fd = gmsh.model.mesh.field.add("Distance"); gmsh.model.mesh.field.setNumbers(fd, "SurfacesList", obj_s); gmsh.model.mesh.field.setNumber(fd, "Sampling", 100)
ft = gmsh.model.mesh.field.add("Threshold"); gmsh.model.mesh.field.setNumber(ft, "InField", fd); gmsh.model.mesh.field.setNumber(ft, "SizeMin", args.h/2); gmsh.model.mesh.field.setNumber(ft, "SizeMax", args.h)
gmsh.model.mesh.field.setNumber(ft, "DistMin", 0.0); gmsh.model.mesh.field.setNumber(ft, "DistMax", 0.3); gmsh.model.mesh.field.setAsBackgroundMesh(ft)
for o in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"): gmsh.option.setNumber(o, 0)
gmsh.option.setNumber("Mesh.MeshSizeMax", args.h); gmsh.option.setNumber("Mesh.Algorithm3D", 10); gmsh.option.setNumber("General.NumThreads", 4); gmsh.option.setNumber("Mesh.Optimize", 1)
gmsh.model.mesh.generate(3)
tags, xyz, _ = gmsh.model.mesh.getNodes(); et, _, en = gmsh.model.mesh.getElements(3); assert list(et) == [4]
idx = np.zeros(int(tags.max()) + 1, dtype=np.int64); idx[tags.astype(np.int64)] = np.arange(len(tags)); p = xyz.reshape(-1, 3).T; t = idx[en[0].astype(np.int64)].reshape(-1, 4).T
used = np.unique(t); remap = -np.ones(p.shape[1], dtype=np.int64); remap[used] = np.arange(len(used)); p, t = p[:, used], remap[t]; gmsh.finalize()
v = p[:, t]; vol = np.abs(np.einsum("ij,ij->j", v[:, 1] - v[:, 0], np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 0], axis=0)))/6
bd = np.abs(S.sdf_np(p.T, args.shape)); nb = int((bd < 1e-3).sum())
out = HERE/f"mesh_shape_{NAME}_h{args.h}.npz"; np.savez_compressed(out, p=p, t=t.astype(np.int32), shape=args.shape, L=np.array(L), h=args.h)
print(f"{out.name}: {p.shape[1]} nodes, {t.shape[1]} tets, volume {vol.sum():.5f} (exact {np.prod(L) - S.volume(args.shape):.5f}), {nb} nodes within 1 mm of the exact object surface, "
      f"min tet volume {vol.min():.2e}, {time.time() - t0:.0f} s")

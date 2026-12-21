# Tetrahedral mesh of the shoebox room 5 x 4 x 3 m with one spherical object removed (gmsh; run on a machine that has gmsh, the mesh file
# is then copied to the solver machine).  Element size h in the room, h / 2 on the sphere (flat facets: sagitta (h/2)^2 / (8 R)),
# growing back to h within 0.3 m of the sphere.
#   python mesh_obj.py --obj 3.3:2.5:1.4:0.4 --h 0.1      -> mesh_obj_c3.3-2.5-1.4R0.4_h0.1.npz  (p (3, N), t (4, Nt))
import argparse, time
from pathlib import Path
import numpy as np, gmsh
ap = argparse.ArgumentParser(); ap.add_argument("--obj", default="3.3:2.5:1.4:0.4"); ap.add_argument("--h", type=float, default=0.10); args = ap.parse_args()
HERE = Path(__file__).resolve().parent; L = (5.0, 4.0, 3.0); cx, cy, cz, R = [float(v) for v in args.obj.split(":")]; NAME = f"c{cx:g}-{cy:g}-{cz:g}R{R:g}"; t0 = time.time()
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); gmsh.model.add("room")
box = gmsh.model.occ.addBox(0, 0, 0, *L); sph = gmsh.model.occ.addSphere(cx, cy, cz, R); gmsh.model.occ.cut([(3, box)], [(3, sph)]); gmsh.model.occ.synchronize()
surf = [s for _, s in gmsh.model.getEntities(2)]; sph_s = [s for s in surf if gmsh.model.getType(2, s) == "Sphere"]; assert len(sph_s) == 1 and len(surf) == 7, (surf, sph_s)
fd = gmsh.model.mesh.field.add("Distance"); gmsh.model.mesh.field.setNumbers(fd, "SurfacesList", sph_s); gmsh.model.mesh.field.setNumber(fd, "Sampling", 200)
ft = gmsh.model.mesh.field.add("Threshold"); gmsh.model.mesh.field.setNumber(ft, "InField", fd); gmsh.model.mesh.field.setNumber(ft, "SizeMin", args.h/2); gmsh.model.mesh.field.setNumber(ft, "SizeMax", args.h)
gmsh.model.mesh.field.setNumber(ft, "DistMin", 0.0); gmsh.model.mesh.field.setNumber(ft, "DistMax", 0.3); gmsh.model.mesh.field.setAsBackgroundMesh(ft)
for o in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"): gmsh.option.setNumber(o, 0)
gmsh.option.setNumber("Mesh.MeshSizeMax", args.h); gmsh.option.setNumber("Mesh.Algorithm3D", 10); gmsh.option.setNumber("General.NumThreads", 4); gmsh.option.setNumber("Mesh.Optimize", 1)
gmsh.model.mesh.generate(3)
tags, xyz, _ = gmsh.model.mesh.getNodes(); et, _, en = gmsh.model.mesh.getElements(3); assert list(et) == [4]
idx = np.zeros(int(tags.max()) + 1, dtype=np.int64); idx[tags.astype(np.int64)] = np.arange(len(tags)); p = xyz.reshape(-1, 3).T; t = idx[en[0].astype(np.int64)].reshape(-1, 4).T
used = np.unique(t); remap = -np.ones(p.shape[1], dtype=np.int64); remap[used] = np.arange(len(used)); p, t = p[:, used], remap[t]; gmsh.finalize()
v = p[:, t]; vol = np.abs(np.einsum("ij,ij->j", v[:, 1] - v[:, 0], np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 0], axis=0)))/6
out = HERE/f"mesh_obj_{NAME}_h{args.h}.npz"; np.savez_compressed(out, p=p, t=t.astype(np.int32), obj=np.array([cx, cy, cz, R]), L=np.array(L), h=args.h)
print(f"{out.name}: {p.shape[1]} nodes, {t.shape[1]} tets, volume {vol.sum():.5f} (exact {L[0]*L[1]*L[2] - 4/3*np.pi*R**3:.5f}), min tet volume {vol.min():.2e}, {time.time() - t0:.0f} s")

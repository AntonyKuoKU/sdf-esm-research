# FEM reference convergence for the L-room and shoebox (P2, tensor mesh), no plotting deps.
import sys, types, time, numpy as np
for name in ("matplotlib", "matplotlib.pyplot"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["matplotlib"].use = lambda *a, **k: None
sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]
sys.path.insert(0, ".")
import method_b_esm as b, fem_gt

cfg = b.Config()  # 4x6 shoebox, 1 kHz, loss 0.01, src (1.3,2.1)
Lx, Ly, cut = 4.0, 6.0, (2.0, 3.0)
pts, _ = b.eval_grid(cfg)
inside = (pts[:,0] < cut[0]) | (pts[:,1] < cut[1])
m = 0.03
inside &= (pts[:,0] > m) & (pts[:,1] > m) & (pts[:,0] < Lx-m) & (pts[:,1] < Ly-m) & ~((pts[:,0] > cut[0]-m) & (pts[:,1] > cut[1]-m))
pin = pts[inside]
print(f"eval points: {len(pin)}", flush=True)

def solve(h, cutout):
    t0 = time.time()
    mesh = fem_gt.tensor_mesh(Lx, Ly, h, cutout=cutout)
    fem = fem_gt.FemRoom(mesh, cfg.k, cfg.src, cfg.beta_true)
    u = fem.reflected(pin)
    print(f"  h={h}: ndof={fem.ndof}  [{time.time()-t0:.0f}s]", flush=True)
    return u

# shoebox: FEM vs image-source truth
p_img = b.gt_total(pin, cfg) - cfg.beta_true*b.G(pin, np.array([cfg.src]), cfg.k)[:, 0]
print("== shoebox (vs image-source, reflected field, same eval mask) ==", flush=True)
for h in (0.04, 0.02, 0.01):
    u = solve(h, None)
    print(f"  shoebox h={h}: NMSE vs image = {b.nmse_db(u, p_img):.2f} dB", flush=True)

print("== L-room (successive refinement) ==", flush=True)
sols = {}
for h in (0.04, 0.02, 0.01):
    sols[h] = solve(h, cut)
d1 = b.nmse_db(sols[0.04], sols[0.02]); d2 = b.nmse_db(sols[0.02], sols[0.01])
print(f"  L-room: NMSE(h=0.04 vs 0.02) = {d1:.2f} dB;  NMSE(h=0.02 vs 0.01) = {d2:.2f} dB", flush=True)
p = (d1 - d2)/(20*np.log10(2))
print(f"  observed order p ~ {p:.2f};  estimated error of h=0.02 vs exact ~ {d2 - 20*np.log10(1-2**(-p)) if p>0 else float('nan'):.1f} dB (Richardson);  h=0.01 ~ {d2 - 20*np.log10(2**p-1) if p>0 else float('nan'):.1f} dB", flush=True)
np.savez(f"{sys.argv[1]}/fem_convergence_lroom.npz", pin=pin, **{f"h{h}": sols[h] for h in sols})

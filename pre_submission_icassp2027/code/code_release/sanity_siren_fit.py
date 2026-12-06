# Sanity check for Method A's function class: can the SIREN *represent* the
# GT reflected field at all?  Pure supervised regression on the image-source
# reflected field (no physics), evaluated with B's grid/NMSE.  If this fails,
# the PINN failure is capacity / spectral bias, not identifiability.
# Run: uv run --with numpy --with scipy --with matplotlib --with torch python sanity_siren_fit.py [f] [w0_first] [disp_frac] [width] [depth]
import sys, dataclasses, time
import numpy as np, torch
import method_b_esm as b
import method_a_pinn as a

f        = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0
w0_first = float(sys.argv[2]) if len(sys.argv) > 2 else 90.0
disp     = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
width    = int(sys.argv[4])   if len(sys.argv) > 4 else 128
depth    = int(sys.argv[5])   if len(sys.argv) > 5 else 3

cfg = dataclasses.replace(b.Config(), f=f)
pc  = a.PinnConfig(w0_first=w0_first, disp_frac=disp, width=width, depth=depth)
torch.manual_seed(0); rng = np.random.default_rng(0)
Zimg = b.image_sources(cfg); src = np.array([cfg.src])

# training data: reflected field on random interior points
Xtr = rng.random((20000, 2))*np.array([cfg.Lx, cfg.Ly])
ytr = b.gt_total(Xtr, cfg, Zimg) - cfg.beta_true*b.G(Xtr, src, cfg.k)[:, 0]
Xt = torch.tensor(Xtr, dtype=torch.float32)
Yt = torch.tensor(np.stack([ytr.real, ytr.imag], 1), dtype=torch.float32)
print(f"f={f} Hz  rms|p_refl| on train pts = {np.sqrt(np.mean(np.abs(ytr)**2)):.4f}")

net = a.Siren(cfg, pc)
with torch.no_grad():
    net.out_scale.fill_(float(np.sqrt(np.mean(np.abs(ytr)**2))))
opt = torch.optim.Adam(net.parameters(), lr=3e-4)
iters = 10000; t0 = time.time()
for it in range(iters):
    s = 0.5*(1+np.cos(np.pi*it/iters))
    for g in opt.param_groups: g["lr"] = 3e-4*s
    idx = torch.randint(len(Xt), (2048,))
    loss = ((net(Xt[idx]) - Yt[idx])**2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if (it+1) % 2000 == 0:
        print(f"  it {it+1:6d}  mse={loss.item():.3e}", flush=True)

pts, shp = b.eval_grid(cfg)
p_gt = b.gt_grid_cached(cfg, pts)
p_refl = p_gt - cfg.beta_true*b.G(pts, src, cfg.k)[:, 0]
with torch.no_grad():
    o = net(torch.tensor(pts, dtype=torch.float32)).numpy()
N = o[:, 0] + 1j*o[:, 1]
print(f"SUPERVISED FIT  f={f} w0={w0_first} disp={disp} {depth}x{width}: "
      f"NMSE_refl = {b.nmse_db(N, p_refl):.2f} dB   ({time.time()-t0:.0f}s)")

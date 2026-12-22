# How well can each radial model represent the true rounded box at all (no sound, no identification)?  The centre is fixed at the true centre,
# rho(u) = r + psi(u) is fitted to the true radial distance on 4000 Fibonacci directions: spherical harmonics of degree 2..L by least squares
# (r fitted too), the neural residual (as in run_ident_shape3d.py: pe 4, 64 x 3) by Adam.  Error = |true signed distance| at the fitted surface
# (same measure as shape_metrics in esm3d_shape.py), RMS and maximum, on 4000 other directions.   -> stdout, representability.json
import json, math
from pathlib import Path
import torch
import esm3d_shape as M, shape3d as S
torch.set_num_threads(1); HERE = Path(__file__).resolve().parent; SPEC = "3.3:2.5:1.4:0.8:0.6:0.5:0.1:20"; SP = S.parse(SPEC); RD = M.RD
c, half = torch.tensor(SP["c"], dtype=RD), torch.tensor(SP["size"]/2, dtype=RD)
U = M.sphere_dirs(4000); V = M.sphere_dirs(4001)                              # fit / test directions (different lattices)
rho_U, rho_V = S.rho_t(U, c, half, SP["r"], SP["deg"]).detach(), S.rho_t(V, c, half, SP["r"], SP["deg"]).detach()
def err(rho_fit):
    d = S.sdf_t(c + rho_fit[:, None]*V, c, half, SP["r"], SP["deg"]).abs(); return 1e3*float(torch.sqrt((d*d).mean())), 1e3*float(d.max())
out = {}
for L in (4, 6, 8):
    B = M.SHBasis(L=L); A = torch.cat([torch.ones(len(U), 1, dtype=RD), B(U)], 1); coef = torch.linalg.lstsq(A, rho_U[:, None]).solution[:, 0]
    rms, mx = err(torch.cat([torch.ones(len(V), 1, dtype=RD), B(V)], 1) @ coef); out[f"sh2-{L}"] = dict(n_par=B.n, rms_mm=rms, max_mm=mx)
    print(f"spherical harmonics, degree 2..{L} ({B.n} coefficients): surface error RMS {rms:.1f} mm, max {mx:.1f} mm")
net = M.ER.ResidualMLP3(pe=4, width=64, depth=3, s_out=0.10, seed=0); r = torch.tensor(float(rho_U.mean()), dtype=RD, requires_grad=True)
opt = torch.optim.Adam(net.params + [r], lr=2e-3)
for it in range(4000):
    opt.zero_grad(); loss = ((r + net(U) - rho_U)**2).mean(); loss.backward(); opt.step()
with torch.no_grad(): rms, mx = err(r + net(V))
out["nn"] = dict(n_par=net.n_params(), rms_mm=rms, max_mm=mx, iters=4000)
print(f"neural residual ({net.n_params()} weights, Adam 4000 iterations): surface error RMS {rms:.1f} mm, max {mx:.1f} mm")
with torch.no_grad(): rms, mx = err(torch.full_like(rho_V, float(rho_U.mean())))
out["sphere"] = dict(n_par=0, rms_mm=rms, max_mm=mx); print(f"sphere (mean radius {float(rho_U.mean()):.3f} m): surface error RMS {rms:.1f} mm, max {mx:.1f} mm")
(HERE/"representability.json").write_text(json.dumps(out, indent=1) + "\n")

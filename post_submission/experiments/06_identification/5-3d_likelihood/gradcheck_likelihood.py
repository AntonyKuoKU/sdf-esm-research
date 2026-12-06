# check lib/likelihood_torch.py against lib/likelihood.py (value) and its finite differences (gradient), and time both.
# Rectangle with per-wall beta (rect_robin_model), start +-10 cm (seed 0 of run_ident_lik), bands from argv.
# Run: python experiments/06_identification/5-3d_likelihood/gradcheck_likelihood.py 100,200 low
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, time, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import method_b_esm as b
from diffesm import TorchPhi, rect_robin_model
from likelihood import nll_low, nll_high
import likelihood_torch as lt
from fem_cache import get_fem_room
from scene import scene_cfgs
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET
torch.set_default_dtype(torch.float64)
freqs = [float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "100,200").split(",")]; obj = sys.argv[2] if len(sys.argv) > 2 else "low"
M, SNR = 10, 30.0
T = make_rect(objs=False); geo_t = SDFGeometryProj(T["sdf"](), T["bbox"]); src = np.array([T["src"]])
TH = np.array([0, 0, 5, 4], float)
cfgs = [dataclasses.replace(scene_cfgs([f], M=M, src=T["src"])[0], snr_db=SNR, known_strength=False) for f in freqs]
rng = np.random.default_rng(1000*0 + M); mics = geo_t.sample_interior(M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
ys = []
for cfg in cfgs:
    fem = get_fem_room(T["name"], T, cfg.k); p = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p)**2))*10**(-SNR/20)
    ys.append(p + ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)))
th0 = TH + 0.10*rng.choice([-1, 1], 4)*rng.uniform(0.5, 1.0, 4); b0 = np.tile([0.03, 0.0], (4, 1))
theta = torch.tensor(th0); betas = torch.tensor(b0); phi_fn, beta_fn, params = rect_robin_model(theta, betas)
phi = TorchPhi(phi_fn, params, T["bbox"]); phi.z_split = False; phi.corner_min_turn = 45.0; phi.frozen = {}; phi.geom_params = [0]

def f_np():
    geoms = [phi.geometry(c) for c in cfgs]; bc = [beta_fn(g["col"]).detach().numpy() for g in geoms]
    if obj == "low": return nll_low(cfgs, mics, ys, geoms, bc)[0]
    if obj == "lowk": return nll_low(cfgs, mics, ys, geoms, bc, known_source=True)[0]
    return nll_high(cfgs, mics, ys, geoms, bc, variance="band", known_a=True)[0]

t0 = time.time(); v_np = f_np(); t_np = time.time() - t0
h = 1e-5; g_fd = [torch.zeros_like(p) for p in params]
for p, g in zip(params, g_fd):
    for flat in range(p.numel()):
        with torch.no_grad(): p.view(-1)[flat] += h
        vp = f_np()
        with torch.no_grad(): p.view(-1)[flat] -= 2*h
        vm = f_np()
        with torch.no_grad(): p.view(-1)[flat] += h
        g.view(-1)[flat] = (vp - vm)/(2*h)
t_fd = time.time() - t0
t0 = time.time(); v_t, g_t = lt.value_and_grad(phi, cfgs, mics, ys, beta_fn, obj="low" if obj in ("low", "lowk") else "high", known_source=(obj == "lowk")); t_t = time.time() - t0
print(f"freqs {freqs} obj {obj}: value numpy {v_np:.6f} torch {v_t:.6f} (diff {v_t - v_np:.2e})")
print(f"time: numpy value {t_np:.2f} s, numpy central FD grad (all 12 params) {t_fd:.1f} s, torch value+grad {t_t:.2f} s")
for name, gf, gt in zip(("theta", "betas"), g_fd, g_t):
    gf, gt = gf.flatten().numpy(), gt.flatten().numpy()
    print(f" {name}: FD    {np.array2string(gf, precision=4, max_line_width=200)}\n {name}: torch {np.array2string(gt, precision=4, max_line_width=200)}\n {name}: ratio {np.array2string(gt/gf, precision=4, max_line_width=200)}")

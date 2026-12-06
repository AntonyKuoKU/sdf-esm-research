# 5-3 (a): the residual landscape along one wall (x1 offset -30..+30 cm, true beta), complex loss vs phase-less (|p|) loss,
# at 300 Hz, 1000 Hz and the 5 identification frequencies together.  Truth = realistic rectangle without objects, M = 10, seed 0.
# Output landscape.json.   Run: python experiments/06_identification/5-3_magnitude_loss/run_landscape.py
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, forward_backward, rect_robin_model, phaseless_targets
from fem_cache import get_fem_room
from scene import scene_cfgs
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET
torch.set_default_dtype(torch.float64)
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent
FREQS = [200, 300, 500, 700, 1000]; M = int(sys.argv[1]) if len(sys.argv) > 1 else 10; SNR = 30.0; DX = np.round(np.arange(-0.30, 0.3001, 0.01), 3)
T = make_rect(objs=False); geo_t = SDFGeometryProj(T["sdf"](), T["bbox"]); src = np.array([T["src"]])
TH = np.array([0, 0, 5, 4], float); BE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
cfgs = [dataclasses.replace(scene_cfgs([float(f)], M=M, src=T["src"])[0], snr_db=SNR, known_strength=False) for f in FREQS]
rng = np.random.default_rng(1000*0 + M); mics = geo_t.sample_interior(M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
p_obs = []
for cfg in cfgs:
    fem = get_fem_room(T["name"], T, cfg.k); p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-SNR/20)
    p_obs.append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)))
out = dict(freqs=FREQS, dx_cm=(100*DX).tolist(), complex={}, mag={})
for dx in DX:
    theta = torch.tensor(TH + np.array([0, 0, dx, 0])); betas = torch.tensor(BE); phi_fn, beta_fn, params = rect_robin_model(theta, betas); phi = TorchPhi(phi_fn, params, T["bbox"])
    geoms = [phi.geometry(c) for c in cfgs]
    _, Jc, _, _ = forward_backward(phi, cfgs, mics, p_obs, geoms=geoms, want_grad=False, beta_fn=beta_fn)
    targets = []
    for c, g, po in zip(cfgs, geoms, p_obs):
        t, _ = phaseless_targets(c, mics, np.abs(po), g, beta_fn(g["col"]).detach().numpy(), np.angle(b.G(mics, src, c.k)[:, 0]), iters=8); targets.append(t)
    _, Jm, _, _ = forward_backward(phi, cfgs, mics, targets, geoms=geoms, want_grad=False, beta_fn=beta_fn)
    out["complex"][f"{100*dx:.0f}"] = [float(v) for v in Jc]; out["mag"][f"{100*dx:.0f}"] = [float(v) for v in Jm]
    log(f"dx1 {100*dx:+5.1f} cm  complex dB {np.round(10*np.log10(Jc), 1)}  |p| dB {np.round(10*np.log10(Jm), 1)}")
    (HERE/f"landscape{"" if M == 10 else f"_M{M}"}.json").write_text(json.dumps(out, indent=1) + "\n")
log("LANDSCAPE DONE")

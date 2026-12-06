# 5-3 (b): residual landscape along the right wall x1 (-30..+30 cm, true beta) for bands centred at 1 kHz of width
# Df = 0 / 200 / 400 / 800 Hz (50 Hz spacing): per-frequency complex residual summed over the band, per-frequency |p| residual
# summed over the band, and the band-energy residual (one real number per mic = band rms, diffesm.bandenergy_targets).
# Truth = realistic rectangle without objects, seed 0.  M from argv (10 / 40).  Output landscape_band{_M40}.json
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, forward_backward, rect_robin_model, phaseless_targets, bandenergy_targets
from fem_cache import get_fem_room
from scene import scene_cfgs
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET
torch.set_default_dtype(torch.float64)
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent
M = int(sys.argv[1]) if len(sys.argv) > 1 else 10; SNR = 30.0; DX = np.round(np.arange(-0.30, 0.3001, 0.01), 3)
BANDS = {"0": [1000.0], "200": [900.0 + 50*i for i in range(5)], "400": [800.0 + 50*i for i in range(9)], "800": [600.0 + 50*i for i in range(17)]}
FREQS = sorted({f for v in BANDS.values() for f in v}); fidx = {f: i for i, f in enumerate(FREQS)}
T = make_rect(objs=False); geo_t = SDFGeometryProj(T["sdf"](), T["bbox"]); src = np.array([T["src"]])
TH = np.array([0, 0, 5, 4], float); BE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
cfgs = [dataclasses.replace(scene_cfgs([f], M=M, src=T["src"])[0], snr_db=SNR, known_strength=False) for f in FREQS]
rng = np.random.default_rng(1000*0 + M); mics = geo_t.sample_interior(M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin)
p_obs = []
for cfg in cfgs:
    fem = get_fem_room(T["name"], T, cfg.k); p_mic = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-SNR/20)
    p_obs.append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)))
log(f"M {M}, {len(FREQS)} freqs {FREQS[0]}..{FREQS[-1]}, FEM ready")
out = dict(M=M, freqs=FREQS, bands=BANDS, dx_cm=(100*DX).tolist(), complex={}, mag={}, energy={})
for dx in DX:
    theta = torch.tensor(TH + np.array([0, 0, dx, 0])); betas = torch.tensor(BE); phi_fn, beta_fn, params = rect_robin_model(theta, betas); phi = TorchPhi(phi_fn, params, T["bbox"])
    geoms = [phi.geometry(c) for c in cfgs]; bcols = [beta_fn(g["col"]).detach().numpy() for g in geoms]
    _, Jc, _, _ = forward_backward(phi, cfgs, mics, p_obs, geoms=geoms, want_grad=False, beta_fn=beta_fn)
    targets = [phaseless_targets(c, mics, np.abs(po), g, bc, np.angle(b.G(mics, src, c.k)[:, 0]), iters=4)[0] for c, g, bc, po in zip(cfgs, geoms, bcols, p_obs)]
    _, Jm, _, _ = forward_backward(phi, cfgs, mics, targets, geoms=geoms, want_grad=False, beta_fn=beta_fn)
    Je = {}
    for name, band in BANDS.items():
        sel = [fidx[f] for f in band]; yb = np.sqrt(np.mean(np.abs(np.array([p_obs[i] for i in sel]))**2, axis=0))
        t0 = [yb*b.G(mics, src, cfgs[i].k)[:, 0]/np.abs(b.G(mics, src, cfgs[i].k)[:, 0]) for i in sel]                       # warm start: direct-field phase, band amplitude
        tb = bandenergy_targets([cfgs[i] for i in sel], mics, yb, [geoms[i] for i in sel], [bcols[i] for i in sel], t0, iters=3)
        _, Jb, _, _ = forward_backward(phi, [cfgs[i] for i in sel], mics, tb, geoms=[geoms[i] for i in sel], want_grad=False, beta_fn=beta_fn)
        Je[name] = float(np.sum(Jb))
    key = f"{100*dx:.0f}"; out["complex"][key] = [float(v) for v in Jc]; out["mag"][key] = [float(v) for v in Jm]; out["energy"][key] = Je
    log(f"dx1 {100*dx:+5.1f} cm  complex(1k) {10*np.log10(Jc[fidx[1000.0]]):6.1f} dB  energy dB " + " ".join(f"{k}:{10*np.log10(v):6.1f}" for k, v in Je.items()))
    (HERE/f"landscape_band{'' if M == 10 else f'_M{M}'}.json").write_text(json.dumps(out, indent=1) + "\n")
log("LANDSCAPE DONE")

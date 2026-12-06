# 5-3 (d): likelihood landscapes (lib/likelihood.py) along the right wall x1 (-30..+30 cm, true beta) and along Re beta
# of wall 2 (true 0.10), truth = realistic rectangle without objects, seed 0, M = 10 and 40.
#   low  = marginal complex-Gaussian likelihood (ESM coefficients integrated out)      bands 100-300 Hz and 800-1200 Hz
#   high = dephased likelihood on the prediction-type (BVP) band energy ("band" / "perfreq")   bands at 1 kHz Df 0/200/400/800, and 100-300
#   ls   = the existing fit-type least-squares residual (reference)                     band 100-300 Hz
# Variants: lowk / highk = source strength (power) KNOWN.  Bands 100-300, 300-500, 500-700, 1 kHz Df 0/200/400/800.  Output landscape_lik.json.  Run: python experiments/06_identification/5-3d_likelihood/run_landscape_lik.py
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, forward_backward, rect_robin_model
from likelihood import nll_low, nll_high, bvp_field
from fem_cache import get_fem_room
from scene import scene_cfgs
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET
torch.set_default_dtype(torch.float64)
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; SNR = 30.0; MS = [10, 40]
DX = np.round(np.arange(-0.30, 0.3001, 0.01), 3); RB = np.round(np.arange(0.0, 0.3001, 0.01), 3)
BANDS = {"100_300": [100.0 + 50*i for i in range(5)], "300_500": [300.0 + 50*i for i in range(5)], "500_700": [500.0 + 50*i for i in range(5)],
         "1k_0": [1000.0], "1k_200": [900.0 + 50*i for i in range(5)], "1k_400": [800.0 + 50*i for i in range(9)], "1k_800": [600.0 + 50*i for i in range(17)]}
FREQS = sorted({f for v in BANDS.values() for f in v}); fidx = {f: i for i, f in enumerate(FREQS)}
T = make_rect(objs=False); geo_t = SDFGeometryProj(T["sdf"](), T["bbox"]); src = np.array([T["src"]])
TH = np.array([0, 0, 5, 4], float); BE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
cfgs = [dataclasses.replace(scene_cfgs([f], M=10, src=T["src"])[0], snr_db=SNR, known_strength=False) for f in FREQS]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]
mics, p_obs = {}, {}
for M in MS:
    rng = np.random.default_rng(1000*0 + M); mics[M] = geo_t.sample_interior(M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin); p_obs[M] = []
    for cfg, fem in zip(cfgs, fems):
        p_mic = cfg.beta_true*b.G(mics[M], src, cfg.k)[:, 0] + fem.reflected(mics[M]); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-SNR/20)
        p_obs[M].append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)))
log(f"FEM ready, {len(FREQS)} freqs")
allm = np.concatenate([mics[M] for M in MS]); split = np.cumsum([len(mics[M]) for M in MS])[:-1]

def evaluate(theta_np, betas_np):
    theta = torch.tensor(theta_np); betas = torch.tensor(betas_np); phi_fn, beta_fn, params = rect_robin_model(theta, betas); phi = TorchPhi(phi_fn, params, T["bbox"])
    geoms = [phi.geometry(c) for c in cfgs]; bcols = [beta_fn(g["col"]).detach().numpy() for g in geoms]
    Pall = np.array([bvp_field(c, g, bc, allm) for c, g, bc in zip(cfgs, geoms, bcols)])         # (F, M10+M40) one BVP per frequency
    out = {}
    for M, Pm in zip(MS, np.split(Pall, split, axis=1)):
        po = p_obs[M]; r = {}
        for name, band in BANDS.items():
            sel = [fidx[f] for f in band]; cs, ys, gs, bs = [cfgs[i] for i in sel], [po[i] for i in sel], [geoms[i] for i in sel], [bcols[i] for i in sel]
            if name not in ("1k_0", "1k_200", "1k_800"):
                r[f"low_{name}"] = nll_low(cs, mics[M], ys, gs, bs)[0]
                r[f"lowk_{name}"] = nll_low(cs, mics[M], ys, gs, bs, known_source=True)[0]
                r[f"ls_{name}"] = float(forward_backward(phi, cs, mics[M], ys, geoms=gs, want_grad=False, beta_fn=beta_fn)[0])
            for var in ("band", "perfreq"):
                r[f"high_{var}_{name}"] = nll_high(cs, mics[M], ys, None, None, variance=var, P=Pm[sel])[0]
                r[f"highk_{var}_{name}"] = nll_high(cs, mics[M], ys, None, None, variance=var, P=Pm[sel], known_a=True)[0]
        out[f"M{M}"] = r
    return out

res = dict(freqs=FREQS, bands=BANDS, dx_cm=(100*DX).tolist(), rb=RB.tolist(), wall={}, beta={})
for dx in DX:
    key = f"{100*dx:.0f}"; res["wall"][key] = evaluate(TH + np.array([0, 0, dx, 0]), BE)
    r = res["wall"][key]["M10"]; log(f"x1 {100*dx:+5.1f} cm  M10: low100-300 {r['low_100_300']:9.2f} lowk {r['lowk_100_300']:9.2f}  highband1k400 {r['high_band_1k_400']:9.2f} highk {r['highk_band_1k_400']:9.2f}  highband100-300 {r['high_band_100_300']:9.2f} highk {r['highk_band_100_300']:9.2f}")
    (HERE/"landscape_lik.json").write_text(json.dumps(res, indent=1) + "\n")
for rb in RB:
    be = BE.copy(); be[2, 0] = rb; key = f"{rb:.2f}"; res["beta"][key] = evaluate(TH, be)
    r = res["beta"][key]["M10"]; log(f"Re b2 {rb:.2f}  M10: low100-300 {r['low_100_300']:9.2f} lowk {r['lowk_100_300']:9.2f}  highband1k400 {r['high_band_1k_400']:9.2f} highk {r['highk_band_1k_400']:9.2f}  highband100-300 {r['high_band_100_300']:9.2f} highk {r['highk_band_100_300']:9.2f}")
    (HERE/"landscape_lik.json").write_text(json.dumps(res, indent=1) + "\n")
log("LIK LANDSCAPE DONE")

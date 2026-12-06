# 5-3 (b) check: the same landscape (right wall x1 -30..+30 cm, true beta) with a PREDICTION-based forward model: the ESM
# boundary-value solve of the shifted rectangle (BC rows only, known source strength), no observation rows, so nothing is
# fitted to the data.  Losses: complex, |p| per frequency, band rms energy per mic, for the bands of run_landscape_band.py.
# One BVP per frequency per dx serves both M = 10 and M = 40 mic sets.  Output landscape_bvp.json
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, rect_robin_model
from fem_cache import get_fem_room
from scene import scene_cfgs
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET
torch.set_default_dtype(torch.float64)
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; SNR = 30.0; DX = np.round(np.arange(-0.30, 0.3001, 0.01), 3); MS = [10, 40]
BANDS = {"0": [1000.0], "200": [900.0 + 50*i for i in range(5)], "400": [800.0 + 50*i for i in range(9)], "800": [600.0 + 50*i for i in range(17)]}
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
log("FEM ready")

def bvp_field(cfg, g, beta_col, pts):
    """BC rows only, unit source: p(x) = G(x,Z) c + extra(x) c_X + G(x,src)"""
    Z, col, n, extra = g["Z"], g["col"], g["n"], g["extra"]; cfg0 = dataclasses.replace(cfg, beta_imp=0.0); k = cfg.k
    cols = [b.bc_rows(col, n, Z, cfg0)] + ([np.einsum('nbd,nd->nb', extra.grad(col), n)] if extra is not None else []) + [b.bc_rows(col, n, src, cfg0)]
    F = np.concatenate([b.G(col, Z, k)] + ([extra.field(col)] if extra is not None else []) + [b.G(col, src, k)], 1)
    A = np.concatenate(cols, 1) - 1j*k*beta_col[:, None]*F; Aq, rhs = A[:, :-1], -A[:, -1]; nq = Aq.shape[1]
    c, *_ = np.linalg.lstsq(np.vstack([Aq, np.sqrt(cfg.lam_reg)*np.eye(nq)]), np.concatenate([rhs, np.zeros(nq)]), rcond=None)
    E = np.concatenate([b.G(pts, Z, k)] + ([extra.field(pts)] if extra is not None else []) + [b.G(pts, src, k)], 1)
    return E @ np.concatenate([c, [1.0]])

out = dict(freqs=FREQS, bands=BANDS, dx_cm=(100*DX).tolist(), **{f"M{M}": dict(complex={}, mag={}, energy={}) for M in MS})
allm = np.concatenate([mics[M] for M in MS]); split = np.cumsum([len(mics[M]) for M in MS])[:-1]
for dx in DX:
    theta = torch.tensor(TH + np.array([0, 0, dx, 0])); betas = torch.tensor(BE); phi_fn, beta_fn, params = rect_robin_model(theta, betas); phi = TorchPhi(phi_fn, params, T["bbox"])
    P = []
    for cfg in cfgs:
        g = phi.geometry(cfg); P.append(cfg.beta_true*bvp_field(cfg, g, beta_fn(g["col"]).detach().numpy(), allm))
    key = f"{100*dx:.0f}"
    for M, Pm in zip(MS, np.split(np.array(P), split, axis=1)):
        po = np.array(p_obs[M])
        out[f"M{M}"]["complex"][key] = [float(np.sum(np.abs(Pm[i] - po[i])**2)/np.sum(np.abs(po[i])**2)) for i in range(len(FREQS))]
        out[f"M{M}"]["mag"][key] = [float(np.sum((np.abs(Pm[i]) - np.abs(po[i]))**2)/np.sum(np.abs(po[i])**2)) for i in range(len(FREQS))]
        Je = {}
        for name, band in BANDS.items():
            sel = [fidx[f] for f in band]; yb = np.sqrt(np.mean(np.abs(po[sel])**2, 0)); Eb = np.sqrt(np.mean(np.abs(Pm[sel])**2, 0))
            Je[name] = float(np.sum((Eb - yb)**2)/np.sum(yb**2))
        out[f"M{M}"]["energy"][key] = Je
    log(f"dx1 {100*dx:+5.1f} cm  M40 complex(1k) {10*np.log10(out['M40']['complex'][key][fidx[1000.0]]):6.1f} dB  energy dB " + " ".join(f"{k}:{10*np.log10(v):6.1f}" for k, v in out['M40']['energy'][key].items()))
    (HERE/"landscape_bvp.json").write_text(json.dumps(out, indent=1) + "\n")
log("BVP LANDSCAPE DONE")

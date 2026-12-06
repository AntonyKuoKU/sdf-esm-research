# 5-3 (f): how significant is the likelihood landscape against the REAL causes of dephasing (12/02 advisor's question):
#   (a) sound-speed mismatch between model and reality  (temperature: 1 K ~ 0.17 %)   -> model c = c0 (1 + eps), eps fixed
#       (0.3 / 1 / 2 %) or random per frequency (sigma 0.3 / 1 %, 3 realisations)   [data = FEM at the nominal c]
#   (b) wall fluctuation between the frequency measurements (time-varying walls)      -> data_f = p_FEM,f + beta_true [p_ESM(theta + d_f) - p_ESM(theta)],
#       d_f ~ N(0, sigma_w^2) per wall per frequency, sigma_w = 0.5 / 1 / 2 cm, 5 realisations   [model unchanged]
#   baseline data already contain the static +-1 cm wall roughness and the per-wall beta of the realistic rectangle (FEM).
# Landscape: right wall x1 -30..+30 cm (2 cm), true beta, M = 10 and 40, bands 100-300 / 300-500 / 700-1000 Hz,
# objectives: low = marginal (coherent) likelihood, high = dephased band-energy likelihood (a profiled).
# Output landscape_robust.json.  Run: python experiments/06_identification/5-3f_landscape_robust/run_landscape_robust.py
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, dataclasses
from pathlib import Path
import numpy as np, torch
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import matplotlib; matplotlib.use("Agg")
import method_b_esm as b
from diffesm import TorchPhi, rect_robin_model
from likelihood import nll_low, nll_high, bvp_field
from fem_cache import get_fem_room
from scene import scene_cfgs
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET
torch.set_default_dtype(torch.float64)
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; SNR = 30.0; MS = [10, 40]
DX = np.round(np.arange(-0.30, 0.3001, 0.02), 3)
BANDS = {"100_300": [100.0 + 50*i for i in range(5)], "300_500": [300.0 + 50*i for i in range(5)], "700_1000": [700.0 + 50*i for i in range(7)]}
FREQS = sorted({f for v in BANDS.values() for f in v}); fidx = {f: i for i, f in enumerate(FREQS)}
C_FIXED = [0.003, 0.01, 0.02]; C_RAND = [0.003, 0.01]; W_SIG = [0.005, 0.01, 0.02]; NREAL_C, NREAL_W = 3, 5
T = make_rect(objs=False); geo_t = SDFGeometryProj(T["sdf"](), T["bbox"]); src = np.array([T["src"]])
TH = np.array([0, 0, 5, 4], float); BE = np.array([[bb.real, bb.imag] for bb in BETA_SET[:4]])
cfgs = [dataclasses.replace(scene_cfgs([f], M=10, src=T["src"])[0], snr_db=SNR, known_strength=False) for f in FREQS]
fems = [get_fem_room(T["name"], T, c.k) for c in cfgs]
mics, p_base = {}, {}
for M in MS:
    rng = np.random.default_rng(1000*0 + M); mics[M] = geo_t.sample_interior(M, rng, margin=cfgs[0].mic_margin, avoid=src[0], avoid_r=cfgs[0].mic_margin); p_base[M] = []
    for cfg, fem in zip(cfgs, fems):
        p_mic = cfg.beta_true*b.G(mics[M], src, cfg.k)[:, 0] + fem.reflected(mics[M]); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-SNR/20)
        p_base[M].append(p_mic + ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)))
log(f"FEM ready, {len(FREQS)} freqs")
allm = np.concatenate([mics[M] for M in MS]); split = np.cumsum([len(mics[M]) for M in MS])[:-1]

def model_fields(cfgs_m, theta_np, betas_np):
    """geoms, beta columns and BVP fields at all mics for one model (list of cfgs, possibly with perturbed c)"""
    theta = torch.tensor(theta_np); betas = torch.tensor(betas_np); phi_fn, beta_fn, params = rect_robin_model(theta, betas); phi = TorchPhi(phi_fn, params, T["bbox"])
    geoms = [phi.geometry(c) for c in cfgs_m]; bcols = [beta_fn(g["col"]).detach().numpy() for g in geoms]
    Pall = np.array([bvp_field(c, g, bc, allm) for c, g, bc in zip(cfgs_m, geoms, bcols)])
    return geoms, bcols, Pall

# --- wall-fluctuation data sets: data_f = base_f + beta_true [bvp(theta + d_f) - bvp(theta)]  (ESM, nominal c, flat walls)
log("building wall-fluctuation data sets")
_, _, P0 = model_fields(cfgs, TH, BE)
data_sets = {"base": p_base}; wall_draws = {}
rngw = np.random.default_rng(777)
for sw in W_SIG:
    for r in range(NREAL_W):
        d = rngw.standard_normal((len(FREQS), 4))*sw; name = f"wall{100*sw:.1f}cm_r{r}"; wall_draws[name] = d.tolist(); ds = {M: [] for M in MS}
        for i, cfg in enumerate(cfgs):
            _, _, Pd = model_fields([cfg], TH + d[i], BE); dp = cfg.beta_true*(Pd[0] - P0[i])
            for M, dpm in zip(MS, np.split(dp, split)): ds[M].append(p_base[M][i] + dpm)
        data_sets[name] = ds
        log(f"  {name}: rms wall shift {np.sqrt(np.mean(d**2))*100:.2f} cm, |dp|/|p| M10 band700-1000 {np.sqrt(np.mean([np.sum(np.abs(ds[10][i]-p_base[10][i])**2)/np.sum(np.abs(p_base[10][i])**2) for i in [fidx[f] for f in BANDS['700_1000']]])):.3f}")

def evaluate(cfgs_m, theta_np, data_names):
    geoms, bcols, Pall = model_fields(cfgs_m, theta_np, BE); out = {}
    for M, Pm in zip(MS, np.split(Pall, split, axis=1)):
        out[f"M{M}"] = {}
        for dn in data_names:
            po = data_sets[dn][M]; r = {}
            for name, band in BANDS.items():
                sel = [fidx[f] for f in band]; cs, ys, gs, bs = [cfgs_m[i] for i in sel], [po[i] for i in sel], [geoms[i] for i in sel], [bcols[i] for i in sel]
                r[f"low_{name}"] = nll_low(cs, mics[M], ys, gs, bs)[0]
                r[f"high_{name}"] = nll_high(cs, mics[M], ys, None, None, variance="band", P=Pm[sel])[0]
            out[f"M{M}"][dn] = r
    return out

# --- model variants (sound speed)
models = {"base": [0.0]*len(FREQS)}
for e in C_FIXED: models[f"c{100*e:.1f}pct"] = [e]*len(FREQS)
rngc = np.random.default_rng(555)
for s in C_RAND:
    for r in range(NREAL_C): models[f"cjit{100*s:.1f}pct_r{r}"] = (rngc.standard_normal(len(FREQS))*s).tolist()
res = dict(freqs=FREQS, bands=BANDS, dx_cm=(100*DX).tolist(), models=models, wall_draws=wall_draws, scans={})
for mname, eps in models.items():
    cfgs_m = [dataclasses.replace(c, c=c.c*(1 + e)) for c, e in zip(cfgs, eps)]
    dnames = list(data_sets) if mname == "base" else ["base"]
    res["scans"][mname] = {}
    for dx in DX:
        key = f"{100*dx:.0f}"; res["scans"][mname][key] = evaluate(cfgs_m, TH + np.array([0, 0, dx, 0]), dnames)
        r = res["scans"][mname][key]["M10"]["base"]
        log(f"{mname:16s} x1 {100*dx:+5.1f} cm  M10 base: low100-300 {r['low_100_300']:9.2f} low700-1000 {r['low_700_1000']:9.2f} high700-1000 {r['high_700_1000']:9.2f}")
    (HERE/"landscape_robust.json").write_text(json.dumps(res, indent=1) + "\n")
log("ROBUST LANDSCAPE DONE")

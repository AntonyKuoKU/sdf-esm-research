# Diagnose why the all-correct model gets WORSE with more microphones at 1 kHz (rect, objects on): per-seed values,
# mic distances, noise-free observations, larger mic margin, different BC weight / Tikhonov.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, time, dataclasses
from pathlib import Path
import numpy as np
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room
from evalgeo import Context
from scene import scene_cfgs
from rooms_real import make_rect
from tol_model import Model
T = make_rect(); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"])
for f in (300.0, 1000.0):
    cfg0 = scene_cfgs([f], M=10, src=T["src"])[0]; cfg0 = dataclasses.replace(cfg0, snr_db=30.0, known_strength=False)
    fem = get_fem_room(T["name"], T, cfg0.k); ctx = Context(sdf_t, geo_t, cfg0, fem); pin, mask, p_gt = ctx.pin, ctx.mask, ctx.p_gt
    variants = {"as run": cfg0, "w_bc x10": dataclasses.replace(cfg0, w_bc=10.0), "w_bc /10": dataclasses.replace(cfg0, w_bc=0.1), "lam 1e-4": dataclasses.replace(cfg0, lam_reg=1e-4)}
    mdls = {k: Model(T, c, pin) for k, c in variants.items()}
    print(f"\n### {f:.0f} Hz  B {mdls['as run'].B} Nc {mdls['as run'].Nc}", flush=True)
    # forward reference: BC rows only + the true source amplitude -> pure model error
    m0 = mdls["as run"]; A = m0.Abc; n = A.shape[1]
    x0 = np.linalg.lstsq(np.vstack([A[:, :-1], np.sqrt(cfg0.lam_reg)*np.eye(n - 1)]), np.concatenate([-A[:, -1]*cfg0.beta_true, np.zeros(n - 1)]), rcond=None)[0]
    p_fw = m0.Fpin[:, :-1] @ x0 + m0.Fpin[:, -1]*cfg0.beta_true
    print(f"forward (BC only, true amplitude): {b.nmse_db(p_fw[mask], p_gt[mask]):6.1f} dB")
    print("M  seed  minDist(m)  |  " + "  ".join(f"{k:>9s}" for k in variants) + "  | noise-free  margin0.8  (as-run cfg)")
    for M in (5, 10, 20, 40):
        for seed in range(3):
            rng = np.random.default_rng(1000*seed + M)
            mics = geo_t.sample_interior(M, rng, margin=cfg0.mic_margin, avoid=ctx.src[0], avoid_r=cfg0.mic_margin)
            p_mic = cfg0.beta_true*b.G(mics, ctx.src, cfg0.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg0.snr_db/20)
            noise = ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)); p_obs = p_mic + noise
            vals = [b.nmse_db(m.field_at_pin(m.solve(mics, p_obs))[mask], p_gt[mask]) for m in mdls.values()]
            v_nf = b.nmse_db(m0.field_at_pin(m0.solve(mics, p_mic))[mask], p_gt[mask])
            rng2 = np.random.default_rng(1000*seed + M); mics2 = geo_t.sample_interior(M, rng2, margin=0.8, avoid=ctx.src[0], avoid_r=0.8)
            p2 = cfg0.beta_true*b.G(mics2, ctx.src, cfg0.k)[:, 0] + fem.reflected(mics2); p2 = p2 + ns/np.sqrt(2)*(rng2.standard_normal(M) + 1j*rng2.standard_normal(M))
            v_m = b.nmse_db(m0.field_at_pin(m0.solve(mics2, p2))[mask], p_gt[mask])
            print(f"{M:2d}  {seed}   {-sdf_t(mics).max():6.2f}      |  " + "  ".join(f"{v:9.1f}" for v in vals) + f"  | {v_nf:9.1f}  {v_m:9.1f}", flush=True)
print("DIAG DONE")

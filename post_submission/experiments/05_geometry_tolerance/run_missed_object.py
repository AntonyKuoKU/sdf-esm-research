# Chapter 4, item "how big must a missed object be to matter": truth = realistic rectangle (wobble, per-wall beta)
# with ONE disc of radius r at (3.6, 2.9); model = everything correct except the disc is missing (noobj) vs all correct (exact).
# r = 0 (no object) is the control. Output missed_object.json (same row format as tolerance_*.json, keys r{mm}).
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses, traceback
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

ap = argparse.ArgumentParser()
ap.add_argument("--radii", nargs="+", type=float, default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50])
ap.add_argument("--freqs", nargs="+", type=float, default=[100, 200, 300, 500, 700, 1000, 1250, 1500])
ap.add_argument("--M", nargs="+", type=int, default=[5, 10, 20, 40]); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--snr", type=float, default=30.0)
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent; JF = HERE/"missed_object.json"
rows = json.loads(JF.read_text())["rows"] if JF.exists() else {}
for r in args.radii:
    key = f"r{int(round(1e3*r))}"; ob = [["disc", [3.6, 2.9, r]]] if r > 0 else []
    T = make_rect(objs_override=ob, tag_extra=f"_{key}"); Rno = make_rect(objs_override=[], tag_extra=f"_{key}")
    rows.setdefault(key, dict(r=r, freqs={})); sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"])
    log(f"==== {key}")
    for f in args.freqs:
        cfg = scene_cfgs([f], M=10, src=T["src"])[0]; cfg = dataclasses.replace(cfg, snr_db=args.snr, known_strength=False)
        fem = get_fem_room(T["name"], T, cfg.k); ctx = Context(sdf_t, geo_t, cfg, fem); pin, mask, p_gt = ctx.pin, ctx.mask, ctx.p_gt
        obs = {}
        for M in args.M:
            for seed in range(args.seeds):
                rng = np.random.default_rng(1000*seed + M)
                mics = geo_t.sample_interior(M, rng, margin=cfg.mic_margin, avoid=ctx.src[0], avoid_r=cfg.mic_margin)
                p_mic = cfg.beta_true*b.G(mics, ctx.src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
                obs[(M, seed)] = (mics, p_mic + ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)))
        fr = rows[key]["freqs"].setdefault(f"{f:.0f}", {})
        for mname, Rm in (("exact", T), ("noobj", Rno)):
            if mname in fr and all(str(M) in fr[mname] for M in args.M): continue
            if mname == "noobj" and r == 0: continue
            t0 = time.time()
            try:
                mdl = Model(Rm, cfg, pin); res = {}
                for M in args.M:
                    vals = []
                    for seed in range(args.seeds):
                        mics, p_obs = obs[(M, seed)]; x = mdl.solve(mics, p_obs); vals.append(float(b.nmse_db(mdl.field_at_pin(x)[mask], p_gt[mask])))
                    res[str(M)] = dict(nmse_dB=vals, median_dB=float(np.median(vals)))
                fr[mname] = dict(res, B=int(mdl.B), Nc=int(mdl.Nc), t_s=time.time() - t0, r_over_lambda=r/cfg.wavelength)
                log(f"  {f:5.0f} Hz  {mname:6s} r/λ {r/cfg.wavelength:5.2f} | " + "  ".join(f"M{M} {res[str(M)]['median_dB']:6.1f}" for M in args.M) + f"  ({time.time()-t0:.0f}s)")
            except Exception as ex:
                log(f"  {f:.0f} Hz {mname} FAILED: {ex!r}"); traceback.print_exc()
            JF.write_text(json.dumps(dict(rows=rows, args=vars(args)), indent=1) + "\n")
log("MISSED OBJECT DONE")

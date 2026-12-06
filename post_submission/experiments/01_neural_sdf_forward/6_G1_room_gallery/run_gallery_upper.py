# Empty-room shape gallery, step 1: the UPPER BOUND with the exact SDF.
# For every room in rooms_gallery.GALLERY and every frequency: FEM reference (cached), then four ESM
# discretisations from the exact SDF -- room rule (scene_cfgs: delta min(0.1 lam, 10 cm), ES min(lam/12, 8 cm),
# col min(lam/15, 6.4 cm)) and the automatic inradius rule (autodelta), each without / with wedge bases at the
# re-entrant corners detected from the SDF.  BVP (no mics) and estimation mode (M = 10, SNR 30 dB, 3 seeds).
# Run: python experiments/01_neural_sdf_forward/6_G1_room_gallery/run_gallery_upper.py [--rooms ...] [--freqs 100 300 500 700 1000] [--seeds 3]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses, traceback
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room
from corner_basis import solve_esm_aug, corner_bases_from_sdf
from evalgeo import Context
from autodelta import auto_discretisation
from scene import scene_cfgs
from rooms_gallery import GALLERY, ORDER

ap = argparse.ArgumentParser()
ap.add_argument("--rooms", nargs="+", default=ORDER); ap.add_argument("--freqs", nargs="+", type=float, default=[100, 300, 500, 700, 1000])
ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--tag", default=""); ap.add_argument("--fem_only", action="store_true")
ap.add_argument("--variants", nargs="+", default=["room", "auto"], help="room / auto / fine (auto delta, ES and col spacing halved = 0.4 delta); each also +wedge when re-entrant corners exist")
args = ap.parse_args()
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
JF = HERE/f"gallery_upper{args.tag}.json"
rows = json.loads(JF.read_text())["rows"] if JF.exists() else {}

def solve_eval(ctx, geo_true, Z, col, n, extra, seeds):
    cfg = ctx.cfg; cfg_bvp = dataclasses.replace(cfg, use_obs_rows=False, known_strength=True)
    est, _, _, diag = solve_esm_aug(cfg_bvp, np.zeros((0, 2)), np.zeros(0), Z, col, n, extra)
    bvp = float(b.nmse_db(est(ctx.pin, with_direct=False), ctx.p_refl_gt)); tots = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        mics = geo_true.sample_interior(cfg.M, rng, margin=cfg.mic_margin, avoid=ctx.src[0], avoid_r=cfg.mic_margin)
        p_mic = cfg.beta_true*b.G(mics, ctx.src, cfg.k)[:, 0] + ctx.fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
        p_obs = p_mic + ns/np.sqrt(2)*(rng.standard_normal(cfg.M) + 1j*rng.standard_normal(cfg.M))
        e, _, _, _ = solve_esm_aug(cfg, mics, p_obs, Z, col, n, extra); tots.append(float(b.nmse_db(e(ctx.pin)[ctx.mask], ctx.p_gt[ctx.mask])))
    return dict(B=len(Z), Nc=len(col), n_wedge=int(diag["n_extra"]), bvp_refl_dB=bvp, est_total_dB=tots, est_median_dB=float(np.median(tots)))

for rk in args.rooms:
    R = GALLERY[rk](); sdf = R["sdf"](); geo = SDFGeometryProj(sdf, R["bbox"]); rows.setdefault(rk, dict(label=R["label"], area=R["area"], corners=R["corners"], src=list(R["src"]), freqs={}))
    log(f"==== {rk}  ({R['label']})  area {R['area']:.2f} m2  corners {sorted({round(a) for _, a in R['corners']})}")
    for f in args.freqs:
        cfg = scene_cfgs([f], M=10, src=R["src"])[0]; lam = cfg.wavelength
        try:
            t0 = time.time(); fem = get_fem_room("gal_" + rk, R, cfg.k); tf = time.time() - t0
        except Exception as e:
            log(f"  {f:.0f} Hz FEM FAILED: {e!r}"); traceback.print_exc(); continue
        if args.fem_only: log(f"  {f:.0f} Hz FEM ndof {fem.ndof} ({tf:.0f}s)"); continue
        ctx = Context(sdf, geo, cfg, fem); r = rows[rk]["freqs"].get(f"{f:.0f}", {})
        try: extra = corner_bases_from_sdf(geo, cfg.k, 2)
        except Exception as e: log(f"  wedge detection failed: {e!r}"); extra = None
        loops = geo.oriented_loops(0.0)
        Zr, _ = geo.level_set(cfg.delta_frac*lam, cfg.es_spacing_frac*lam); colr, nr = geo.level_set(0.0, cfg.col_spacing_frac*lam)
        g = auto_discretisation(geo, lam, loops=loops)
        disc = {"room": (Zr, colr, nr), "auto": (g["Z"], g["col"], g["n"])}
        if "fine" in args.variants:
            d0 = g["loops"][0]["delta"]; es0 = g["loops"][0]["es"]; cs0 = g["loops"][0]["cs"]
            Zf, _ = geo.level_set(d0, 0.5*es0); colf, nf = geo.level_set(0.0, 0.5*cs0); disc["fine"] = (Zf, colf, nf)
        for name, (Z, col, n) in disc.items():
            if name not in args.variants: continue
            for wname, ex in (("", None), ("+wedge", extra)):
                if ex is None and wname: continue
                t0 = time.time()
                try: r[name + wname] = dict(solve_eval(ctx, geo, Z, col, n, ex, args.seeds), t_s=time.time() - t0)
                except Exception as e: log(f"  {name}{wname} failed: {e!r}"); r[name + wname] = dict(error=repr(e))
        if "auto" in r: r["auto"]["delta_cm"] = [e["delta"]*100 for e in g["loops"]]; r["auto"]["r_p10_cm"] = [e["r_p10"]*100 for e in g["loops"]]; r["auto"]["r_min_cm"] = [e["r_min"]*100 for e in g["loops"]]
        if "fine" in r: r["fine"]["delta_cm"] = g["loops"][0]["delta"]*100; r["fine"]["es_cm"] = 50*g["loops"][0]["es"]; r["fine"]["cs_cm"] = 50*g["loops"][0]["cs"]
        if "room" in r: r["room"]["delta_cm"] = cfg.delta_frac*lam*100
        r["n_loops"] = len(loops); r["fem_ndof"] = int(fem.ndof); r["fem_s"] = tf
        rows[rk]["freqs"][f"{f:.0f}"] = r
        s = "  ".join(f"{k}: B {v['B']} BVP {v['bvp_refl_dB']:6.1f} est {v['est_median_dB']:6.1f}" for k, v in r.items() if isinstance(v, dict) and "B" in v)
        log(f"  {f:4.0f} Hz  ndof {fem.ndof} ({tf:.0f}s)  delta {g['loops'][0]['delta']*100:.1f} cm  wedge cols {extra.field(np.zeros((1, 2))).shape[1] if extra is not None else 0} | {s}")
        JF.write_text(json.dumps(dict(rows=rows, args=vars(args)), indent=1) + "\n")
log("GALLERY UPPER DONE")

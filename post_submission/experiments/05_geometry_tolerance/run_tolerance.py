# Chapter 4 main experiment: how coarse may the model geometry be for sound-field reconstruction?
# Truth = FEM of a realistic room (wobble, objects, per-wall beta) [and the same room without objects as control].
# Model = ESM with deliberately coarse geometry:
#   exact      all correct (upper bound)              flat       wobble ignored (flat walls)
#   noobj      objects ignored                        rigid      beta = 0 everywhere
#   betamean   one uniform beta (mean of the walls)   shift{1,3,10,30}  walls moved by +-d cm (alternating), flat
#   tape       "tape measure": flat, no objects, rigid, exact dims         tape3   tape + 3 cm shift
#   nogeo      no geometry at all: ES on a circle around the room, observation rows only, Tikhonov chosen by LOO
# Reconstruction NMSE of the TOTAL field at the interior grid of the true room (source amplitude unknown).
# Run: python experiments/05_geometry_tolerance/run_tolerance.py --rooms rect [--objs 1 0] [--M 5 10 20 40] [--seeds 3]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, time, argparse, dataclasses, traceback
from pathlib import Path
import numpy as np
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import method_b_esm as b
from geometry_sdf_proj import SDFGeometryProj
from fem_cache import get_fem_room
from corner_basis import corner_bases_from_sdf
from evalgeo import Context
from autodelta import auto_discretisation
from scene import scene_cfgs
from rooms_real import REAL, ORDER, BETA_SET, WOBBLE_AMP

ap = argparse.ArgumentParser()
ap.add_argument("--rooms", nargs="+", default=ORDER); ap.add_argument("--objs", nargs="+", type=int, default=[1, 0])
ap.add_argument("--freqs", nargs="+", type=float, default=[100, 200, 300, 500, 700, 1000, 1250, 1500])
ap.add_argument("--M", nargs="+", type=int, default=[5, 10, 20, 40]); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--models", nargs="+", default=["exact", "flat", "noobj", "rigid", "betamean", "shift1", "shift3", "shift10", "shift30", "tape", "tape3", "nogeo"])
ap.add_argument("--tag", default=""); ap.add_argument("--loo", action="store_true", help="choose the BC weight per solve by leave-one-mic-out")
args = ap.parse_args(); t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
HERE = Path(__file__).resolve().parent


from tol_model import model_room, Model


JF = HERE/f"tolerance{args.tag}.json"; rows = json.loads(JF.read_text())["rows"] if JF.exists() else {}
for rk in args.rooms:
    for objs in args.objs:
        T = REAL[rk](objs=bool(objs)); key = f"{rk}_obj{objs}"; rows.setdefault(key, dict(label=T["label"], objs=bool(objs), freqs={}))
        sdf_t = T["sdf"](); geo_t = SDFGeometryProj(sdf_t, T["bbox"])
        models = [m for m in args.models if not (m == "noobj" and not objs)]
        log(f"==== {key}  models {models}")
        for f in args.freqs:
            cfg = scene_cfgs([f], M=10, src=T["src"])[0]; cfg = dataclasses.replace(cfg, snr_db=args.snr, known_strength=False)
            fem = get_fem_room(T["name"], T, cfg.k); ctx = Context(sdf_t, geo_t, cfg, fem); pin, mask = ctx.pin, ctx.mask; p_gt = ctx.p_gt
            # observation sets (shared by all models): M x seeds
            obs = {}
            for M in args.M:
                for seed in range(args.seeds):
                    rng = np.random.default_rng(1000*seed + M)
                    mics = geo_t.sample_interior(M, rng, margin=cfg.mic_margin, avoid=ctx.src[0], avoid_r=cfg.mic_margin)
                    p_mic = cfg.beta_true*b.G(mics, ctx.src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p_mic)**2))*10**(-cfg.snr_db/20)
                    obs[(M, seed)] = (mics, p_mic + ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)))
            fr = rows[key]["freqs"].setdefault(f"{f:.0f}", {})
            for mname in models:
                if mname in fr and all(str(M) in fr[mname] for M in args.M): continue
                t0 = time.time()
                try:
                    Rm = T if mname in ("exact", "nogeo") else model_room(rk, bool(objs), mname)
                    mdl = Model(Rm, cfg, pin, nogeo=(mname == "nogeo"), interior=mname.endswith("_int")); res = {}
                    for M in args.M:
                        vals = []; ws = []; vmag = []
                        for seed in range(args.seeds):
                            mics, p_obs = obs[(M, seed)]
                            if args.loo: x, w = mdl.solve_loo(mics, p_obs); ws.append(w)
                            else: x = mdl.solve(mics, p_obs)
                            p_est = mdl.field_at_pin(x); vals.append(float(b.nmse_db(p_est[mask], p_gt[mask])))
                            vmag.append(float(b.nmse_db(np.abs(p_est[mask]), np.abs(p_gt[mask]))))     # phase-less metric: NMSE of |p|
                        res[str(M)] = dict(nmse_dB=vals, median_dB=float(np.median(vals)), nmse_mag_dB=vmag, median_mag_dB=float(np.median(vmag)), w_bc=ws)
                    fr[mname] = dict(res, B=int(mdl.B), Nc=int(mdl.Nc), t_s=time.time() - t0)
                    log(f"  {f:5.0f} Hz  {mname:9s} B {mdl.B:5d} Nc {mdl.Nc:5d}{' int ' + str(len(mdl.Zint)) if mdl.Zint is not None else ''} | " + "  ".join(f"M{M} {res[str(M)]['median_dB']:6.1f}" for M in args.M) + f"  ({time.time()-t0:.0f}s)")
                except Exception as ex:
                    log(f"  {f:.0f} Hz {mname} FAILED: {ex!r}"); traceback.print_exc()
                JF.write_text(json.dumps(dict(rows=rows, args=vars(args)), indent=1) + "\n")
log("TOLERANCE DONE")

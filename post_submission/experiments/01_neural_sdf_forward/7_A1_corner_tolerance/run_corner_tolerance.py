# A1: how sharp must a convex corner be?  Take polygon rooms from the gallery, round every CONVEX corner
# with a fillet of radius R (re-entrant corners stay sharp), build the exact SDF of the rounded room
# (inset polygon by R, then phi - R = Minkowski dilation by a disk), run the ESM with the fine discretisation
# (auto delta, spacing 0.4 delta, wedge bases at the re-entrant corners) and compare with the FEM of the
# UNROUNDED room.  R = 0 must reproduce the gallery upper bound (fine+wedge).
# Run: python experiments/01_neural_sdf_forward/7_A1_corner_tolerance/run_corner_tolerance.py [--rooms rect triangle hexagon star5_r0.5] [--radii_mm 0 0.5 1 2 4 8]
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
from paths import EXP  # other experiments' results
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
from rooms_hybrid import PolygonSDF
from rooms_gallery import GALLERY, _close_dense

ap = argparse.ArgumentParser()
ap.add_argument("--rooms", nargs="+", default=["rect", "triangle", "hexagon", "star5_r0.5"])
ap.add_argument("--radii_mm", nargs="+", type=float, default=[0, 0.5, 1, 2, 4, 8])
ap.add_argument("--freqs", nargs="+", type=float, default=[100, 300, 500, 700, 1000]); ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--tag", default="")
args = ap.parse_args()
t00 = time.time(); log = lambda s: print(f"[{time.time()-t00:6.0f}s] {s}", flush=True)
JF = HERE/f"corner_tolerance{args.tag}.json"; rows = json.loads(JF.read_text())["rows"] if JF.exists() else {}
UP = json.loads((EXP/"01_neural_sdf_forward"/"6_G1_room_gallery"/"gallery_upper.json").read_text())["rows"]


def inset_polygon(V, R):
    """offset every edge of a CCW simple polygon inward by R; new vertices = intersections of adjacent offset lines"""
    V = np.asarray(V, float); n = len(V); out = []
    e = np.roll(V, -1, axis=0) - V; nrm = np.stack([-e[:, 1], e[:, 0]], 1); nrm /= np.linalg.norm(nrm, axis=1)[:, None]   # left normal = inward for CCW
    for i in range(n):
        a1 = V[i - 1] + R*nrm[i - 1]; d1 = e[i - 1]; a2 = V[i] + R*nrm[i]; d2 = e[i]
        A = np.array([d1, -d2]).T; lam = np.linalg.solve(A, a2 - a1); out.append(a1 + lam[0]*d1)
    return np.array(out)


class RoundedSDF:
    """phi_R = sdf(inset_R(P)) - R : exact outside and on the boundary; convex corners -> arcs of radius R, re-entrant corners unchanged"""
    def __init__(self, V, R):
        self.R = R; self.inner = PolygonSDF(_close_dense(inset_polygon(V, R), 0.005)) if R > 0 else PolygonSDF(_close_dense(V, 0.005))
    def __call__(self, p): return self.inner(p) - self.R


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
    return dict(B=len(Z), Nc=len(col), n_wedge=int(diag["n_extra"]), bvp_refl_dB=bvp, est_median_dB=float(np.median(tots)) if tots else None)


for rk in args.rooms:
    Rm = GALLERY[rk](); V = np.array([p for p, a in Rm["corners"]]); sdf_true = Rm["sdf"](); geo_true = SDFGeometryProj(sdf_true, Rm["bbox"])
    conv = sorted({round(a) for _, a in Rm["corners"] if a < 180}); reen = sorted({round(a) for _, a in Rm["corners"] if a > 180})
    rows.setdefault(rk, dict(label=Rm["label"], convex_deg=conv, reentrant_deg=reen, radii={}))
    log(f"==== {rk} ({Rm['label']})  convex {conv}  re-entrant {reen}")
    for Rmm in args.radii_mm:
        R = Rmm*1e-3; sdfR = RoundedSDF(V, R); geo = SDFGeometryProj(sdfR, Rm["bbox"])
        # check: the rounded boundary is at most R from the true boundary, and exactly R at the convex corners
        Vl = np.vstack(geo.oriented_loops(0.0)); dmax = float(np.abs(sdf_true(Vl)).max())          # refined zero-loop vertices (5 mm)
        gap = [1e3*float(np.linalg.norm(Vl - np.array(p), axis=1).min()) for p, a in Rm["corners"] if a < 180]   # fillet gap = R (1/sin(a/2) - 1)
        rr = rows[rk]["radii"].setdefault(f"{Rmm:g}", dict(boundary_dev_max_mm=1e3*dmax, corner_gap_mm=gap, freqs={}))
        log(f"  R = {Rmm:g} mm: boundary deviation max {1e3*dmax:.2f} mm, corner gap {min(gap):.2f}..{max(gap):.2f} mm")
        for f in args.freqs:
            cfg = scene_cfgs([f], M=10, src=Rm["src"])[0]; lam = cfg.wavelength; fem = get_fem_room("gal_" + rk, Rm, cfg.k); ctx = Context(sdf_true, geo_true, cfg, fem)
            ub = UP[rk]["freqs"][f"{f:.0f}"]; ub = ub.get("fine+wedge", ub["fine"])
            t0 = time.time()
            try:
                extra = corner_bases_from_sdf(geo, cfg.k, 2) if reen else None
                loops = geo.oriented_loops(0.0); g = auto_discretisation(geo, lam, loops=loops); e0 = g["loops"][0]
                Z, _ = geo.level_set(e0["delta"], 0.5*e0["es"]); col, n = geo.level_set(0.0, 0.5*e0["cs"])
                r = solve_eval(ctx, geo_true, Z, col, n, extra, args.seeds); r["delta_cm"] = e0["delta"]*100; r["true_bvp"] = ub["bvp_refl_dB"]; r["t_s"] = time.time() - t0
                rr["freqs"][f"{f:.0f}"] = r
                log(f"    {f:5.0f} Hz  delta {e0['delta']*100:.1f} cm  B {r['B']}  wedge {r['n_wedge']}  BVP {r['bvp_refl_dB']:6.1f}  (R=0 bound {ub['bvp_refl_dB']:6.1f}, loss {r['bvp_refl_dB']-ub['bvp_refl_dB']:+5.1f} dB)  ({r['t_s']:.0f}s)")
            except Exception as ex:
                log(f"    {f:.0f} Hz FAILED: {ex!r}"); traceback.print_exc()
            JF.write_text(json.dumps(dict(rows=rows, args=vars(args)), indent=1) + "\n")
log("CORNER TOLERANCE DONE")

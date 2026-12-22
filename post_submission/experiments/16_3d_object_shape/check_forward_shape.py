# Forward check: ESM with the true walls, admittances and the TRUE rounded box (radial model "shape" at the true parameters) against the FEM
# truth, for several object samplings; and the same with the object replaced by the best sphere / left out, to show how much the shape matters.
#   python check_forward_shape.py --device cuda --freqs 100,200,300 --h 0.1
import argparse, json, re, time
from pathlib import Path
import numpy as np, torch
import esm3d_shape as M, shape3d as S; E = M.E
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--freqs", default="100,200,300"); ap.add_argument("--h", default="0.1")
ap.add_argument("--shape", default="3.3:2.5:1.4:0.8:0.6:0.5:0.1:20"); ap.add_argument("--dens", default="6:8:0.2")
ap.add_argument("--osamp", default="0.08:0.06:0.25,0.06:0.045:0.25,0.08:0.06:0.35,0.06:0.045:0.35", help="object: source spacing : collocation spacing : frac (comma-separated variants)")
ap.add_argument("--r_nom", type=float, default=0.45, help="nominal radius that fixes the numbers of object points"); ap.add_argument("--out", default="")
args = ap.parse_args(); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; NAME = S.name(args.shape); sp = S.parse(args.shape); rows = []
T = lambda a: torch.tensor(np.asarray(a), dtype=E.RD, device=dev); ns, nc, fd = [float(x) for x in args.dens.split(":")]
true = M.ObjectModel("shape", sp["c"], 0.0, dev, edge_r=sp["r"], deg=sp["deg"])
with torch.no_grad(): true.skel[3:] = T(sp["size"]/2)
r_eq = (3*S.volume(args.shape)/(4*np.pi))**(1/3); sph = M.ObjectModel("sphere", sp["c"], r_eq, dev)
for f in [float(x) for x in args.freqs.split(",")]:
    d = np.load(HERE/f"fem_shape_{NAME}_f{f:.0f}_h{args.h}.npz"); k = complex(d["k"]); lam = E.C0/f; geo = (lam/ns, lam/nc, fd*lam)
    th = T([0, 0, 0, *d["L"]]); bt = T(np.stack([d["beta"].real, d["beta"].imag], 1)); src = T(d["src"][None]); pts = T(np.concatenate([d["ev"], d["mics"]])); ne = len(d["ev"])
    ref = torch.tensor(np.concatenate([d["p_ev"], d["p_mic"]]), dtype=E.CD, device=dev); near = torch.tensor(S.sdf_np(d["ev"], args.shape) < 0.5, device=dev)
    for spec in args.osamp.split(","):
        oss, osc, ofr = [float(x) for x in spec.split(":")]; n_s, n_c, _ = M.EO.obj_counts(args.r_nom, oss, osc, ofr); Us, Uc = M.sphere_dirs(n_s, dev), M.sphere_dirs(n_c, dev)
        for lab, om in (("true shape", true), (f"sphere of equal volume (r {r_eq:.3f} m)", sph), ("object ignored", None)):
            if om is None and spec != args.osamp.split(",")[0]: continue
            t0 = time.time()
            with torch.no_grad(): opts = None if om is None else om.points(Us, Uc, ofr); p, (Z, q, res) = M.bvp_field(th, bt, opts, k, pts, src, geo)
            r = dict(f=f, osamp=spec, model=lab, n_obj=[n_s, n_c], nmse_ev=E.nmse_db(p[:ne], ref[:ne]), nmse_near=E.nmse_db(p[:ne][near], ref[:ne][near]), nmse_mic=E.nmse_db(p[ne:], ref[ne:]), bc_res=res, t=time.time() - t0)
            rows.append(r); print(f"[{f:.0f} Hz, object {spec}, {lab:30s}] {n_s} / {n_c} points: NMSE {r['nmse_ev']:.1f} dB (grid; within 0.5 m of the object {r['nmse_near']:.1f}), {r['nmse_mic']:.1f} dB (mic candidates) | BC residual {res:.1e} | {r['t']:.1f} s", flush=True)
(HERE/(args.out or f"check_forward_shape_{NAME}_h{args.h}_{args.device}.json")).write_text(json.dumps(rows, indent=1) + "\n")

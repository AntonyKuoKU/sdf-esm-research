# Forward check for the all-at-once room: ESM with the TRUE walls, wall feature, object and admittances (boundary condition only)
# against the FEM truth (fem3d_all.py), and the same with the feature / the object / both left out of the model.
#   python check_forward_all.py --device cuda --freqs 100,200 --h 0.1
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import esm3d_all as EA; E, ER, EO = EA.E, EA.ER, EA.EO
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--freqs", default="100,200"); ap.add_argument("--h", default="0.1"); ap.add_argument("--name", default="f0c2.2-1.4W0.7a+30_c3.3-2.5-1.4R0.4")
ap.add_argument("--dens", default="6:8:0.2"); ap.add_argument("--cap", default="0.16:0.12:0.2"); ap.add_argument("--osamp", default="0.08:0.06:0.25"); ap.add_argument("--out", default="")
args = ap.parse_args(); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; rows = []; ns, nc, fd = [float(x) for x in args.dens.split(":")]; CAP = [float(x) for x in args.cap.split(":")]; oss, osc, ofr = [float(x) for x in args.osamp.split(":")]
for f in [float(x) for x in args.freqs.split(",")]:
    d = np.load(HERE/f"fem_all_{args.name}_f{f:.0f}_h{args.h}.npz"); k = complex(d["k"]); lam = E.C0/f; feats = [tuple(float(v) for v in r) for r in d["feats"]]; T = lambda a: torch.tensor(np.asarray(a), dtype=E.RD, device=dev)
    th = T([0, 0, 0, *d["L"]]); bt = T(np.stack([d["beta"].real, d["beta"].imag], 1)); ob = T(d["obj"]); og = EO.obj_counts(float(d["obj"][3]), oss, osc, ofr); src = T(d["src"][None]); pts = T(np.concatenate([d["ev"], d["mics"]]))
    ref = torch.tensor(np.concatenate([d["p_ev"], d["p_mic"]]), dtype=E.CD, device=dev); ne = len(d["ev"]); geo = tuple(min(g, c) for g, c in zip((lam/ns, lam/nc, fd*lam), CAP)); psi = ER.true_features(feats)
    for model, p_, o_ in (("truth", psi, ob), ("feature ignored", None, ob), ("object ignored", psi, None), ("both ignored", None, None)):
        t0 = time.time(); p, (Z, q, res) = EA.bvp_field(th, bt, o_, k, pts, src, geo, psi_fn=p_, og=og if o_ is not None else None)
        r = dict(f=f, model=model, N=len(Z), nmse_ev=E.nmse_db(p[:ne], ref[:ne]), nmse_mic=E.nmse_db(p[ne:], ref[ne:]), bc_res=res, t=time.time() - t0); rows.append(r)
        print(f"[{f:.0f} Hz, {model:16s}] N {r['N']}: NMSE {r['nmse_ev']:.1f} dB (grid), {r['nmse_mic']:.1f} dB (mic candidates) | BC residual {res:.1e} | {r['t']:.1f} s", flush=True)
(HERE/(args.out or f"check_forward_all_h{args.h}_{args.device}.json")).write_text(json.dumps(rows, indent=1) + "\n")

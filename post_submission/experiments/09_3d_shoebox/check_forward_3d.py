# Forward check in 3-D: equivalent source method with the TRUE box and admittances against the FEM truth (fem3d.py), at points the
# method never saw.  Analogue of the 2-D "upper bound" checks (ESM with the exact geometry vs FEM).  For each frequency and sampling
# density: NMSE of the total field on the evaluation grid (>= 0.25 m from the source) and at the 200 microphone candidates.
#   python check_forward_3d.py --device cuda --freqs 100,200,300 --h 0.10
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import esm3d as E
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--freqs", default="100,200,300"); ap.add_argument("--h", default="0.10")
ap.add_argument("--dens", default="6:8:0.20,8:10:0.15,12:15:0.10", help="sources per wavelength : collocation points per wavelength : delta / lambda"); ap.add_argument("--tag", default="")
args = ap.parse_args(); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; rows = []
for f in [float(x) for x in args.freqs.split(",")]:
    d = np.load(HERE/f"fem_box_f{f:.0f}_h{args.h}{args.tag}.npz"); k = complex(d["k"]); lam = E.C0/f
    th = torch.tensor([0, 0, 0, *d["L"]], dtype=E.RD, device=dev); bt = torch.tensor(np.stack([d["beta"].real, d["beta"].imag], 1), dtype=E.RD, device=dev)
    src = torch.tensor(d["src"][None], dtype=E.RD, device=dev); pts = torch.tensor(np.concatenate([d["ev"], d["mics"]]), dtype=E.RD, device=dev)
    ref = torch.tensor(np.concatenate([d["p_ev"], d["p_mic"]]), dtype=E.CD, device=dev); ne = len(d["ev"]); inc = E.G(pts, src, k)[:, 0]
    for spec in args.dens.split(","):
        ns, nc, fd = [float(x) for x in spec.split(":")]; geo = (lam/ns, lam/nc, fd*lam); t0 = time.time()
        try:
            with torch.no_grad(): p, (Z, q) = E.bvp_field(th, bt, k, pts, src, geo)
        except RuntimeError as e: print(f"[{f:.0f} Hz, {spec}] FAILED {str(e)[:120]}", flush=True); continue
        r = dict(f=f, dens=spec, Ns=len(Z), nmse_ev=E.nmse_db(p[:ne], ref[:ne]), nmse_mic=E.nmse_db(p[ne:], ref[ne:]), nmse_ev_refl=E.nmse_db(p[:ne] - inc[:ne], ref[:ne] - inc[:ne]),
                 incident_only=E.nmse_db(inc[:ne], ref[:ne]), q_norm=float(torch.linalg.norm(q)), t=time.time() - t0); rows.append(r)
        print(f"[{f:.0f} Hz, lambda/{ns:.0f} : lambda/{nc:.0f} : {fd} lambda] N_s {r['Ns']}: total field NMSE {r['nmse_ev']:.1f} dB (grid) {r['nmse_mic']:.1f} dB (mic candidates), reflected part {r['nmse_ev_refl']:.1f} dB"
              f" | ignoring the walls {r['incident_only']:.1f} dB | {r['t']:.1f} s", flush=True)
(HERE/f"check_forward_h{args.h}{args.tag}_{args.device}.json").write_text(json.dumps(rows, indent=1) + "\n")

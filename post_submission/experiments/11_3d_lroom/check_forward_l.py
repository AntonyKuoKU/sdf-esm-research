# Forward check for the L-shaped room: ESM with the TRUE geometry and admittances (boundary condition only, no observations) against
# the FEM truth (fem3d_l.py), for several sampling densities and several treatments of the re-entrant edge.
# NMSE of the total field on the evaluation grid, split into points near the edge (< 0.5 m) and the rest, and at the microphone candidates.
#   python check_forward_l.py --device cuda --freqs 100,200,300 --h 0.1
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import esm3d as E, esm3d_l as EL
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--freqs", default="100,200,300"); ap.add_argument("--h", default="0.1")
ap.add_argument("--dens", default="6:8:0.20,8:10:0.15"); ap.add_argument("--edges", default="0;2,0.5;4,0.5;6,0.5", help="edge treatments: n_lines,ratio[,sp_min] separated by ';' (0 = none)")
ap.add_argument("--wedges", default="0;1,1;2,1;2,1.5;2,2;4,1.5", help="edge functions: n_nu,kz_fac separated by ';' (0 = none)")
ap.add_argument("--tag", default=""); ap.add_argument("--out", default="")
args = ap.parse_args(); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; rows = []
EDGES = [None if s.strip() == "0" else tuple(float(x) if i else int(x) for i, x in enumerate(s.split(","))) for s in args.edges.split(";")]
WEDGES = [None if s.strip() == "0" else (int(s.split(",")[0]), float(s.split(",")[1])) for s in args.wedges.split(";")]
for f in [float(x) for x in args.freqs.split(",")]:
    d = np.load(HERE/f"fem_l_f{f:.0f}_h{args.h}{args.tag}.npz"); k = complex(d["k"]); lam = E.C0/f; th_np = d["theta"]
    th = torch.tensor(th_np, dtype=E.RD, device=dev); bt = torch.tensor(np.stack([d["beta"].real, d["beta"].imag], 1), dtype=E.RD, device=dev)
    src = torch.tensor(d["src"][None], dtype=E.RD, device=dev); pts = torch.tensor(np.concatenate([d["ev"], d["mics"]]), dtype=E.RD, device=dev)
    ref = torch.tensor(np.concatenate([d["p_ev"], d["p_mic"]]), dtype=E.CD, device=dev); ne = len(d["ev"]); inc = E.G(pts, src, k)[:, 0]
    near = torch.tensor(np.hypot(d["ev"][:, 0] - th_np[4], d["ev"][:, 1] - th_np[5]) < 0.5, device=dev)
    for spec in args.dens.split(","):
        ns, nc, fd = [float(x) for x in spec.split(":")]; geo = (lam/ns, lam/nc, fd*lam)
        for edge, wedge in [(e, w) for e in EDGES for w in WEDGES]:
            t0 = time.time()
            try:
                with torch.no_grad(): p, (Z, q, res) = EL.bvp_field(th, bt, k, pts, src, geo, edge=edge, wedge=wedge)
            except RuntimeError as e: print(f"[{f:.0f} Hz, {spec}, edge {edge}, wedge {wedge}] FAILED {str(e)[:120]}", flush=True); continue
            pe, re_ = p[:ne], ref[:ne]
            r = dict(f=f, dens=spec, edge=edge, wedge=wedge, N=len(q), nmse_ev=E.nmse_db(pe, re_), nmse_near=E.nmse_db(pe[near], re_[near]), nmse_far=E.nmse_db(pe[~near], re_[~near]), nmse_mic=E.nmse_db(p[ne:], ref[ne:]),
                     incident_only=E.nmse_db(inc[:ne], re_), bc_res=res, q_norm=float(torch.linalg.norm(q)), t=time.time() - t0); rows.append(r)
            print(f"[{f:.0f} Hz, {spec}, edge {edge}, wedge {wedge}] N {r['N']}: NMSE {r['nmse_ev']:.1f} dB (grid; near edge {r['nmse_near']:.1f}, rest {r['nmse_far']:.1f}), {r['nmse_mic']:.1f} dB (mic candidates)"
                  f" | BC residual {res:.1e} | |q| {r['q_norm']:.2g} | ignoring the walls {r['incident_only']:.1f} dB | {r['t']:.1f} s", flush=True)
(HERE/(args.out or f"check_forward_l_h{args.h}{args.tag}_{args.device}.json")).write_text(json.dumps(rows, indent=1) + "\n")

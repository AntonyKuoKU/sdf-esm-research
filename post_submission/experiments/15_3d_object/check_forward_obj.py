# Forward check: equivalent source method with the TRUE box, admittances and object against the FEM truth (fem3d_obj.py), at points the
# method never saw, for several samplings of the object; reference = the same model WITHOUT the object (what ignoring the object costs).
#   python check_forward_obj.py --device cuda --freqs 100,200,300 --h 0.1
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import esm3d_obj as EO; E = EO.E
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--name", default="c3.3-2.5-1.4R0.4"); ap.add_argument("--freqs", default="100,200,300"); ap.add_argument("--h", default="0.1")
ap.add_argument("--dens", default="6:8:0.2", help="walls: sources per wavelength : collocation points per wavelength : delta / lambda")
ap.add_argument("--obj", default="0.10:0.08:0.25,0.08:0.06:0.25,0.06:0.045:0.25,0.08:0.06:0.4,0.08:0.06:0.15", help="object: source spacing [m] : collocation spacing [m] : offset / radius (several, comma separated)")
ap.add_argument("--tag", default=""); args = ap.parse_args(); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; rows = []; ns, nc, fd = [float(x) for x in args.dens.split(":")]
for f in [float(x) for x in args.freqs.split(",")]:
    d = np.load(HERE/f"fem_obj_{args.name}_f{f:.0f}_h{args.h}{args.tag}.npz"); k = complex(d["k"]); lam = E.C0/f; geo = (lam/ns, lam/nc, fd*lam)
    th = torch.tensor([0, 0, 0, *d["L"]], dtype=E.RD, device=dev); bt = torch.tensor(np.stack([d["beta"].real, d["beta"].imag], 1), dtype=E.RD, device=dev); ob = torch.tensor(d["obj"], dtype=E.RD, device=dev)
    src = torch.tensor(d["src"][None], dtype=E.RD, device=dev); pts = torch.tensor(np.concatenate([d["ev"], d["mics"]]), dtype=E.RD, device=dev)
    ref = torch.tensor(np.concatenate([d["p_ev"], d["p_mic"]]), dtype=E.CD, device=dev); ne = len(d["ev"]); near = torch.linalg.norm(pts[:ne] - ob[:3], dim=1) < float(ob[3]) + 0.5
    with torch.no_grad(): p0, (Z0, _, r0) = EO.bvp_field(th, bt, None, k, pts, src, geo)
    print(f"[{f:.0f} Hz] object ignored: N_s {len(Z0)}, NMSE {E.nmse_db(p0[:ne], ref[:ne]):.1f} dB (grid), {E.nmse_db(p0[ne:], ref[ne:]):.1f} dB (mic candidates), {E.nmse_db(p0[:ne][near], ref[:ne][near]):.1f} dB (within 0.5 m of the object)", flush=True)
    rows.append(dict(f=f, obj="none", Ns=len(Z0), nmse_ev=E.nmse_db(p0[:ne], ref[:ne]), nmse_mic=E.nmse_db(p0[ne:], ref[ne:])))
    for spec in args.obj.split(","):
        ss, sc, fr = [float(x) for x in spec.split(":")]; og = EO.obj_counts(float(ob[3]), ss, sc, fr); t0 = time.time()
        with torch.no_grad(): p, (Z, q, r) = EO.bvp_field(th, bt, ob, k, pts, src, geo, og=og)
        row = dict(f=f, obj=spec, n_obj=og[:2], Ns=len(Z), nmse_ev=E.nmse_db(p[:ne], ref[:ne]), nmse_mic=E.nmse_db(p[ne:], ref[ne:]), nmse_near=E.nmse_db(p[:ne][near], ref[:ne][near]), bc_res=r, q_norm=float(torch.linalg.norm(q)), t=time.time() - t0); rows.append(row)
        print(f"[{f:.0f} Hz] object {spec} ({og[0]} sources, {og[1]} points): N_s {row['Ns']}, NMSE {row['nmse_ev']:.1f} dB (grid), {row['nmse_mic']:.1f} dB (mic candidates), {row['nmse_near']:.1f} dB (near the object), BC residual {r:.1e}, {row['t']:.1f} s", flush=True)
(HERE/f"check_forward_obj_{args.name}_h{args.h}{args.tag}_{args.device}.json").write_text(json.dumps(rows, indent=1) + "\n")

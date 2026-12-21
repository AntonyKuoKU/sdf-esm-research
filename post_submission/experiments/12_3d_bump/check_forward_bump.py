# Forward check for the box with wall features: ESM with the TRUE walls, features and admittances (boundary condition only) against the
# FEM truth (fem3d_bump.py), and the same with the features ignored (flat walls) to show how much the feature changes the field.
#   python check_forward_bump.py --device cuda --freqs 100,200,300 --h 0.1
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import sys as _sys; from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent, _Path(__file__).resolve().parent.parent/"09_3d_shoebox"):
    if (_p/"esm3d.py").exists(): _sys.path.insert(0, str(_p)); break
import esm3d as E, esm3d_res as ER
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--freqs", default="100,200,300"); ap.add_argument("--h", default="0.1")
ap.add_argument("--name", default="f2c2.6-1.4W0.5a+20"); ap.add_argument("--dens", default="6:8:0.20,8:10:0.15,12:15:0.10"); ap.add_argument("--out", default="")
ap.add_argument("--cap", default="", help="upper bounds in metres, sp_s:sp_c:delta[,sp_s:sp_c:delta...]: the sampling is min(wavelength rule, bound); one row per bound")
ap.add_argument("--src_follow", type=int, default=0, help="1: equivalent sources move outward with a dent (esm3d_res.SRC_FOLLOW)")
args = ap.parse_args(); ER.SRC_FOLLOW = bool(args.src_follow); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; rows = []
for f in [float(x) for x in args.freqs.split(",")]:
    d = np.load(HERE/f"fem_bump_{args.name}_f{f:.0f}_h{args.h}.npz"); k = complex(d["k"]); lam = E.C0/f; feats = [tuple(r) for r in d["feats"]]
    th = torch.tensor([0, 0, 0, *d["L"]], dtype=E.RD, device=dev); bt = torch.tensor(np.stack([d["beta"].real, d["beta"].imag], 1), dtype=E.RD, device=dev)
    src = torch.tensor(d["src"][None], dtype=E.RD, device=dev); pts = torch.tensor(np.concatenate([d["ev"], d["mics"]]), dtype=E.RD, device=dev)
    ref = torch.tensor(np.concatenate([d["p_ev"], d["p_mic"]]), dtype=E.CD, device=dev); ne = len(d["ev"]); inc = E.G(pts, src, k)[:, 0]
    near = torch.zeros(ne, dtype=torch.bool, device=dev)
    for fc, c1, c2, W, a in feats:
        ax = int(fc)//2; i, j = [q for q in range(3) if q != ax]; s = d["ev"][:, ax] if int(fc) % 2 == 0 else d["L"][ax] - d["ev"][:, ax]
        near |= torch.tensor((np.hypot(d["ev"][:, i] - c1, d["ev"][:, j] - c2) < W + 0.3) & (s < abs(a) + 0.5), device=dev)
    for spec in args.dens.split(","):
      for cap in (args.cap.split(",") if args.cap else [""]):
        ns, nc, fd = [float(x) for x in spec.split(":")]; geo = (lam/ns, lam/nc, fd*lam)
        lab = spec
        if cap: geo = tuple(min(g, float(c)) for g, c in zip(geo, cap.split(":"))); lab = spec + " cap " + cap
        for model, psi in (("true features", ER.true_features(feats)), ("features ignored", None)):
            t0 = time.time()
            try: p, (Z, q, res) = ER.bvp_field(th, bt, k, pts, src, geo, psi_fn=psi)
            except RuntimeError as e: print(f"[{f:.0f} Hz, {lab}, {model}] FAILED {str(e)[:120]}", flush=True); continue
            pe, re_ = p[:ne], ref[:ne]
            r = dict(f=f, dens=lab, geo=list(geo), model=model, N=len(Z), nmse_ev=E.nmse_db(pe, re_), nmse_near=E.nmse_db(pe[near], re_[near]), nmse_far=E.nmse_db(pe[~near], re_[~near]), nmse_mic=E.nmse_db(p[ne:], ref[ne:]),
                     incident_only=E.nmse_db(inc[:ne], re_), bc_res=res, q_norm=float(torch.linalg.norm(q)), t=time.time() - t0); rows.append(r)
            print(f"[{f:.0f} Hz, {lab}, {model:16s}] N {r['N']}: NMSE {r['nmse_ev']:.1f} dB (grid; near the feature {r['nmse_near']:.1f}, rest {r['nmse_far']:.1f}), {r['nmse_mic']:.1f} dB (mic candidates)"
                  f" | BC residual {res:.1e} | |q| {r['q_norm']:.2g} | {r['t']:.1f} s", flush=True)
(HERE/(args.out or f"check_forward_bump_{args.name}_h{args.h}_{args.device}.json")).write_text(json.dumps(rows, indent=1) + "\n")

# 3-D version of 5-4 (d)(e): identify a shoebox room whose walls carry smooth features (bumps / dents) that the model is not told about.
# Model: box (six wall coordinates) + per-face admittance + NEURAL RESIDUAL psi on all six faces (esm3d_res.ResidualMLP3, gated to zero
# near the edges of the faces), wall surface = face - psi n.  Objective: staged low-frequency marginal likelihood + pointwise Gaussian
# prior on psi; Adam with warm-up, trust region on psi per step (StepCap).  Same recipe as the 2-D runner 5-4e/run_ident_feat_nn.py.
# Truth: FEM (fem3d_bump.py).  Told: the room is roughly a box aligned with the axes, the source position.
# Not told: wall positions (start +-5..10 cm), admittances (start 0.03), whether / where / how large the features are, source strength.
# --model rect: the same without the residual (control).
#   python run_ident_bump3d.py --device cuda --M 10 --seed 0
import argparse, json, math, re, time
from pathlib import Path
import numpy as np, torch
import sys as _sys; from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent, _Path(__file__).resolve().parent.parent/"09_3d_shoebox"):
    if (_p/"esm3d.py").exists(): _sys.path.insert(0, str(_p)); break
import esm3d as E, esm3d_res as ER
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--name", default="f2c2.6-1.4W0.5a+20"); ap.add_argument("--M", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stages", default="100,200;100,200;300;500"); ap.add_argument("--iters_per", type=int, default=100); ap.add_argument("--w_from_stage", type=int, default=1, help="first stage in which the residual is optimised")
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_w", type=float, default=0.02); ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--pe", type=int, default=6); ap.add_argument("--width", type=int, default=64); ap.add_argument("--depth", type=int, default=3); ap.add_argument("--s_out", type=float, default=0.10)
ap.add_argument("--out", default="linear", choices=["linear", "dsig"]); ap.add_argument("--a_max", type=float, default=0.40); ap.add_argument("--a_min", type=float, default=0.20)
ap.add_argument("--r0", type=float, default=0.30); ap.add_argument("--r_in", type=float, default=0.10); ap.add_argument("--prior_w", type=float, default=0.10); ap.add_argument("--prior_n", type=float, default=108.0, help="effective number of prior points")
ap.add_argument("--prior_l1", type=float, default=0.0, help="scale b [m] of a Laplace (sparsity) prior sum |psi| / b on the face points: most of the wall is flat, features are isolated; 0 = off")
ap.add_argument("--prior_grad", type=float, default=0.0, help="std of a Gaussian prior on the in-plane slope of psi (smoothness); 0 = off")
ap.add_argument("--spacing", type=float, default=0.15, help="spacing of the face points for the prior, the trust region and the surface error (m)"); ap.add_argument("--psi_cap", type=float, default=0.005)
ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--dens", default="6:8:0.2"); ap.add_argument("--margin", type=float, default=0.5)
ap.add_argument("--cap", default="0.16:0.12:0.2", help="upper bounds [m] of source spacing : collocation spacing : delta.  The sources must stay closer to the wall than the scale of the features, whatever the wavelength (check_forward_bump.py)")
ap.add_argument("--w_bc", type=float, default=1.0, help="weight of the boundary-condition rows in the marginal likelihood (see 09_3d_shoebox/README.md, addendum of 12/20)")
ap.add_argument("--src_follow", type=int, default=0, help="1: equivalent sources move outward with a dent (esm3d_res.SRC_FOLLOW)")
ap.add_argument("--model", default="res", choices=["res", "rect"]); ap.add_argument("--h", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--gradcheck", type=int, default=0)
args = ap.parse_args(); ER.SRC_FOLLOW = bool(args.src_follow); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; t0 = time.time()
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]; FREQS = sorted({f for s in STAGES for f in s}); ns, nc, fd = [float(x) for x in args.dens.split(":")]
CAP = [float(x) for x in args.cap.split(":")]
def log(s): print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
def fem_file(f):
    if args.h: return HERE/f"fem_bump_{args.name}_f{f:.0f}_h{args.h}.npz"
    return min([q for q in HERE.glob(f"fem_bump_{args.name}_f{f:.0f}_h*.npz") if re.fullmatch(r".*_h[\d.]+", q.stem)], key=lambda q: float(q.stem.split("_h")[-1]))
FF = {f: fem_file(f) for f in FREQS}; D = {f: np.load(FF[f]) for f in FREQS}; d0 = D[FREQS[0]]; FEATS = [tuple(float(v) for v in r) for r in d0["feats"]]
TH_TRUE = np.array([0, 0, 0, *d0["L"]], float); B_TRUE = np.stack([d0["beta"].real, d0["beta"].imag], 1); src = torch.tensor(d0["src"][None], dtype=E.RD, device=dev)
rng = np.random.default_rng(1000*args.seed + args.M); idx = rng.choice(len(d0["mics"]), args.M, replace=False); mics = torch.tensor(d0["mics"][idx], dtype=E.RD, device=dev)
ev_np = d0["ev"]; ev = torch.tensor(ev_np, dtype=E.RD, device=dev); inner = torch.tensor(np.minimum(ev_np, d0["L"] - ev_np).min(1) >= args.margin - 1e-9, device=dev); K, GEO, Y, PEV = {}, {}, {}, {}
for f in FREQS:
    d = D[f]; K[f] = complex(d["k"]); lam = E.C0/f; GEO[f] = tuple(min(g, c) for g, c in zip((lam/ns, lam/nc, fd*lam), CAP)); p = d["p_mic"][idx]; s = np.sqrt(np.mean(np.abs(p)**2))*10**(-args.snr/20)
    Y[f] = torch.tensor(p + s/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M)), dtype=E.CD, device=dev); PEV[f] = torch.tensor(d["p_ev"], dtype=E.CD, device=dev)
th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 6)*rng.uniform(0.5, 1.0, 6); b0 = np.tile([0.03, 0.0], (6, 1))
theta = torch.tensor(th0, dtype=E.RD, device=dev, requires_grad=True); betas = torch.tensor(b0, dtype=E.RD, device=dev, requires_grad=True)
net = ER.ResidualMLP3(pe=args.pe, width=args.width, depth=args.depth, s_out=args.s_out, seed=args.seed, out=args.out, a_max=args.a_max, a_min=args.a_min, device=dev) if args.model == "res" else None
PSI = net.psi_fn() if net else None; GATE = (args.r_in, args.r0); th_t = torch.tensor(TH_TRUE, dtype=E.RD, device=dev); b_t = torch.tensor(B_TRUE, dtype=E.RD, device=dev); PSI_TRUE = ER.true_features(FEATS)
log(f"device {args.device}, features {args.name}, model {args.model}" + (f" (pe {args.pe}, {args.width} x {args.depth}, {net.n_params()} weights, out {args.out}, gate {GATE}, prior std {args.prior_w} m / L1 scale {args.prior_l1} m / slope std {args.prior_grad}, step cap {1e3*args.psi_cap:.0f} mm)" if net else "")
    + f", M {args.M}, seed {args.seed}, stages {STAGES}, sampling {args.dens} capped at {args.cap} m, FEM {[q.stem.split('_h')[-1] for q in FF.values()]}, start wall errors [mm] {np.round(1e3*(th0 - TH_TRUE), 0)}")

def objective(freqs):
    parts = []
    for f in freqs:
        A_obs, A_bc, _ = ER.blocks(theta, betas, K[f], mics, src, *GEO[f], psi_fn=PSI, gate_r=GATE); parts.append(E.nll_low_parts(A_obs, A_bc, Y[f], abs(K[f]), w_bc=args.w_bc))
    return E.nll_low(parts)
def psi_ref(th=None):
    """gated residual on the reference grid of the faces (prior, trust region); -> heights, base points, face index"""
    th = theta if th is None else th; P, n, fid = E.face_points(th, args.spacing); return PSI(P, fid, th)*ER.gate(ER.edge_distance(P, fid, th), *GATE), P, fid
def surface_error():
    """error of the wall SURFACE measured along the face normals on a fixed world grid of each true face: estimated surface (wall coordinate
    + residual) minus true surface (true feature); -> per-face rms / max [mm], rms on the feature footprint, estimated peak"""
    with torch.no_grad():
        P, n, fid = E.face_points(th_t, 0.05); h_true = PSI_TRUE(P, fid, th_t); th = theta.detach(); ax = torch.div(fid, 2, rounding_mode="floor"); side = fid % 2
        # estimated inward position of the wall at the same in-plane coordinates: wall offset (inward) + residual
        wall_in = torch.where(side == 0, th[ax] - th_t[ax], th_t[ax + 3] - th[ax + 3])
        if net:
            Pe = P.clone(); Pe[torch.arange(len(P)), ax] = torch.where(side == 0, th[ax], th[ax + 3]); h_est = PSI(Pe, fid, th)*ER.gate(ER.edge_distance(Pe, fid, th), *GATE)
        else: h_est = torch.zeros_like(h_true)
        e = wall_in + h_est - h_true; foot = h_true.abs() > 1e-4; each = []
        for f_, c1, c2, W, a in FEATS:                           # every true feature separately: rms on its footprint, estimated extreme with the sign of the truth
            i, j = [q for q in range(3) if q != int(f_)//2]; m = (fid == int(f_)) & (ER.bump_profile(torch.sqrt((P[:, i] - c1)**2 + (P[:, j] - c2)**2 + 1e-30), W, 1.0) > 1e-4/abs(a)); v = (wall_in + h_est)[m]
            each.append(dict(face=int(f_), a_true_mm=1e3*a, rms_mm=float(1e3*e[m].pow(2).mean().sqrt()), peak_est_mm=float(1e3*(v.max() if a > 0 else v.min()))))
        out = dict(feat_each=each, surf_rms_mm=float(1e3*e.pow(2).mean().sqrt()), surf_max_mm=float(1e3*e.abs().max()),
            surf_rms_face_mm=[float(1e3*e[fid == j].pow(2).mean().sqrt()) for j in range(6)], feat_rms_mm=float(1e3*e[foot].pow(2).mean().sqrt()) if foot.any() else 0.0,
            feat_peak_true_mm=float(1e3*h_true[foot].abs().max()) if foot.any() else 0.0, feat_peak_est_mm=float(1e3*(wall_in + h_est)[foot].max()) if foot.any() else 0.0, psi_max_mm=float(1e3*h_est.max()), psi_min_mm=float(1e3*h_est.min()))
    return out
def peaks(s): return ", ".join(f"face {q['face']} {q['peak_est_mm']:+.0f} / {q['a_true_mm']:+.0f} mm (rms {q['rms_mm']:.1f})" for q in s["feat_each"])
def summ():
    th = theta.detach().cpu().numpy(); be = betas.detach().cpu().numpy()
    return dict(theta=th.tolist(), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(),
                beta_err=float(np.max(np.hypot(*(be - B_TRUE).T))), **surface_error())
def recon(th, be, psi, gate_r):
    out = dict(inner=[], all=[], w=[])
    for f in FREQS:
        A_obs, A_bc, (Z, _, _) = ER.blocks(th, be, K[f], mics, src, *GEO[f], psi_fn=psi, gate_r=gate_r, create_graph=False)
        with torch.no_grad(): p, w = ER.fit_loo(A_obs.detach(), A_bc.detach(), Y[f], K[f], torch.cat([E.G(ev, Z, K[f]), E.G(ev, src, K[f])], 1))
        out["inner"].append(E.nmse_db(p[inner], PEV[f][inner])); out["all"].append(E.nmse_db(p, PEV[f])); out["w"].append(w)
    return out

if args.gradcheck == 2:                                         # objective at the truth (true walls, admittances, features) and at the true box without the feature
    with torch.no_grad():
        for fr in ([STAGES[0]] + ([FREQS] if len(STAGES) > 1 else [])):
            def Jof(th, be, psi, gr):
                parts = []
                for f in fr:
                    A_obs, A_bc, _ = ER.blocks(th, be, K[f], mics, src, *GEO[f], psi_fn=psi, gate_r=gr, create_graph=False); parts.append(E.nll_low_parts(A_obs, A_bc, Y[f], abs(K[f]), w_bc=args.w_bc))
                return float(E.nll_low(parts))
            log(f"objective on {fr}: truth {Jof(th_t, b_t, PSI_TRUE, None):.2f} | true box and beta, feature ignored {Jof(th_t, b_t, None, None):.2f} | start {Jof(theta, betas, None, None):.2f}")
    raise SystemExit
if args.gradcheck:
    with torch.no_grad():
        if net: net.params[-2].normal_(0, 0.3, generator=torch.Generator(device=dev).manual_seed(1))       # a non-zero residual, otherwise the weight gradients are trivial
    J = objective(STAGES[0]); J.backward(); h = 1e-4; cases = [("theta[1]", theta, (1,)), ("theta[3]", theta, (3,)), ("Re beta[2]", betas, (2, 0))] + ([("W_last[0, 5]", net.params[-2], (0, 5)), ("W_first[3, 1]", net.params[0], (3, 1))] if net else [])
    for name, P, ij in cases:
        with torch.no_grad():
            v = float(P[ij]); P[ij] = v + h; Jp = float(objective(STAGES[0])); P[ij] = v - h; Jm = float(objective(STAGES[0])); P[ij] = v
        log(f"gradcheck {name}: autograd {float(P.grad[ij]):+.6e}, FD {(Jp - Jm)/(2*h):+.6e}, ratio {float(P.grad[ij])/((Jp - Jm)/(2*h)):.5f}")
    raise SystemExit
used, hist, stage_out = [], [], []
for si, band in enumerate(STAGES):
    used = sorted(set(used) | set(band)); opt_w = net is not None and si >= args.w_from_stage
    groups = [dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b)] + ([dict(params=net.params, lr=args.lr_w)] if opt_w else [])
    opt = torch.optim.Adam(groups); sched = torch.optim.lr_scheduler.LambdaLR(opt, ER.warm_step_lambda(args.warmup, args.iters_per//3, 0.3)); cap = ER.StepCap(net, args.psi_cap) if (opt_w and args.psi_cap > 0) else None
    for it in range(args.iters_per):
        opt.zero_grad(); J = objective(used)
        if opt_w and (args.prior_w > 0 or args.prior_l1 > 0 or args.prior_grad > 0):
            pr, Pp, _ = psi_ref(); c = args.prior_n/len(pr)
            if args.prior_w > 0: J = J + c*(pr**2).sum()/(2*args.prior_w**2)
            if args.prior_l1 > 0: J = J + c*torch.sqrt(pr**2 + 1e-8).sum()/args.prior_l1
            if args.prior_grad > 0: gp, = torch.autograd.grad(pr.sum(), Pp, create_graph=True); J = J + c*(gp**2).sum()/(2*args.prior_grad**2)
        J.backward(); allp = [theta, betas] + (net.params if opt_w else [])
        if not (torch.isfinite(J) and all(torch.isfinite(p.grad).all() for p in allp)): log(f"stage {si} it {it}: non-finite objective / gradient, step skipped"); continue
        if cap: th_ref = theta.detach().clone(); cap.before(lambda: psi_ref(th_ref)[0])
        opt.step(); sched.step()
        with torch.no_grad(): betas[:, 0].clamp_(min=0.0)
        if cap: cap.after()
        s = summ(); hist.append(dict(stage=si, it=it, J=float(J.detach()), wall_rms_mm=s["wall_rms_mm"], beta_err=s["beta_err"], surf_rms_mm=s["surf_rms_mm"], feat_rms_mm=s["feat_rms_mm"], feat_peak_est_mm=s["feat_peak_est_mm"]))
        if it % 20 == 0 or it == args.iters_per - 1:
            log(f"stage {si} {used} it {it:3d} obj {float(J.detach()):9.3f} | walls err mm {np.round(s['wall_err_mm'], 1)} | beta {s['beta_err']:.3f} | surface rms {s['surf_rms_mm']:.1f} mm, feature rms {s['feat_rms_mm']:.1f}, "
                f"peak {peaks(s)}, psi in [{s['psi_min_mm']:.0f}, {s['psi_max_mm']:.0f}] mm" + (f", capped {cap.n_capped}/{cap.n}" if cap else ""))
    stage_out.append(dict(freqs=used, **summ()))
rec = dict(est=recon(theta.detach(), betas.detach(), PSI, GATE), start=recon(torch.tensor(th0, dtype=E.RD, device=dev), torch.tensor(b0, dtype=E.RD, device=dev), None, None),
           true=recon(th_t, b_t, PSI_TRUE, None), true_box_only=recon(th_t, b_t, None, None))
s = summ(); log(f"FINAL walls rms {s['wall_rms_mm']:.1f} mm (start {1e3*np.sqrt(np.mean((th0 - TH_TRUE)**2)):.0f}), walls err mm {np.round(s['wall_err_mm'], 1)}, max |beta err| {s['beta_err']:.3f}, surface rms {s['surf_rms_mm']:.1f} mm (max {s['surf_max_mm']:.0f}), "
               f"feature rms {s['feat_rms_mm']:.1f} mm, peak {peaks(s)} | recon NMSE dB at {FREQS}: est {np.round(rec['est']['inner'], 1)} start {np.round(rec['start']['inner'], 1)} "
               f"true {np.round(rec['true']['inner'], 1)} true box without feature {np.round(rec['true_box_only']['inner'], 1)}")
# estimated and true surface of every face on a grid, for the figures
with torch.no_grad():
    P, n, fid = E.face_points(th_t, 0.05); h_true = PSI_TRUE(P, fid, th_t); th = theta.detach(); ax = torch.div(fid, 2, rounding_mode="floor"); side = fid % 2; wall_in = torch.where(side == 0, th[ax] - th_t[ax], th_t[ax + 3] - th[ax + 3])
    if net: Pe = P.clone(); Pe[torch.arange(len(P)), ax] = torch.where(side == 0, th[ax], th[ax + 3]); h_est = PSI(Pe, fid, th)*ER.gate(ER.edge_distance(Pe, fid, th), *GATE)
    else: h_est = torch.zeros_like(h_true)
stem = f"ident_bump3d_{args.name}_{args.model}_M{args.M}_s{args.seed}{args.tag}"
np.savez_compressed(HERE/f"{stem}_surface.npz", P=P.cpu().numpy().astype(np.float32), fid=fid.cpu().numpy().astype(np.int8), h_true=h_true.cpu().numpy().astype(np.float32), h_est=(wall_in + h_est).cpu().numpy().astype(np.float32))
(HERE/f"{stem}.json").write_text(json.dumps(dict(args=vars(args), feats=FEATS, theta0=th0.tolist(), theta_true=TH_TRUE.tolist(), beta_true=B_TRUE.tolist(), mics=d0["mics"][idx].tolist(), **s, stages=stage_out, hist=hist,
                                                recon_dB=rec, freqs=FREQS, t_s=time.time() - t0), indent=1) + "\n")
log(f"IDENT BUMP3D DONE -> {stem}.json")

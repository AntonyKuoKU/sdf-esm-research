# All at once in 3-D: identify a shoebox room whose wall carries a smooth feature AND that contains a rigid spherical object.
# Model (--model full): box (six wall coordinates) + per-face complex admittance + NEURAL RESIDUAL on all six faces (12_3d_bump) +
# centre and radius of one sphere (15_3d_object).  Objective: staged low-frequency marginal likelihood (boundary weight 10) + priors on the
# residual; Adam, trust region on the residual per step.  Recipe = the two earlier experiments put together, nothing new is tuned.
# Truth: FEM (fem3d_all.py).  Told: the room is roughly a box aligned with the axes, the source position, that there is ONE spherical
# object and roughly where and how large it is (start: centre off by --obj_start, radius off by --rad_err).
# Not told: wall positions (start +-5..10 cm), admittances (start 0.03), whether / where / how large the wall features are, the exact
# centre and radius of the object, the source strength.
# Controls: --model noobj (residual, object left out of the model), nores (box + object, no residual), box (neither).
#   python run_ident_all3d.py --device cuda --M 40 --seed 0
import argparse, json, re, time
from pathlib import Path
import numpy as np, torch
import esm3d_all as EA; E, ER, EO = EA.E, EA.ER, EA.EO
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--name", default="f0c2.2-1.4W0.7a+30_c3.3-2.5-1.4R0.4"); ap.add_argument("--M", type=int, default=40); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model", default="full", choices=["full", "noobj", "nores", "box"]); ap.add_argument("--stages", default="100,200;100,200;300;500"); ap.add_argument("--iters_per", type=int, default=100)
ap.add_argument("--w_from_stage", type=int, default=1, help="first stage in which the residual is optimised (before: walls, admittances, object)")
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_o", type=float, default=0.01); ap.add_argument("--lr_w", type=float, default=0.02); ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--pe", type=int, default=4); ap.add_argument("--width", type=int, default=64); ap.add_argument("--depth", type=int, default=3); ap.add_argument("--s_out", type=float, default=0.10)
ap.add_argument("--out", default="dsig", choices=["linear", "dsig"]); ap.add_argument("--a_max", type=float, default=0.40); ap.add_argument("--a_min", type=float, default=0.20)
ap.add_argument("--r0", type=float, default=0.30); ap.add_argument("--r_in", type=float, default=0.10); ap.add_argument("--prior_w", type=float, default=0.10); ap.add_argument("--prior_n", type=float, default=108.0); ap.add_argument("--prior_l1", type=float, default=0.02)
ap.add_argument("--spacing", type=float, default=0.15); ap.add_argument("--psi_cap", type=float, default=0.005); ap.add_argument("--src_follow", type=int, default=0)
ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--obj_start", type=float, default=0.20); ap.add_argument("--rad_err", type=float, default=0.05)
ap.add_argument("--dens", default="6:8:0.2"); ap.add_argument("--cap", default="0.16:0.12:0.2", help="upper bounds [m] of source spacing : collocation spacing : delta on the walls (12_3d_bump)")
ap.add_argument("--osamp", default="0.08:0.06:0.25", help="object: source spacing [m] : collocation spacing [m] : offset / radius (15_3d_object)"); ap.add_argument("--margin", type=float, default=0.5)
ap.add_argument("--w_bc", type=float, default=10.0); ap.add_argument("--h", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--gradcheck", type=int, default=0)
args = ap.parse_args(); ER.SRC_FOLLOW = bool(args.src_follow); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; t0 = time.time()
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]; FREQS = sorted({f for s in STAGES for f in s}); ns, nc, fd = [float(x) for x in args.dens.split(":")]
CAP = [float(x) for x in args.cap.split(":")]; oss, osc, ofr = [float(x) for x in args.osamp.split(":")]; USE_RES = args.model in ("full", "noobj"); USE_OBJ = args.model in ("full", "nores")
def log(s): print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
def fem_file(f):
    if args.h: return HERE/f"fem_all_{args.name}_f{f:.0f}_h{args.h}.npz"
    return min([q for q in HERE.glob(f"fem_all_{args.name}_f{f:.0f}_h*.npz") if re.fullmatch(r".*_h[\d.]+", q.stem)], key=lambda q: float(q.stem.split("_h")[-1]))
FF = {f: fem_file(f) for f in FREQS}; D = {f: np.load(FF[f]) for f in FREQS}; d0 = D[FREQS[0]]; FEATS = [tuple(float(v) for v in r) for r in d0["feats"]]; T = lambda a: torch.tensor(np.asarray(a), dtype=E.RD, device=dev)
TH_TRUE = np.array([0, 0, 0, *d0["L"]], float); B_TRUE = np.stack([d0["beta"].real, d0["beta"].imag], 1); O_TRUE = np.array(d0["obj"], float); src = T(d0["src"][None])
rng = np.random.default_rng(1000*args.seed + args.M); idx = rng.choice(len(d0["mics"]), args.M, replace=False); mics = T(d0["mics"][idx]); ev_np = d0["ev"]; ev = T(ev_np)
inner = torch.tensor(np.minimum(ev_np, d0["L"] - ev_np).min(1) >= args.margin - 1e-9, device=dev); near = torch.tensor(np.linalg.norm(ev_np - O_TRUE[:3], axis=1) < O_TRUE[3] + 0.5, device=dev); K, GEO, Y, PEV = {}, {}, {}, {}
for f in FREQS:
    d = D[f]; K[f] = complex(d["k"]); lam = E.C0/f; GEO[f] = tuple(min(g, c) for g, c in zip((lam/ns, lam/nc, fd*lam), CAP)); p = d["p_mic"][idx]; s = np.sqrt(np.mean(np.abs(p)**2))*10**(-args.snr/20)
    Y[f] = torch.tensor(p + s/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M)), dtype=E.CD, device=dev); PEV[f] = torch.tensor(d["p_ev"], dtype=E.CD, device=dev)
th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 6)*rng.uniform(0.5, 1.0, 6); b0 = np.tile([0.03, 0.0], (6, 1))
u = rng.standard_normal(3); o0 = np.concatenate([O_TRUE[:3] + args.obj_start*u/np.linalg.norm(u), [O_TRUE[3] + args.rad_err*rng.choice([-1, 1])]])
theta = T(th0).requires_grad_(True); betas = T(b0).requires_grad_(True); obj = T(o0).requires_grad_(True) if USE_OBJ else None; OG = EO.obj_counts(float(o0[3]), oss, osc, ofr)
net = ER.ResidualMLP3(pe=args.pe, width=args.width, depth=args.depth, s_out=args.s_out, seed=args.seed, out=args.out, a_max=args.a_max, a_min=args.a_min, device=dev) if USE_RES else None
PSI = net.psi_fn() if net else None; GATE = (args.r_in, args.r0); th_t, b_t, o_t = T(TH_TRUE), T(B_TRUE), T(O_TRUE); OG_T = EO.obj_counts(float(O_TRUE[3]), oss, osc, ofr); PSI_TRUE = ER.true_features(FEATS)
log(f"device {args.device}, room {args.name}, model {args.model}" + (f" (residual pe {args.pe}, {args.width} x {args.depth}, {net.n_params()} weights, out {args.out} -{args.a_min}..+{args.a_max} m, gate {GATE}, prior std {args.prior_w} m / L1 scale {args.prior_l1} m, step cap {1e3*args.psi_cap:.0f} mm)" if net else "")
    + f", boundary weight {args.w_bc:g}, M {args.M}, seed {args.seed}, stages {STAGES}, walls {args.dens} capped at {args.cap} m, object {args.osamp} ({OG[0]} sources, {OG[1]} points), FEM {[q.stem.split('_h')[-1] for q in FF.values()]}, "
    f"start wall errors [mm] {np.round(1e3*(th0 - TH_TRUE), 0)}, object centre {np.round(1e3*(o0[:3] - O_TRUE[:3]), 0)}, radius {1e3*(o0[3] - O_TRUE[3]):+.0f}")

def nll(freqs, th, be, ob, og, psi, gate_r, graph=True):
    parts = []
    for f in freqs:
        A_obs, A_bc, _ = EA.blocks(th, be, ob, K[f], mics, src, *GEO[f], psi_fn=psi, gate_r=gate_r, og=og, create_graph=graph); parts.append(E.nll_low_parts(A_obs, A_bc, Y[f], abs(K[f]), w_bc=args.w_bc))
    return E.nll_low(parts)
def objective(freqs): return nll(freqs, theta, betas, obj, OG if USE_OBJ else None, PSI, GATE)
def psi_ref(th=None):
    th = theta if th is None else th; P, n, fid = E.face_points(th, args.spacing); return PSI(P, fid, th)*ER.gate(ER.edge_distance(P, fid, th), *GATE), P, fid
def surface():
    """estimated and true wall surface (inward position along the face normal) on a fixed world grid of each true face -> P, fid, h_true, h_est"""
    with torch.no_grad():
        P, n, fid = E.face_points(th_t, 0.05); h_true = PSI_TRUE(P, fid, th_t); th = theta.detach(); ax = torch.div(fid, 2, rounding_mode="floor"); side = fid % 2
        wall_in = torch.where(side == 0, th[ax] - th_t[ax], th_t[ax + 3] - th[ax + 3])
        if net: Pe = P.clone(); Pe[torch.arange(len(P)), ax] = torch.where(side == 0, th[ax], th[ax + 3]); h_est = PSI(Pe, fid, th)*ER.gate(ER.edge_distance(Pe, fid, th), *GATE)
        else: h_est = torch.zeros_like(h_true)
    return P, fid, h_true, wall_in + h_est, h_est
def surface_error():
    P, fid, h_true, h_all, h_est = surface(); e = h_all - h_true; foot = h_true.abs() > 1e-4; each = []
    for f_, c1, c2, W, a in FEATS:
        i, j = [q for q in range(3) if q != int(f_)//2]; m = (fid == int(f_)) & (ER.bump_profile(torch.sqrt((P[:, i] - c1)**2 + (P[:, j] - c2)**2 + 1e-30), W, 1.0) > 1e-4/abs(a)); v = h_all[m]
        each.append(dict(face=int(f_), a_true_mm=1e3*a, rms_mm=float(1e3*e[m].pow(2).mean().sqrt()), peak_est_mm=float(1e3*(v.max() if a > 0 else v.min()))))
    return dict(feat_each=each, surf_rms_mm=float(1e3*e.pow(2).mean().sqrt()), surf_max_mm=float(1e3*e.abs().max()), surf_rms_face_mm=[float(1e3*e[fid == j].pow(2).mean().sqrt()) for j in range(6)],
                feat_rms_mm=float(1e3*e[foot].pow(2).mean().sqrt()), flat_rms_mm=float(1e3*e[~foot].pow(2).mean().sqrt()), psi_max_mm=float(1e3*h_est.max()), psi_min_mm=float(1e3*h_est.min()))
def peaks(s): return ", ".join(f"face {q['face']} {q['peak_est_mm']:+.0f} / {q['a_true_mm']:+.0f} mm (rms {q['rms_mm']:.1f})" for q in s["feat_each"])
def summ():
    th = theta.detach().cpu().numpy(); be = betas.detach().cpu().numpy()
    out = dict(theta=th.tolist(), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(), beta_err=float(np.max(np.hypot(*(be - B_TRUE).T))), **surface_error())
    if obj is not None: o = obj.detach().cpu().numpy(); out.update(obj=o.tolist(), obj_centre_err_mm=float(1e3*np.linalg.norm(o[:3] - O_TRUE[:3])), obj_centre_vec_mm=(1e3*(o[:3] - O_TRUE[:3])).tolist(), obj_radius_err_mm=float(1e3*(o[3] - O_TRUE[3])))
    return out
def otxt(s): return f" | object centre {s['obj_centre_err_mm']:.0f} mm, radius {s['obj_radius_err_mm']:+.0f} mm" if obj is not None else ""
def recon(th, be, ob, og, psi, gate_r):
    out = dict(inner=[], all=[], near=[], w=[])
    for f in FREQS:
        A_obs, A_bc, (Z, _, _) = EA.blocks(th, be, ob, K[f], mics, src, *GEO[f], psi_fn=psi, gate_r=gate_r, og=og, create_graph=False)
        with torch.no_grad(): p, w = EA.fit_loo(A_obs.detach(), A_bc.detach(), Y[f], K[f], torch.cat([E.G(ev, Z.detach(), K[f]), E.G(ev, src, K[f])], 1))
        out["inner"].append(E.nmse_db(p[inner], PEV[f][inner])); out["all"].append(E.nmse_db(p, PEV[f])); out["near"].append(E.nmse_db(p[near], PEV[f][near])); out["w"].append(w)
    return out

if args.gradcheck:
    with torch.no_grad():
        if net: net.params[-2].normal_(0, 0.3, generator=torch.Generator(device=dev).manual_seed(1))       # a non-zero residual, otherwise the weight gradients are trivial
    J = objective(STAGES[0]); J.backward(); h = 1e-4
    cases = [("theta[0]", theta, (0,)), ("theta[4]", theta, (4,)), ("Re beta[2]", betas, (2, 0))] + ([("obj cx", obj, (0,)), ("obj radius", obj, (3,))] if obj is not None else []) + ([("W_last[0, 5]", net.params[-2], (0, 5)), ("W_first[3, 1]", net.params[0], (3, 1))] if net else [])
    for name, P, ij in cases:
        with torch.no_grad():
            v = float(P[ij]); P[ij] = v + h; Jp = float(objective(STAGES[0])); P[ij] = v - h; Jm = float(objective(STAGES[0])); P[ij] = v
        log(f"gradcheck {name}: autograd {float(P.grad[ij]):+.6e}, FD {(Jp - Jm)/(2*h):+.6e}, ratio {float(P.grad[ij])/((Jp - Jm)/(2*h)):.5f}")
    raise SystemExit
used, hist, stage_out = [], [], []
for si, band in enumerate(STAGES):
    used = sorted(set(used) | set(band)); opt_w = net is not None and si >= args.w_from_stage
    groups = [dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b)] + ([dict(params=[obj], lr=args.lr_o)] if obj is not None else []) + ([dict(params=net.params, lr=args.lr_w)] if opt_w else [])
    opt = torch.optim.Adam(groups); sched = torch.optim.lr_scheduler.LambdaLR(opt, ER.warm_step_lambda(args.warmup if opt_w else 0, args.iters_per//3, 0.3)); cap = ER.StepCap(net, args.psi_cap) if (opt_w and args.psi_cap > 0) else None
    for it in range(args.iters_per):
        opt.zero_grad(); J = objective(used)
        if opt_w and (args.prior_w > 0 or args.prior_l1 > 0):
            pr, Pp, _ = psi_ref(); c = args.prior_n/len(pr)
            if args.prior_w > 0: J = J + c*(pr**2).sum()/(2*args.prior_w**2)
            if args.prior_l1 > 0: J = J + c*torch.sqrt(pr**2 + 1e-8).sum()/args.prior_l1
        J.backward(); allp = [theta, betas] + ([obj] if obj is not None else []) + (net.params if opt_w else [])
        if not (torch.isfinite(J) and all(torch.isfinite(p.grad).all() for p in allp)): log(f"stage {si} it {it}: non-finite objective / gradient, step skipped"); continue
        if cap: th_ref = theta.detach().clone(); cap.before(lambda: psi_ref(th_ref)[0])
        opt.step(); sched.step()
        with torch.no_grad():
            betas[:, 0].clamp_(min=0.0)
            if obj is not None: obj[3].clamp_(min=0.05)
        if cap: cap.after()
        s = summ(); hist.append(dict(stage=si, it=it, J=float(J.detach()), wall_rms_mm=s["wall_rms_mm"], beta_err=s["beta_err"], surf_rms_mm=s["surf_rms_mm"], feat_rms_mm=s["feat_rms_mm"], peak_est_mm=s["feat_each"][0]["peak_est_mm"],
                                     **({k_: s[k_] for k_ in ("obj_centre_err_mm", "obj_radius_err_mm")} if obj is not None else {})))
        if it % 20 == 0 or it == args.iters_per - 1:
            log(f"stage {si} {used} it {it:3d} obj {float(J.detach()):9.3f} | walls err mm {np.round(s['wall_err_mm'], 1)} | beta {s['beta_err']:.3f} | surface rms {s['surf_rms_mm']:.1f} mm, feature {peaks(s)}, psi in [{s['psi_min_mm']:.0f}, {s['psi_max_mm']:.0f}] mm"
                + otxt(s) + (f", capped {cap.n_capped}/{cap.n}" if cap else ""))
    stage_out.append(dict(freqs=used, **summ()))
with torch.no_grad(): J_est = float(nll(used, theta, betas, obj, OG if USE_OBJ else None, PSI, GATE, graph=False)); J_true = float(nll(used, th_t, b_t, o_t, OG_T, PSI_TRUE, None, graph=False)); J_box = float(nll(used, th_t, b_t, None, None, None, None, graph=False))
rec = dict(est=recon(theta.detach(), betas.detach(), obj.detach() if obj is not None else None, OG if USE_OBJ else None, PSI, GATE), start=recon(T(th0), T(b0), T(o0) if USE_OBJ else None, OG if USE_OBJ else None, None, None),
           true=recon(th_t, b_t, o_t, OG_T, PSI_TRUE, None), true_no_feature=recon(th_t, b_t, o_t, OG_T, None, None), true_no_object=recon(th_t, b_t, None, None, PSI_TRUE, None), true_box_only=recon(th_t, b_t, None, None, None, None))
s = summ(); log(f"objective at the estimate {J_est:.3f}, at the truth {J_true:.3f}, at the true box without feature and object {J_box:.3f}")
log(f"FINAL walls rms {s['wall_rms_mm']:.1f} mm (start {1e3*np.sqrt(np.mean((th0 - TH_TRUE)**2)):.0f}), max |beta err| {s['beta_err']:.3f}, surface rms {s['surf_rms_mm']:.1f} mm (flat part {s['flat_rms_mm']:.1f}), feature {peaks(s)}" + otxt(s)
    + f" | recon NMSE dB at {FREQS} (>= {args.margin} m from the walls): est {np.round(rec['est']['inner'], 1)} start {np.round(rec['start']['inner'], 1)} true {np.round(rec['true']['inner'], 1)} "
      f"true without feature {np.round(rec['true_no_feature']['inner'], 1)} true without object {np.round(rec['true_no_object']['inner'], 1)} true box only {np.round(rec['true_box_only']['inner'], 1)}")
P, fid, h_true, h_all, _ = surface(); stem = f"ident_all3d_{args.model}_M{args.M}_s{args.seed}{args.tag}"
np.savez_compressed(HERE/f"{stem}_surface.npz", P=P.cpu().numpy().astype(np.float32), fid=fid.cpu().numpy().astype(np.int8), h_true=h_true.cpu().numpy().astype(np.float32), h_est=h_all.cpu().numpy().astype(np.float32))
(HERE/f"{stem}.json").write_text(json.dumps(dict(args=vars(args), feats=FEATS, theta0=th0.tolist(), obj0=o0.tolist(), theta_true=TH_TRUE.tolist(), beta_true=B_TRUE.tolist(), obj_true=O_TRUE.tolist(), mics=d0["mics"][idx].tolist(), **s,
                                               J_est=J_est, J_true=J_true, J_true_box=J_box, stages=stage_out, hist=hist, recon_dB=rec, freqs=FREQS, t_s=time.time() - t0), indent=1) + "\n")
log(f"IDENT ALL3D DONE -> {stem}.json")

# 3-D identification of a shoebox room with ONE RIGID OBJECT WHOSE SHAPE IS NOT TOLD (3-D counterpart of 06_identification 5-4 (b)(d)).
# Truth: FEM (fem3d_shape.py), room 5 x 4 x 3 m with per-face admittances, a rounded box 0.8 x 0.6 x 0.5 m (edge radius 0.1 m, rotated 20 deg).
# Told: the room is a box, the source position, that there is ONE rigid object and its rough position (start centre --obj_start away) and size
# (start: sphere of radius --r_start).  Not told: wall positions (start +-5..10 cm), admittances (start 0.03), the shape, size, orientation and
# exact position of the object.
# Models (--model): "nn" sphere + neural residual psi(u) (MLP of the direction), "sh" sphere + spherical harmonics of degree 2..L,
#                   "sphere" sphere only, "shape" true form told (centre and side lengths identified, edge radius and rotation told),
#                   "none" object left out.
# Recipe as 15_3d_object / 12_3d_bump: staged low-frequency marginal likelihood (boundary weight 10), the residual is switched on from
# --res_from_stage, Gaussian prior on psi (std --prior_w, weight --prior_n spread over the reference directions), trust region on psi per
# step (--psi_cap), Adam with warm-up.
#   python run_ident_shape3d.py --device cuda --model nn --M 40 --seed 0
import argparse, json, math, re, time
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1); torch.set_num_interop_threads(1)               # shared server: one host thread; the work is on the GPU
import esm3d_shape as M, shape3d as S; E, ER = M.E, M.ER
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--shape", default="3.3:2.5:1.4:0.8:0.6:0.5:0.1:20")
ap.add_argument("--model", default="nn", choices=["nn", "sh", "sphere", "shape", "none"]); ap.add_argument("--M", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stages", default="100,200;100,200;300;500"); ap.add_argument("--res_from_stage", type=int, default=1); ap.add_argument("--iters_per", type=int, default=100)
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_o", type=float, default=0.01)
ap.add_argument("--lr_w", type=float, default=0.02, help="learning rate of the network weights"); ap.add_argument("--lr_a", type=float, default=0.005, help="learning rate of the spherical-harmonic coefficients [m]")
ap.add_argument("--warmup", type=int, default=10); ap.add_argument("--pe", type=int, default=4); ap.add_argument("--width", type=int, default=64); ap.add_argument("--depth", type=int, default=3)
ap.add_argument("--s_out", type=float, default=0.10); ap.add_argument("--L", type=int, default=8, help="maximum degree of the spherical harmonics")
ap.add_argument("--prior_w", type=float, default=0.10); ap.add_argument("--prior_n", type=float, default=100.0); ap.add_argument("--psi_cap", type=float, default=0.005); ap.add_argument("--n_ref", type=int, default=400)
ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--obj_start", type=float, default=0.20); ap.add_argument("--r_start", type=float, default=0.35)
ap.add_argument("--dens", default="6:8:0.2"); ap.add_argument("--osamp", default="0.035:0.025:0.15", help="object: source spacing [m] : collocation spacing [m] : frac (chosen by check_forward_shape.py)"); ap.add_argument("--r_nom", type=float, default=0.45)
ap.add_argument("--w_bc", type=float, default=10.0); ap.add_argument("--w_obj", type=float, default=0.0, help="weight of the object's boundary rows (0 = same as --w_bc)"); ap.add_argument("--h", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--gradcheck", type=int, default=0)
ap.add_argument("--data", default="fem", choices=["fem", "esm"], help="esm: observations made by the model itself with the true walls, admittances and object (same microphones and noise draw)")
ap.add_argument("--log_every", type=int, default=20, help="the only device -> host copies of the main loop happen every this many iterations")
ap.add_argument("--profile", type=int, default=0, help="run this many iterations of the first stage under torch.profiler, print CPU work and host<->device transfers, exit")
ap.add_argument("--jscan", default="", help="diagnostic: objective at the true walls, admittances and form with the half sizes scaled by these factors (comma separated), then exit")
args = ap.parse_args(); OBJ_REL = args.w_obj/args.w_bc if args.w_obj > 0 else 1.0; dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; t0 = time.time(); NAME = S.name(args.shape); SP = S.parse(args.shape)
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]; FREQS = sorted({f for s in STAGES for f in s}); ns, nc, fd = [float(x) for x in args.dens.split(":")]; oss, osc, ofr = [float(x) for x in args.osamp.split(":")]
def log(s): print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
def fem_file(f):
    if args.h: return HERE/f"fem_shape_{NAME}_f{f:.0f}_h{args.h}.npz"
    return min([q for q in HERE.glob(f"fem_shape_{NAME}_f{f:.0f}_h*.npz") if re.fullmatch(r".*_h[\d.]+", q.stem)], key=lambda q: float(q.stem.split("_h")[-1]))
FF = {f: fem_file(f) for f in FREQS}; D = {f: np.load(FF[f]) for f in FREQS}; d0 = D[FREQS[0]]; T = lambda a: torch.tensor(np.asarray(a), dtype=E.RD, device=dev)
TH_TRUE = np.array([0, 0, 0, *d0["L"]], float); B_TRUE = np.stack([d0["beta"].real, d0["beta"].imag], 1); src = T(d0["src"][None])
rng = np.random.default_rng(1000*args.seed + args.M); idx = rng.choice(len(d0["mics"]), args.M, replace=False); mics = T(d0["mics"][idx]); ev_np = d0["ev"]; ev = T(ev_np)
K, GEO, Y, PEV, NOISE = {}, {}, {}, {}, {}
for f in FREQS:
    d = D[f]; K[f] = complex(d["k"]); lam = E.C0/f; GEO[f] = (lam/ns, lam/nc, fd*lam); p = d["p_mic"][idx]; s = np.sqrt(np.mean(np.abs(p)**2))*10**(-args.snr/20)
    NZ = (rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M))/np.sqrt(2); NOISE[f] = NZ
    Y[f] = torch.tensor(p + s*NZ, dtype=E.CD, device=dev); PEV[f] = torch.tensor(d["p_ev"], dtype=E.CD, device=dev)
MICS_NP = d0["mics"][idx].copy(); del D, d, d0, ev_np, p                  # the FEM arrays now live on the device only
th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 6)*rng.uniform(0.5, 1.0, 6); b0 = np.tile([0.03, 0.0], (6, 1))
u = rng.standard_normal(3); rng.choice([-1, 1]); c0 = SP["c"] + args.obj_start*u/np.linalg.norm(u)          # same random sequence as 15_3d_object (the radius sign is drawn and not used)
theta = T(th0).requires_grad_(True); betas = T(b0).requires_grad_(True)
om = None if args.model == "none" else M.ObjectModel(args.model, c0, args.r_start, dev, pe=args.pe, width=args.width, depth=args.depth, s_out=args.s_out, L=args.L, edge_r=SP["r"], deg=SP["deg"], seed=args.seed)
n_s, n_c, _ = M.EO.obj_counts(args.r_nom, oss, osc, ofr); Us, Uc = M.sphere_dirs(n_s, dev), M.sphere_dirs(n_c, dev); Uref = M.sphere_dirs(args.n_ref, dev); Umet = M.sphere_dirs(4000, dev)
om_true = M.ObjectModel("shape", SP["c"], 0.0, dev, edge_r=SP["r"], deg=SP["deg"])
with torch.no_grad(): om_true.skel[3:] = T(SP["size"]/2)
near = S.sdf_t(ev, om_true.skel[:3].detach(), om_true.skel[3:].detach(), SP["r"], SP["deg"]) < 0.5      # evaluation points within 0.5 m of the object
th_t, b_t = T(TH_TRUE), T(B_TRUE)
if args.data == "esm":
    for f in FREQS:
        with torch.no_grad(): p = M.bvp_field(th_t, b_t, om_true.points(M.sphere_dirs(M.EO.obj_counts(args.r_nom, oss, osc, ofr)[0], dev), M.sphere_dirs(M.EO.obj_counts(args.r_nom, oss, osc, ofr)[1], dev), ofr), K[f], mics, src, GEO[f])[0].cpu().numpy()
        Y[f] = torch.tensor(p + np.sqrt(np.mean(np.abs(p)**2))*10**(-args.snr/20)*NOISE[f], dtype=E.CD, device=dev)
log(f"device {args.device}, object {NAME}, model {args.model}" + (f" ({om.n_res()} residual parameters)" if om is not None and om.n_res() else "") + f", data {args.data}, boundary weight {args.w_bc:g}" + (f" (object {args.w_obj:g})" if args.w_obj > 0 else "") + f", M {args.M}, seed {args.seed}, "
    f"stages {STAGES} (residual from stage {args.res_from_stage}), object sampling {args.osamp} ({n_s} sources, {n_c} points), FEM {[q.stem.split('_h')[-1] for q in FF.values()]}, "
    f"start wall errors [mm] {np.round(1e3*(th0 - TH_TRUE), 0)}, object centre {np.round(1e3*(c0 - SP['c']), 0)} mm, start radius {args.r_start} m")

def objective(freqs, th=None, be=None, model="cur"):
    th = theta if th is None else th; be = betas if be is None else be; o = om if model == "cur" else model
    opts = None if o is None else o.points(Us, Uc, ofr); parts = []
    for f in freqs:
        A_obs, A_bc, _ = M.blocks(th, be, opts, K[f], mics, src, *GEO[f], obj_rel=OBJ_REL); parts.append(E.nll_low_parts(A_obs, A_bc, Y[f], abs(K[f]), w_bc=args.w_bc))
    return E.nll_low(parts)
def summ():
    v = torch.cat([theta.detach(), betas.detach().reshape(-1)]).cpu().numpy(); th, be = v[:6], v[6:].reshape(6, 2)      # one device -> host copy
    out = dict(theta=th.tolist(), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(), beta_err=float(np.max(np.hypot(*(be - B_TRUE).T))))
    if om is not None: out.update(skel=om.skel.detach().cpu().tolist(), **M.shape_metrics(om, args.shape, Umet))
    return out
def recon(th, be, o):
    out = dict(all=[], near=[], w=[]); idx_w = []
    for f in FREQS:
        with torch.no_grad():
            opts = None if o is None else o.points(Us, Uc, ofr); A_obs, A_bc, Z = M.blocks(th, be, opts, K[f], mics, src, *GEO[f], obj_rel=OBJ_REL)
            p, i = M.fit_loo_gpu(A_obs, A_bc, Y[f], K[f], torch.cat([E.G(ev, Z, K[f]), E.G(ev, src, K[f])], 1))
        out["all"].append(10*torch.log10(((p - PEV[f]).abs()**2).sum()/(PEV[f].abs()**2).sum())); out["near"].append(10*torch.log10(((p[near] - PEV[f][near]).abs()**2).sum()/(PEV[f][near].abs()**2).sum())); idx_w.append(i)
    out["all"], out["near"], iw = torch.stack(out["all"]).tolist(), torch.stack(out["near"]).tolist(), torch.stack(idx_w).tolist()   # one copy per quantity
    out["w"] = [M.EO.W_CAND[i] for i in iw]; return out
def otxt(s): return (f" | object surface {s['surf_rms_mm']:.1f} mm (max {s['surf_max_mm']:.0f}), volume {s['vol_err_pct']:+.1f} %, centroid {s['centroid_err_mm']:.0f} mm") if om is not None else ""
def psi_ref(): return om.psi(Uref)

if args.gradcheck:
    if om is not None and om.res_params:
        with torch.no_grad():
            for p in om.res_params: p.add_((0.02 if args.model == "nn" else 0.002)*torch.randn_like(p))     # move the residual away from zero (about 1 cm)
        log(f"gradcheck at a perturbed residual: psi in [{1e3*float(psi_ref().min()):.0f}, {1e3*float(psi_ref().max()):.0f}] mm")
    J = objective(STAGES[0]); J.backward(); h = 1e-4
    checks = [("theta[0]", theta, (0,)), ("Re beta[2]", betas, (2, 0))]
    if om is not None: checks += [("centre x", om.skel, (0,)), ("centre z", om.skel, (2,)), ("skel[3]", om.skel, (3,))] + ([("residual param", om.res_params[-2] if args.model == "nn" else om.res_params[0], (0, 0) if args.model == "nn" else (3,))] if om.res_params else [])
    for name, P, ij in checks:
        with torch.no_grad():
            v = float(P[ij]); P[ij] = v + h; Jp = float(objective(STAGES[0])); P[ij] = v - h; Jm = float(objective(STAGES[0])); P[ij] = v
        log(f"gradcheck {name}: autograd {float(P.grad[ij]):+.6e}, FD {(Jp - Jm)/(2*h):+.6e}, ratio {float(P.grad[ij])/((Jp - Jm)/(2*h)):.5f}")
    raise SystemExit

if args.jscan:
    rows = []
    for sc in [float(x) for x in args.jscan.split(",")]:
        with torch.no_grad():
            om_true.skel[3:] = T(sc*SP["size"]/2); r = dict(scale=sc, J=float(objective(FREQS, th_t, b_t, om_true)), J_f={f"{f:g}": float(objective([f], th_t, b_t, om_true)) for f in FREQS})
        rows.append(r); log(f"jscan half sizes x {sc:.3f}: objective {r['J']:.3f} | per frequency {[round(v, 2) for v in r['J_f'].values()]}")
    (HERE/f"jscan_{NAME}_M{args.M}_s{args.seed}{args.tag}.json").write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1) + "\n"); raise SystemExit

used, hist, stage_out = [], [], []
prof = None
if args.profile:
    from torch.profiler import profile, ProfilerActivity
    STAGES = STAGES[:1]; args.iters_per = args.profile; prof = profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.type == "cuda" else []), record_shapes=False); prof.__enter__()
    if dev.type == "cuda":                       # report every synchronising CUDA call of the loop with the line that made it
        import warnings, collections; SYNC = collections.Counter(); torch.cuda.set_sync_debug_mode("warn"); warnings.simplefilter("always")
        def _show(msg, cat, fn, ln, file=None, line=None):
            import traceback; st = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_stack()[:-1] if "site-packages" not in f.filename and "warnings" not in f.filename]
            SYNC[" <- ".join(reversed(st[-4:]))] += 1
        warnings.showwarning = _show
for si, band in enumerate(STAGES):
    used = sorted(set(used) | set(band)); res_on = om is not None and bool(om.res_params) and si >= args.res_from_stage
    groups = [dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b)] + ([dict(params=[om.skel], lr=args.lr_o)] if om is not None else [])
    if res_on: groups.append(dict(params=om.res_params, lr=args.lr_w if args.model == "nn" else args.lr_a))
    opt = torch.optim.Adam(groups, fused=dev.type == "cuda"); sched = torch.optim.lr_scheduler.LambdaLR(opt, ER.warm_step_lambda(args.warmup, args.iters_per//3, 0.3)); cap = M.StepCapGPU(om, args.psi_cap) if (res_on and args.psi_cap > 0) else None
    allp = [theta, betas] + ([om.skel] if om is not None else []) + (om.res_params if res_on else [])
    J_dev = torch.empty(args.iters_per, dtype=E.RD, device=dev); n_skip = torch.zeros((), dtype=torch.int64, device=dev)
    for it in range(args.iters_per):
        opt.zero_grad(); J = objective(used)
        if res_on and args.prior_w > 0: pr = psi_ref(); J = J + args.prior_n/len(pr)*(pr**2).sum()/(2*args.prior_w**2)
        J.backward()
        # a non-finite objective or gradient: the step is undone on the device (no host check); never happened in the runs of 12/21-22
        ok = torch.isfinite(J) & torch.stack([torch.isfinite(q.grad).all() for q in allp if q.grad is not None]).all(); n_skip += (~ok).to(torch.int64)
        with torch.no_grad():
            for q in allp:
                if q.grad is not None: q.grad.copy_(torch.where(ok, q.grad, torch.zeros_like(q.grad)))
            keep = [q.detach().clone() for q in allp]
        if cap is not None: cap.before(psi_ref)
        opt.step(); sched.step()
        if cap is not None: cap.after()
        with torch.no_grad():
            for q, q0 in zip(allp, keep): q.copy_(torch.where(ok, q, q0))
            betas[:, 0].clamp_(min=0.0)
            if om is not None: om.skel[3:].clamp_(min=0.05)
            J_dev[it] = J.detach()
        if prof is None and (it % args.log_every == 0 or it == args.iters_per - 1):      # the only host synchronisation of the loop
            s = summ(); Jit = float(J_dev[it]); ns_ = int(n_skip)
            hist.append(dict(stage=si, it=it, J=Jit, wall_rms_mm=s["wall_rms_mm"], beta_err=s["beta_err"], **({k_: s[k_] for k_ in ("surf_rms_mm", "surf_max_mm", "vol_err_pct", "centroid_err_mm", "centre_err_mm")} if om is not None else {})))
            ps = ""
            if res_on:
                pr_ = psi_ref().detach(); lo_, hi_ = torch.stack([pr_.min(), pr_.max()]).tolist(); ps = f", psi in [{1e3*lo_:.0f}, {1e3*hi_:.0f}] mm" + (f", capped {int(cap.n_capped)}/{cap.n}" if cap is not None else "")
            log(f"stage {si} {used} it {it:3d} obj {Jit:9.3f} | walls err mm {np.round(s['wall_err_mm'], 1)} | beta {s['beta_err']:.3f}" + otxt(s) + ps + (f", {ns_} non-finite steps undone" if ns_ else ""))
    if prof is not None: break
    stage_out.append(dict(freqs=used, J_iter=J_dev.tolist(), **summ()))
if prof is not None:
    if dev.type == "cuda": torch.cuda.synchronize()                               # timing only
    prof.__exit__(None, None, None); ka = prof.key_averages()
    print(ka.table(sort_by="self_cpu_time_total", row_limit=25))
    keys = ("memcpy", "item", "_local_scalar_dense", "synchronize", "aten::to", "aten::_to_copy", "aten::copy_", "cpu", "numpy", "nonzero", "bincount")
    print("--- host<->device transfers, synchronisations and host-side copies (count per", args.profile, "iterations) ---")
    for e in sorted(ka, key=lambda e: -e.count):
        if any(k_ in e.key.lower() for k_ in keys): print(f"  {e.key:55s} count {e.count:6d}  self CPU {e.self_cpu_time_total/1e3:8.2f} ms" + (f"  device {e.device_time_total/1e3:8.2f} ms" if hasattr(e, "device_time_total") else ""))
    if dev.type == "cuda":
        torch.cuda.set_sync_debug_mode(0); print(f"--- synchronising CUDA calls in {args.profile} iterations (where they come from) ---")
        for k_, v_ in SYNC.most_common(): print(f"  {v_:5d}  {k_}")
    raise SystemExit
with torch.no_grad(): J_est = float(objective(used)); J_true = float(objective(used, th_t, b_t, om_true)); J_true_box = float(objective(used, th_t, b_t, None))
o_start = None if om is None else M.ObjectModel("sphere" if args.model != "shape" else "shape", c0, args.r_start, dev, edge_r=SP["r"], deg=SP["deg"])
rec = dict(est=recon(theta.detach(), betas.detach(), om), start=recon(T(th0), T(b0), o_start), true=recon(th_t, b_t, om_true), true_box_only=recon(th_t, b_t, None))
s = summ(); log(f"objective at the estimate {J_est:.3f}, at the truth {J_true:.3f}, at the true box without the object {J_true_box:.3f}")
log(f"FINAL walls rms {s['wall_rms_mm']:.1f} mm (start {1e3*np.sqrt(np.mean((th0 - TH_TRUE)**2)):.0f}), max |beta err| {s['beta_err']:.3f}" + otxt(s) + f" | recon NMSE dB at {FREQS}: est {np.round(rec['est']['all'], 1)} start {np.round(rec['start']['all'], 1)} "
    f"true {np.round(rec['true']['all'], 1)} true box without object {np.round(rec['true_box_only']['all'], 1)} | near the object: est {np.round(rec['est']['near'], 1)} true {np.round(rec['true']['near'], 1)} without object {np.round(rec['true_box_only']['near'], 1)}")
stem = f"ident_shape3d_{NAME}_{args.model}_M{args.M}_s{args.seed}{args.tag}"
if om is not None:
    with torch.no_grad(): Ud = M.sphere_dirs(2000, dev); np.savez(HERE/f"{stem}_surface.npz", U=Ud.cpu().numpy(), rho_est=om.rho(Ud).cpu().numpy(), c_est=om.skel[:3].cpu().numpy(), rho_true=om_true.rho(Ud).cpu().numpy(), c_true=SP["c"])
(HERE/f"{stem}.json").write_text(json.dumps(dict(args=vars(args), theta0=th0.tolist(), c0=c0.tolist(), theta_true=TH_TRUE.tolist(), beta_true=B_TRUE.tolist(), shape=args.shape, mics=MICS_NP.tolist(), **s,
                                               J_est=J_est, J_true=J_true, J_true_box=J_true_box, stages=stage_out, hist=hist, recon_dB=rec, freqs=FREQS, t_s=time.time() - t0), indent=1) + "\n")
log(f"IDENT SHAPE3D DONE -> {stem}.json")

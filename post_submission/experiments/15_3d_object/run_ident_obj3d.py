# 3-D version of 5-2 / 5-3 (e): identify a shoebox room that contains one rigid spherical object - six wall coordinates, six complex wall
# admittances, centre and radius of the object (22 real unknowns) - from M microphones, with the staged low-frequency marginal likelihood
# and Adam (same recipe as 09_3d_shoebox/run_ident_box3d.py, boundary weight 10).
# Truth: FEM (fem3d_obj.py).  Told: the room is a box, the source position, that there is ONE object and that it is a sphere, its rough
# position and size (start: centre off by --obj_start, radius off by --rad_err).
# Not told: wall positions (start +-5..10 cm), admittances (start 0.03), exact centre and radius of the object, source strength.
# --model box: the object is left out of the model (control: what ignoring the object costs).
#   python run_ident_obj3d.py --device cuda --M 10 --seed 0
import argparse, json, re, time
from pathlib import Path
import numpy as np, torch
import esm3d_obj as EO; E = EO.E
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--name", default="c3.3-2.5-1.4R0.4"); ap.add_argument("--M", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model", default="obj", choices=["obj", "box"]); ap.add_argument("--stages", default="100,200;300;500"); ap.add_argument("--iters_per", type=int, default=100)
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--lr_o", type=float, default=0.01); ap.add_argument("--rad_from_stage", type=int, default=0, help="first stage in which the radius is optimised (before: centre only)")
ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--start_err", type=float, default=0.10); ap.add_argument("--obj_start", type=float, default=0.20, help="start offset of the object centre [m] (random direction)")
ap.add_argument("--rad_err", type=float, default=0.05, help="start error of the radius [m] (random sign)"); ap.add_argument("--dens", default="6:8:0.2"); ap.add_argument("--osamp", default="0.08:0.06:0.25", help="object: source spacing [m] : collocation spacing [m] : offset / radius")
ap.add_argument("--w_bc", type=float, default=10.0); ap.add_argument("--h", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--gradcheck", type=int, default=0)
args = ap.parse_args(); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; t0 = time.time()
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]; FREQS = sorted({f for s in STAGES for f in s}); ns, nc, fd = [float(x) for x in args.dens.split(":")]; oss, osc, ofr = [float(x) for x in args.osamp.split(":")]
def log(s): print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
def fem_file(f):
    if args.h: return HERE/f"fem_obj_{args.name}_f{f:.0f}_h{args.h}.npz"
    return min([q for q in HERE.glob(f"fem_obj_{args.name}_f{f:.0f}_h*.npz") if re.fullmatch(r".*_h[\d.]+", q.stem)], key=lambda q: float(q.stem.split("_h")[-1]))
FF = {f: fem_file(f) for f in FREQS}; D = {f: np.load(FF[f]) for f in FREQS}; d0 = D[FREQS[0]]; T = lambda a: torch.tensor(np.asarray(a), dtype=E.RD, device=dev)
TH_TRUE = np.array([0, 0, 0, *d0["L"]], float); B_TRUE = np.stack([d0["beta"].real, d0["beta"].imag], 1); O_TRUE = np.array(d0["obj"], float); src = T(d0["src"][None])
rng = np.random.default_rng(1000*args.seed + args.M); idx = rng.choice(len(d0["mics"]), args.M, replace=False); mics = T(d0["mics"][idx]); ev_np = d0["ev"]; ev = T(ev_np)
near = torch.tensor(np.linalg.norm(ev_np - O_TRUE[:3], axis=1) < O_TRUE[3] + 0.5, device=dev); K, GEO, Y, PEV = {}, {}, {}, {}
for f in FREQS:
    d = D[f]; K[f] = complex(d["k"]); lam = E.C0/f; GEO[f] = (lam/ns, lam/nc, fd*lam); p = d["p_mic"][idx]; s = np.sqrt(np.mean(np.abs(p)**2))*10**(-args.snr/20)
    Y[f] = torch.tensor(p + s/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M)), dtype=E.CD, device=dev); PEV[f] = torch.tensor(d["p_ev"], dtype=E.CD, device=dev)
th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 6)*rng.uniform(0.5, 1.0, 6); b0 = np.tile([0.03, 0.0], (6, 1))
u = rng.standard_normal(3); o0 = np.concatenate([O_TRUE[:3] + args.obj_start*u/np.linalg.norm(u), [O_TRUE[3] + args.rad_err*rng.choice([-1, 1])]])
theta = T(th0).requires_grad_(True); betas = T(b0).requires_grad_(True); obj = T(o0).requires_grad_(True) if args.model == "obj" else None; OG = EO.obj_counts(float(o0[3]), oss, osc, ofr)
th_t, b_t, o_t = T(TH_TRUE), T(B_TRUE), T(O_TRUE); OG_T = EO.obj_counts(float(O_TRUE[3]), oss, osc, ofr)
log(f"device {args.device}, object {args.name}, model {args.model}, boundary weight {args.w_bc:g}, M {args.M}, seed {args.seed}, stages {STAGES}, walls {args.dens}, object {args.osamp} ({OG[0]} sources, {OG[1]} points), FEM {[q.stem.split('_h')[-1] for q in FF.values()]}, "
    f"start wall errors [mm] {np.round(1e3*(th0 - TH_TRUE), 0)}, object centre {np.round(1e3*(o0[:3] - O_TRUE[:3]), 0)}, radius {1e3*(o0[3] - O_TRUE[3]):+.0f}")

def objective(freqs, th=None, be=None, ob=None, og=None, use_obj=True):
    th = theta if th is None else th; be = betas if be is None else be; ob = (obj if ob is None else ob) if use_obj else None; parts = []
    for f in freqs:
        A_obs, A_bc, _ = EO.blocks(th, be, ob, K[f], mics, src, *GEO[f], og=og or OG); parts.append(E.nll_low_parts(A_obs, A_bc, Y[f], abs(K[f]), w_bc=args.w_bc))
    return E.nll_low(parts)
def summ():
    th = theta.detach().cpu().numpy(); be = betas.detach().cpu().numpy()
    out = dict(theta=th.tolist(), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(), beta_err=float(np.max(np.hypot(*(be - B_TRUE).T))))
    if obj is not None: o = obj.detach().cpu().numpy(); out.update(obj=o.tolist(), obj_centre_err_mm=float(1e3*np.linalg.norm(o[:3] - O_TRUE[:3])), obj_centre_vec_mm=(1e3*(o[:3] - O_TRUE[:3])).tolist(), obj_radius_err_mm=float(1e3*(o[3] - O_TRUE[3])))
    return out
def recon(th, be, ob, og):
    out = dict(all=[], near=[], w=[])
    for f in FREQS:
        with torch.no_grad():
            A_obs, A_bc, Z = EO.blocks(th, be, ob, K[f], mics, src, *GEO[f], og=og); p, w = EO.fit_loo(A_obs, A_bc, Y[f], K[f], torch.cat([E.G(ev, Z, K[f]), E.G(ev, src, K[f])], 1))
        out["all"].append(E.nmse_db(p, PEV[f])); out["near"].append(E.nmse_db(p[near], PEV[f][near])); out["w"].append(w)
    return out
def otxt(s): return f" | object centre {s['obj_centre_err_mm']:.0f} mm {np.round(s['obj_centre_vec_mm'], 0)}, radius {s['obj_radius_err_mm']:+.0f} mm" if obj is not None else ""

if args.gradcheck:
    J = objective(STAGES[0]); J.backward(); h = 1e-4
    for name, P, ij in [("theta[0]", theta, (0,)), ("theta[4]", theta, (4,)), ("Re beta[2]", betas, (2, 0))] + ([("obj cx", obj, (0,)), ("obj cz", obj, (2,)), ("obj radius", obj, (3,))] if obj is not None else []):
        with torch.no_grad():
            v = float(P[ij]); P[ij] = v + h; Jp = float(objective(STAGES[0])); P[ij] = v - h; Jm = float(objective(STAGES[0])); P[ij] = v
        log(f"gradcheck {name}: autograd {float(P.grad[ij]):+.6e}, FD {(Jp - Jm)/(2*h):+.6e}, ratio {float(P.grad[ij])/((Jp - Jm)/(2*h)):.5f}")
    raise SystemExit
used, hist, stage_out = [], [], []
for si, band in enumerate(STAGES):
    used = sorted(set(used) | set(band)); groups = [dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b)] + ([dict(params=[obj], lr=args.lr_o)] if obj is not None else [])
    opt = torch.optim.Adam(groups); sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.iters_per//3), gamma=0.3)
    for it in range(args.iters_per):
        opt.zero_grad(); J = objective(used); J.backward(); allp = [theta, betas] + ([obj] if obj is not None else [])
        if not (torch.isfinite(J) and all(torch.isfinite(p.grad).all() for p in allp)): log(f"stage {si} it {it}: non-finite objective / gradient, step skipped"); continue
        if obj is not None and si < args.rad_from_stage: obj.grad[3] = 0.0
        opt.step(); sched.step()
        with torch.no_grad():
            betas[:, 0].clamp_(min=0.0)
            if obj is not None: obj[3].clamp_(min=0.05)
        s = summ(); hist.append(dict(stage=si, it=it, J=float(J.detach()), wall_rms_mm=s["wall_rms_mm"], beta_err=s["beta_err"], **({k_: s[k_] for k_ in ("obj_centre_err_mm", "obj_radius_err_mm")} if obj is not None else {})))
        if it % 20 == 0 or it == args.iters_per - 1: log(f"stage {si} {used} it {it:3d} obj {float(J.detach()):9.3f} | walls err mm {np.round(s['wall_err_mm'], 1)} | beta {s['beta_err']:.3f}" + otxt(s))
    stage_out.append(dict(freqs=used, **summ()))
with torch.no_grad(): J_est = float(objective(used)); J_true = float(objective(used, th_t, b_t, o_t, OG_T)); J_true_box = float(objective(used, th_t, b_t, use_obj=False))
rec = dict(est=recon(theta.detach(), betas.detach(), obj.detach() if obj is not None else None, OG), start=recon(T(th0), T(b0), T(o0) if obj is not None else None, OG),
           true=recon(th_t, b_t, o_t, OG_T), true_box_only=recon(th_t, b_t, None, None))
s = summ(); log(f"objective at the estimate {J_est:.3f}, at the truth {J_true:.3f}, at the true box without the object {J_true_box:.3f}")
log(f"FINAL walls rms {s['wall_rms_mm']:.1f} mm (start {1e3*np.sqrt(np.mean((th0 - TH_TRUE)**2)):.0f}), max |beta err| {s['beta_err']:.3f}" + otxt(s) + f" | recon NMSE dB at {FREQS}: est {np.round(rec['est']['all'], 1)} start {np.round(rec['start']['all'], 1)} "
    f"true {np.round(rec['true']['all'], 1)} true box without object {np.round(rec['true_box_only']['all'], 1)} | near the object: est {np.round(rec['est']['near'], 1)} true {np.round(rec['true']['near'], 1)} without object {np.round(rec['true_box_only']['near'], 1)}")
stem = f"ident_obj3d_{args.name}_{args.model}_M{args.M}_s{args.seed}{args.tag}"
(HERE/f"{stem}.json").write_text(json.dumps(dict(args=vars(args), theta0=th0.tolist(), obj0=o0.tolist(), theta_true=TH_TRUE.tolist(), beta_true=B_TRUE.tolist(), obj_true=O_TRUE.tolist(), mics=d0["mics"][idx].tolist(), **s,
                                               J_est=J_est, J_true=J_true, J_true_box=J_true_box, stages=stage_out, hist=hist, recon_dB=rec, freqs=FREQS, t_s=time.time() - t0), indent=1) + "\n")
log(f"IDENT OBJ3D DONE -> {stem}.json")

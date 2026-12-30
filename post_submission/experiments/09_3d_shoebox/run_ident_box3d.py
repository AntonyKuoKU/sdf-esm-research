# 3-D version of 5-1 / 5-3 (d): identify the six wall coordinates and the six complex wall admittances of a shoebox room from M microphones,
# with the staged low-frequency marginal likelihood (ESM coefficients and noise variance integrated / profiled out) and Adam.
# Truth: FEM (fem3d.py), box 5 x 4 x 3 m, one admittance per face, point source, SNR 30 dB.  Told: the room is a box, the source position.
# Not told: wall positions (start +-5..10 cm per wall), admittances (start 0.03 + 0j on every face), source strength.
# --fix_walls 1: the walls stay at the start value (an externally measured shape) and only the admittances are identified (queue_ext_geom.sh).
# Evaluation: wall errors, admittance errors, reconstruction NMSE on the FEM evaluation grid (never observed) with the identified / start /
# true model in estimation mode (coefficients refitted from the same M observations).
#   python run_ident_box3d.py --device cuda --M 10 --seed 0
import argparse, json, math, re, time
from pathlib import Path
import numpy as np, torch
import esm3d as E
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--M", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stages", default="100,200;300"); ap.add_argument("--cumulative", type=int, default=1); ap.add_argument("--iters_per", type=int, default=100)
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--start_err", type=float, default=0.10)
ap.add_argument("--dens", default="8:10:0.15", help="sources per wavelength : collocation points per wavelength : delta / lambda"); ap.add_argument("--h", default="", help="FEM mesh size of the truth files; empty = the finest available for each frequency"); ap.add_argument("--tag", default="")
ap.add_argument("--data", default="fem", choices=["fem", "esm"], help="esm: observations and evaluation field synthesised by the model itself (boundary-value solve with the true walls and admittances, same sampling) instead of FEM; microphones, noise draws and start point are unchanged")
ap.add_argument("--c_bias", type=float, default=0.0, help="relative error of the sound speed assumed by the model: c_model = c0 (1 + c_bias); the data stay at c0 (FEM)")
ap.add_argument("--fem_tag", default="", help="suffix of the FEM truth files, e.g. _wob10s0 (walls with a +-1 cm wobble, fem3d.py --wobble)")
ap.add_argument("--w_bc", type=float, default=1.0, help="weight of the boundary-condition rows in the marginal likelihood (prior of the equivalent-source coefficients); larger = the boundary condition is enforced more strictly")
ap.add_argument("--start_keep", type=float, default=0.0, help="> 0: clip the start walls so that every microphone and the source lie inside the start box by this margin [m] (their positions are known; needed for start errors above the microphone margin of 0.4 m)")
ap.add_argument("--start_k", type=int, default=0, help="> 0: further start of a multi-start: the given rough shape (start 0, after clipping) with every wall shifted by start_err x U(-1, 1), clipped again; uses no knowledge of the truth (needs --start_keep)")
ap.add_argument("--lr_th0", type=float, default=0.0, help="> 0: wall step size of the FIRST stage only (a rough start needs larger steps at the lowest frequency); the later stages keep --lr_th")
ap.add_argument("--fix_walls", type=int, default=0, help="1: keep the walls at the start value and identify the admittances only (an externally measured shape used as is; no geometry gradient)")
ap.add_argument("--gradcheck", type=int, default=0, help="1: finite-difference check (h = 1e-4) of the objective gradient at the start point on the first stage, then exit")
args = ap.parse_args(); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; t0 = time.time()
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]; FREQS = sorted({f for s in STAGES for f in s}); ns, nc, fd = [float(x) for x in args.dens.split(":")]
def log(s): print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
def fem_file(f):
    if args.h: return HERE/f"fem_box_f{f:.0f}_h{args.h}{args.fem_tag}.npz"
    c = [q for q in HERE.glob(f"fem_box_f{f:.0f}_h*{args.fem_tag}.npz") if re.fullmatch(r"fem_box_f\d+_h[\d.]+" + re.escape(args.fem_tag), q.stem)]
    return min(c, key=lambda q: float(q.stem.split("_h")[1][:len(q.stem.split("_h")[1]) - len(args.fem_tag)]))
FF = {f: fem_file(f) for f in FREQS}; D = {f: np.load(FF[f]) for f in FREQS}; d0 = D[FREQS[0]]
TH_TRUE = np.array([0, 0, 0, *d0["L"]], float); B_TRUE = np.stack([d0["beta"].real, d0["beta"].imag], 1); src = torch.tensor(d0["src"][None], dtype=E.RD, device=dev)
rng = np.random.default_rng(1000*args.seed + args.M); idx = rng.choice(len(d0["mics"]), args.M, replace=False); mics = torch.tensor(d0["mics"][idx], dtype=E.RD, device=dev)
ev = torch.tensor(d0["ev"], dtype=E.RD, device=dev); K, GEO, Y, PEV = {}, {}, {}, {}
th_t = torch.tensor(TH_TRUE, dtype=E.RD, device=dev); b_t = torch.tensor(B_TRUE, dtype=E.RD, device=dev)
for f in FREQS:
    d = D[f]; K[f] = complex(d["k"])/(1 + args.c_bias); lam = E.C0*(1 + args.c_bias)/f; GEO[f] = (lam/ns, lam/nc, fd*lam); p = d["p_mic"][idx]; PEV[f] = torch.tensor(d["p_ev"], dtype=E.CD, device=dev)
    if args.data == "esm":
        with torch.no_grad(): pm = E.bvp_field(th_t, b_t, K[f], torch.cat([mics, ev]), src, GEO[f])[0]
        p = pm[:args.M].cpu().numpy(); PEV[f] = pm[args.M:]
    s = np.sqrt(np.mean(np.abs(p)**2))*10**(-args.snr/20)
    Y[f] = torch.tensor(p + s/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M)), dtype=E.CD, device=dev)
th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 6)*rng.uniform(0.5, 1.0, 6); b0 = np.tile([0.03, 0.0], (6, 1))
if args.start_keep > 0:
    P = np.vstack([d0["mics"][idx], d0["src"][None]]); th0[:3] = np.minimum(th0[:3], P.min(0) - args.start_keep); th0[3:] = np.maximum(th0[3:], P.max(0) + args.start_keep)
    if args.start_k > 0:
        th0 = th0 + args.start_err*np.random.default_rng(7919*args.start_k + 1000*args.seed + args.M).uniform(-1, 1, 6); th0[:3] = np.minimum(th0[:3], P.min(0) - args.start_keep); th0[3:] = np.maximum(th0[3:], P.max(0) + args.start_keep)
theta = torch.tensor(th0, dtype=E.RD, device=dev, requires_grad=not args.fix_walls); betas = torch.tensor(b0, dtype=E.RD, device=dev, requires_grad=True)
log(f"device {args.device}, data {args.data}, sound-speed error of the model {100*args.c_bias:+g} %, boundary weight {args.w_bc:g}, M {args.M}, seed {args.seed}, stages {STAGES}, sampling {args.dens}, FEM {[q.stem.split('_h')[1] for q in FF.values()]}, start wall errors [mm] {np.round(1e3*(th0 - TH_TRUE), 0)}")

def objective(freqs):
    parts = []
    for f in freqs:
        A_obs, A_bc, _ = E.blocks(theta, betas, K[f], mics, src, *GEO[f]); parts.append(E.nll_low_parts(A_obs, A_bc, Y[f], abs(K[f]), w_bc=args.w_bc))
    return E.nll_low(parts)
def summ():
    th = theta.detach().cpu().numpy(); be = betas.detach().cpu().numpy()
    return dict(theta=th.tolist(), wall_err_mm=(1e3*(th - TH_TRUE)).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean((th - TH_TRUE)**2))), betas=be.tolist(),
                beta_err=float(np.max(np.abs((be[:, 0] + 1j*be[:, 1]) - (B_TRUE[:, 0] + 1j*B_TRUE[:, 1])))))
def recon(th, be):
    with torch.no_grad(): return [E.nmse_db(E.fit_field(th, be, K[f], mics, Y[f], ev, src, GEO[f]), PEV[f]) for f in FREQS]

if args.gradcheck:
    J = objective(STAGES[0]); J.backward(); h = 1e-4
    for name, P, ij in (("theta[0]", theta, (0,)), ("theta[4]", theta, (4,)), ("Re beta[2]", betas, (2, 0)), ("Im beta[1]", betas, (1, 1))):
        with torch.no_grad():
            v = float(P[ij]); P[ij] = v + h; Jp = float(objective(STAGES[0])); P[ij] = v - h; Jm = float(objective(STAGES[0])); P[ij] = v
        log(f"gradcheck {name}: autograd {float(P.grad[ij]):+.6e}, FD {(Jp - Jm)/(2*h):+.6e}, ratio {float(P.grad[ij])/((Jp - Jm)/(2*h)):.5f}")
    raise SystemExit
used, hist, stage_out = [], [], []
for si, band in enumerate(STAGES):
    used = sorted(set(used) | set(band)) if args.cumulative else list(band)
    opt = torch.optim.Adam(([] if args.fix_walls else [dict(params=[theta], lr=args.lr_th0 if (si == 0 and args.lr_th0 > 0) else args.lr_th)]) + [dict(params=[betas], lr=args.lr_b)]); sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.iters_per//3), gamma=0.3)
    for it in range(args.iters_per):
        opt.zero_grad(); J = objective(used); J.backward()
        if not (torch.isfinite(J) and (args.fix_walls or torch.isfinite(theta.grad).all()) and torch.isfinite(betas.grad).all()): log(f"stage {si} it {it}: non-finite objective / gradient, step skipped"); continue
        opt.step(); sched.step()
        with torch.no_grad(): betas[:, 0].clamp_(min=0.0)
        s = summ(); hist.append(dict(stage=si, it=it, J=float(J.detach()), wall_rms_mm=s["wall_rms_mm"], beta_err=s["beta_err"]))
        if it % 20 == 0 or it == args.iters_per - 1: log(f"stage {si} {used} it {it:3d} obj {float(J):9.3f} | walls err mm {np.round(s['wall_err_mm'], 1)} | max |beta err| {s['beta_err']:.3f}")
    stage_out.append(dict(freqs=used, **summ()))
# objective at the estimate and at the true parameters (all frequencies): J_est < J_true means the optimiser passed the truth
with torch.no_grad():
    J_est = float(objective(used)); keep = (theta.detach().clone(), betas.detach().clone()); theta.copy_(th_t); betas.copy_(b_t); J_true = float(objective(used)); theta.copy_(keep[0]); betas.copy_(keep[1])
rec = dict(est=recon(theta.detach(), betas.detach()), start=recon(torch.tensor(th0, dtype=E.RD, device=dev), torch.tensor(b0, dtype=E.RD, device=dev)), true=recon(th_t, b_t))
s = summ(); log(f"objective at the estimate {J_est:.3f}, at the true parameters {J_true:.3f}"); log(f"FINAL walls rms {s['wall_rms_mm']:.1f} mm (start {1e3*np.sqrt(np.mean((th0 - TH_TRUE)**2)):.0f}), max |beta err| {s['beta_err']:.3f} | recon NMSE dB at {FREQS}: est {np.round(rec['est'], 1)} start {np.round(rec['start'], 1)} true {np.round(rec['true'], 1)}")
out = HERE/f"ident_box3d_M{args.M}_s{args.seed}{args.tag}.json"
out.write_text(json.dumps(dict(args=vars(args), theta0=th0.tolist(), theta_true=TH_TRUE.tolist(), beta_true=B_TRUE.tolist(), mics=d0["mics"][idx].tolist(), **s, J_est=J_est, J_true=J_true, stages=stage_out, hist=hist, recon_dB=rec, freqs=FREQS, t_s=time.time() - t0), indent=1) + "\n")
log(f"IDENT BOX3D DONE -> {out.name}")

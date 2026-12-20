# 3-D version of 5-4 (c): identify the eight wall coordinates (incl. the position of the re-entrant edge) and the eight complex
# admittances of an L-shaped room from M microphones, with the staged low-frequency marginal likelihood and Adam.
# Truth: FEM (fem3d_l.py), L prism 4 x 6 x 3 m minus a 2 x 3 m notch, point source, SNR 30 dB.
# Told: the room is an L prism aligned with the axes (number and orientation of the walls), the source position.
# Not told: wall positions (start +-5..10 cm per wall), admittances (start 0.03 + 0j on every face), source strength.
# --wedge "n_nu,kz_fac": singular functions of the re-entrant edge in the model (esm3d_l.wedge_cols); "0" = equivalent sources only.
# Evaluation: wall errors, admittance errors, reconstruction NMSE on the FEM evaluation grid with the identified / start / true model
# (boundary weight by leave-one-microphone-out), on the points at least --margin from every wall.
#   python run_ident_l3d.py --device cuda --M 10 --seed 0
import argparse, json, math, re, time
from pathlib import Path
import numpy as np, torch
import esm3d as E, esm3d_l as EL
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--M", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stages", default="100,200;300;500"); ap.add_argument("--cumulative", type=int, default=1); ap.add_argument("--iters_per", type=int, default=100)
ap.add_argument("--lr_th", type=float, default=0.01); ap.add_argument("--lr_b", type=float, default=0.01); ap.add_argument("--snr", type=float, default=30.0); ap.add_argument("--start_err", type=float, default=0.10)
ap.add_argument("--dens", default="6:8:0.2"); ap.add_argument("--wedge", default="2,1.5"); ap.add_argument("--edge", default="0"); ap.add_argument("--margin", type=float, default=0.5)
ap.add_argument("--h", default="", help="FEM mesh size of the truth files; empty = the finest available for each frequency"); ap.add_argument("--tag", default="")
ap.add_argument("--w_bc", type=float, default=1.0, help="weight of the boundary-condition rows in the marginal likelihood (see 09_3d_shoebox/README.md, addendum of 12/20); 1 = the setting of the first runs")
ap.add_argument("--gradcheck", type=int, default=0, help="1: finite-difference check (h = 1e-4) of the objective gradient at the start point on the first stage, then exit")
args = ap.parse_args(); dev = torch.device(args.device); HERE = Path(__file__).resolve().parent; t0 = time.time()
STAGES = [[float(x) for x in s.split(",")] for s in args.stages.split(";")]; FREQS = sorted({f for s in STAGES for f in s}); ns, nc, fd = [float(x) for x in args.dens.split(":")]
WEDGE = None if args.wedge.strip() == "0" else (int(args.wedge.split(",")[0]), float(args.wedge.split(",")[1]))
EDGE = None if args.edge.strip() == "0" else tuple(float(x) if i else int(x) for i, x in enumerate(args.edge.split(",")))
def log(s): print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
def fem_file(f):
    if args.h: return HERE/f"fem_l_f{f:.0f}_h{args.h}.npz"
    return min([q for q in HERE.glob(f"fem_l_f{f:.0f}_h*.npz") if re.fullmatch(r"fem_l_f\d+_h[\d.]+", q.stem)], key=lambda q: float(q.stem.split("_h")[1]))
FF = {f: fem_file(f) for f in FREQS}; D = {f: np.load(FF[f]) for f in FREQS}; d0 = D[FREQS[0]]
TH_TRUE = d0["theta"].astype(float); B_TRUE = np.stack([d0["beta"].real, d0["beta"].imag], 1); src = torch.tensor(d0["src"][None], dtype=E.RD, device=dev)
rng = np.random.default_rng(1000*args.seed + args.M); idx = rng.choice(len(d0["mics"]), args.M, replace=False); mics = torch.tensor(d0["mics"][idx], dtype=E.RD, device=dev)
ev = torch.tensor(d0["ev"], dtype=E.RD, device=dev); inner = EL.inside(ev, TH_TRUE, args.margin); K, GEO, Y, PEV = {}, {}, {}, {}
for f in FREQS:
    d = D[f]; K[f] = complex(d["k"]); lam = E.C0/f; GEO[f] = (lam/ns, lam/nc, fd*lam); p = d["p_mic"][idx]; s = np.sqrt(np.mean(np.abs(p)**2))*10**(-args.snr/20)
    Y[f] = torch.tensor(p + s/np.sqrt(2)*(rng.standard_normal(args.M) + 1j*rng.standard_normal(args.M)), dtype=E.CD, device=dev); PEV[f] = torch.tensor(d["p_ev"], dtype=E.CD, device=dev)
th0 = TH_TRUE + args.start_err*rng.choice([-1, 1], 8)*rng.uniform(0.5, 1.0, 8); b0 = np.tile([0.03, 0.0], (EL.NF, 1))
theta = torch.tensor(th0, dtype=E.RD, device=dev, requires_grad=True); betas = torch.tensor(b0, dtype=E.RD, device=dev, requires_grad=True)
log(f"device {args.device}, M {args.M}, seed {args.seed}, stages {STAGES}, sampling {args.dens}, wedge {WEDGE}, edge {EDGE}, FEM {[q.stem.split('_h')[1] for q in FF.values()]}, "
    f"start wall errors [mm] {np.round(1e3*(th0 - TH_TRUE), 0)}, evaluation points {int(inner.sum())} / {len(ev)}")

def objective(freqs):
    parts = []
    for f in freqs:
        A_obs, A_bc, _ = EL.blocks(theta, betas, K[f], mics, src, *GEO[f], edge=EDGE, wedge=WEDGE); parts.append(E.nll_low_parts(A_obs, A_bc, Y[f], abs(K[f]), w_bc=args.w_bc))
    return E.nll_low(parts)
def summ():
    th = theta.detach().cpu().numpy(); be = betas.detach().cpu().numpy(); e = th - TH_TRUE
    return dict(theta=th.tolist(), wall_err_mm=(1e3*e).tolist(), wall_rms_mm=float(1e3*np.sqrt(np.mean(e**2))), edge_err_mm=float(1e3*np.hypot(e[4], e[5])), betas=be.tolist(),
                beta_abs_err=np.hypot(*(be - B_TRUE).T).tolist(), beta_err=float(np.max(np.hypot(*(be - B_TRUE).T))))
def recon(th, be):
    out = dict(inner=[], all=[], w=[])
    with torch.no_grad():
        for f in FREQS:
            A_obs, A_bc, (Z, modes) = EL.blocks(th, be, K[f], mics, src, *GEO[f], edge=EDGE, wedge=WEDGE); p, w = EL.fit_loo(A_obs, A_bc, Y[f], K[f], EL.field_cols(ev, th, K[f], Z, src, modes))
            out["inner"].append(E.nmse_db(p[inner], PEV[f][inner])); out["all"].append(E.nmse_db(p, PEV[f])); out["w"].append(w)
    return out

if args.gradcheck:
    J = objective(STAGES[0]); J.backward(); h = 1e-4
    for name, P, ij in (("theta[0] x0", theta, (0,)), ("theta[4] cx", theta, (4,)), ("theta[5] cy", theta, (5,)), ("theta[7] z1", theta, (7,)), ("Re beta[3]", betas, (3, 0)), ("Im beta[4]", betas, (4, 1))):
        with torch.no_grad():
            v = float(P[ij]); P[ij] = v + h; Jp = float(objective(STAGES[0])); P[ij] = v - h; Jm = float(objective(STAGES[0])); P[ij] = v
        log(f"gradcheck {name}: autograd {float(P.grad[ij]):+.6e}, FD {(Jp - Jm)/(2*h):+.6e}, ratio {float(P.grad[ij])/((Jp - Jm)/(2*h)):.5f}")
    raise SystemExit
used, hist, stage_out = [], [], []
for si, band in enumerate(STAGES):
    used = sorted(set(used) | set(band)) if args.cumulative else list(band)
    opt = torch.optim.Adam([dict(params=[theta], lr=args.lr_th), dict(params=[betas], lr=args.lr_b)]); sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.iters_per//3), gamma=0.3)
    for it in range(args.iters_per):
        opt.zero_grad(); J = objective(used); J.backward()
        if not (torch.isfinite(J) and torch.isfinite(theta.grad).all() and torch.isfinite(betas.grad).all()): log(f"stage {si} it {it}: non-finite objective / gradient, step skipped"); continue
        opt.step(); sched.step()
        with torch.no_grad(): betas[:, 0].clamp_(min=0.0)
        s = summ(); hist.append(dict(stage=si, it=it, J=float(J.detach()), wall_rms_mm=s["wall_rms_mm"], edge_err_mm=s["edge_err_mm"], beta_err=s["beta_err"]))
        if it % 20 == 0 or it == args.iters_per - 1: log(f"stage {si} {used} it {it:3d} obj {float(J.detach()):9.3f} | walls err mm {np.round(s['wall_err_mm'], 1)} | max |beta err| {s['beta_err']:.3f}")
    stage_out.append(dict(freqs=used, **summ()))
th_t = torch.tensor(TH_TRUE, dtype=E.RD, device=dev); b_t = torch.tensor(B_TRUE, dtype=E.RD, device=dev)
with torch.no_grad(): J_est = float(objective(FREQS)); theta_e, betas_e = theta.detach().clone(), betas.detach().clone(); theta.copy_(th_t); betas.copy_(b_t); J_true = float(objective(FREQS)); theta.copy_(theta_e); betas.copy_(betas_e)
rec = dict(est=recon(theta.detach(), betas.detach()), start=recon(torch.tensor(th0, dtype=E.RD, device=dev), torch.tensor(b0, dtype=E.RD, device=dev)), true=recon(th_t, b_t))
s = summ(); log(f"FINAL walls rms {s['wall_rms_mm']:.1f} mm (start {1e3*np.sqrt(np.mean((th0 - TH_TRUE)**2)):.0f}), edge {s['edge_err_mm']:.1f} mm, walls err mm {np.round(s['wall_err_mm'], 1)}, |beta err| {np.round(s['beta_abs_err'], 3)} | "
               f"objective est {J_est:.2f} / true {J_true:.2f} | recon NMSE dB at {FREQS}: est {np.round(rec['est']['inner'], 1)} start {np.round(rec['start']['inner'], 1)} true {np.round(rec['true']['inner'], 1)}")
out = HERE/f"ident_l3d_M{args.M}_s{args.seed}{args.tag}.json"
out.write_text(json.dumps(dict(args=vars(args), theta0=th0.tolist(), theta_true=TH_TRUE.tolist(), beta_true=B_TRUE.tolist(), mics=d0["mics"][idx].tolist(), **s, stages=stage_out, hist=hist, recon_dB=rec,
                               J_est=J_est, J_true=J_true, freqs=FREQS, t_s=time.time() - t0), indent=1) + "\n")
log(f"IDENT L3D DONE -> {out.name}")

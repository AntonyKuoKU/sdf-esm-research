# Analytic sampling map (lib/tsampler.py, TorchPhi.geometry_t) vs the numpy sampler and its finite differences.
#   (1) points: geometry_t == geometry at the current parameters (max |dZ|, |dcol|, |dn|)
#   (2) LS fit J (forward_backward): sampling_grad="torch" vs "fd" vs central FD of J, 19-parameter object model, far start
#   (3) low-f marginal likelihood (likelihood_torch.value_and_grad): sampling="torch" vs "fd" vs FD
#   (4) timing: fd (one geometry per parameter) vs torch (one backward)
#   (5) a NON-CSG parameter: rectangle + Gaussian wall bump psi(x) = a exp(-|x - x_c|^2 / 2 w^2) (preview of the 5.4 residual),
#       gradients w.r.t. (a, x_c, w) torch vs FD
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, time, numpy as np, torch
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import method_b_esm as b
from diffesm import TorchPhi, forward_backward, rect_objs_robin_model, box_sdf_t
import likelihood_torch as lt
from likelihood import nll_low
from fem_cache import get_fem_room
from scene import scene_cfgs
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import make_rect, BETA_SET
torch.set_default_dtype(torch.float64)
AUTODELTA = "noad" not in sys.argv
T = make_rect(objs=True); geo_t = SDFGeometryProj(T["sdf"](), T["bbox"]); src = np.array([T["src"]])
TH = np.array([0, 0, 5, 4.]); DI = np.array(T["objs"][0][1]); RB = np.array(T["objs"][1][1])
rng = np.random.default_rng(10); M = 10; cfg0 = scene_cfgs([100.0], M=M, src=T["src"])[0]
mics = geo_t.sample_interior(M, rng, margin=cfg0.mic_margin, avoid=src[0], avoid_r=cfg0.mic_margin)
freqs = [200.0, 300.0]; cfgs = [dataclasses.replace(scene_cfgs([f], M=M, src=T["src"])[0], snr_db=30.0, known_strength=False) for f in freqs]; ys = []
for cfg in cfgs:
    fem = get_fem_room(T["name"], T, cfg.k); p = cfg.beta_true*b.G(mics, src, cfg.k)[:, 0] + fem.reflected(mics); ns = np.sqrt(np.mean(np.abs(p)**2))*10**(-30/20)
    ys.append(p + ns/np.sqrt(2)*(rng.standard_normal(M) + 1j*rng.standard_normal(M)))

def setup(phi):
    phi.z_split = False; phi.corner_min_turn = 45.0; phi.wedges = False; phi.autodelta = AUTODELTA; phi.frozen = {}; return phi

def make(th, be, di, rb):
    theta = torch.tensor(th, requires_grad=True); betas = torch.tensor(be, requires_grad=True); disc = torch.tensor(di, requires_grad=True); rbox = torch.tensor(rb, requires_grad=True)
    phi_fn, beta_fn, params = rect_objs_robin_model(theta, betas, disc, rbox); phi = setup(TorchPhi(phi_fn, params, T["bbox"])); phi.geom_params = [0, 2, 3]
    return phi, beta_fn, params

th0 = TH + np.array([-0.05, 0.04, 0.06, -0.05]); b0 = np.tile([0.03, 0.0], (4, 1)); d0 = DI + np.array([0.07, -0.07, -0.03]); rb0 = RB + np.array([-0.08, 0.06, -0.03, 0.03])
phi, beta_fn, params = make(th0, b0, d0, rb0)
print(f"=== autodelta {AUTODELTA}, M {M}, freqs {freqs}, start walls +-5 cm, objects 7-10 cm off")
# (1) points
for cfg in cfgs:
    t0 = time.time(); gt = phi.geometry_t(cfg); t1 = time.time() - t0; g = phi.geometry(cfg)
    same = len(g["Z"]) == len(gt["Z"]) and len(g["col"]) == len(gt["col"])
    dZ = np.abs(g["Z"] - gt["Z"]).max() if same else np.nan; dc = np.abs(g["col"] - gt["col"]).max() if same else np.nan; dn = np.abs(g["n"] - gt["n"]).max() if same else np.nan
    print(f"(1) {cfg.f:.0f} Hz: B {len(gt['Z'])} Nc {len(gt['col'])} counts equal {same}; max |Z_t - Z| {dZ:.2e}  |col_t - col| {dc:.2e}  |n_t - n| {dn:.2e} m; geometry_t {t1:.2f} s")

# (2) LS gradient
t0 = time.time(); J, Js, g_fd, _ = forward_backward(phi, cfgs, mics, ys, beta_fn=beta_fn, sampling_grad="fd"); t_fd = time.time() - t0
t0 = time.time(); Jt, _, g_t, _ = forward_backward(phi, cfgs, mics, ys, beta_fn=beta_fn, sampling_grad="torch"); t_t = time.time() - t0
print(f"(2) LS J {10*np.log10(J):.3f} dB (torch path {10*np.log10(Jt):.3f}); time fd {t_fd:.2f} s, torch {t_t:.2f} s")
def fdJ(p, idx, h=1e-4):   # 1e-5 is inside the J noise of the numpy projection tolerance (1e-9 m -> dJ/J ~ 3e-8 -> 1 % FD error)
    with torch.no_grad(): p.view(-1)[idx] += h
    Jp = forward_backward(phi, cfgs, mics, ys, want_grad=False, beta_fn=beta_fn)[0]
    with torch.no_grad(): p.view(-1)[idx] -= 2*h
    Jm = forward_backward(phi, cfgs, mics, ys, want_grad=False, beta_fn=beta_fn)[0]
    with torch.no_grad(): p.view(-1)[idx] += h
    return (Jp - Jm)/(2*h)
print("    param        torch        fd-samples   central-FD   torch/FD")
worst = 0.0
for pi, name, idxs in ((0, "walls", range(4)), (1, "beta", [0, 1, 4]), (2, "disc", range(3)), (3, "rbox", range(4))):
    for i in idxs:
        a = float(g_t[pi].view(-1)[i]); s = float(g_fd[pi].view(-1)[i]); f = fdJ(params[pi], i); r = a/f if f else np.nan; worst = max(worst, abs(r - 1))
        print(f"    {name}[{i}]   {a:+.4e}  {s:+.4e}  {f:+.4e}   {r:.4f}")
print(f"    worst |torch/FD - 1| = {worst:.4f}")

# (3) likelihood gradient
t0 = time.time(); L, gl_fd = lt.value_and_grad(phi, cfgs, mics, ys, beta_fn, obj="low", sampling="fd"); t_fd = time.time() - t0
t0 = time.time(); Lt, gl_t = lt.value_and_grad(phi, cfgs, mics, ys, beta_fn, obj="low", sampling="torch"); t_t = time.time() - t0
print(f"(3) LIK value {L:.5f} (torch path {Lt:.5f}); time fd {t_fd:.2f} s, torch {t_t:.2f} s")
def fdL(p, idx, h=1e-4):
    out = []
    for sgn in (+1, -1):
        with torch.no_grad(): p.view(-1)[idx] += sgn*h
        geoms = [phi.geometry(c) for c in cfgs]; out.append(nll_low(cfgs, mics, ys, geoms, [beta_fn(g["col"]).detach().numpy() for g in geoms])[0])
        with torch.no_grad(): p.view(-1)[idx] -= sgn*h
    return (out[0] - out[1])/(2*h)
worst = 0.0
for pi, name, idxs in ((0, "walls", [0, 2]), (1, "beta", [0, 4]), (2, "disc", [0, 2]), (3, "rbox", [1, 3])):
    for i in idxs:
        a = float(gl_t[pi].view(-1)[i]); s = float(gl_fd[pi].view(-1)[i]); f = fdL(params[pi], i); r = a/f if f else np.nan; worst = max(worst, abs(r - 1))
        print(f"    {name}[{i}]   {a:+.4e}  {s:+.4e}  {f:+.4e}   {r:.4f}")
print(f"    worst |torch/FD - 1| = {worst:.4f}")

# (5) non-CSG parameter: Gaussian bump on the bottom wall of a rectangle (no objects in the model; data as above)
print("(5) rectangle + Gaussian wall bump psi = a exp(-|x - xc|^2 / 2 w^2), params (a, xc_x, xc_y, w); LS J gradient torch vs FD")
theta = torch.tensor(th0, requires_grad=True); betas = torch.tensor(b0, requires_grad=True); bump = torch.tensor([0.05, 2.5, th0[1], 0.4], requires_grad=True)
def phi_bump(p):
    room = box_sdf_t(p, theta[0], theta[1], theta[2], theta[3])
    return room + bump[0]*torch.exp(-((p - bump[1:3])**2).sum(-1)/(2*bump[3]**2))
def beta_bump(col_np):
    x0, y0, x1, y1 = theta.detach().numpy(); col = np.atleast_2d(col_np)
    d = np.stack([np.abs(col[:, 1] - y0), np.abs(col[:, 0] - x1), np.abs(col[:, 1] - y1), np.abs(col[:, 0] - x0)], 1)
    wid = torch.as_tensor(np.argmin(d, axis=1)); return torch.complex(betas[wid, 0], betas[wid, 1])
phib = setup(TorchPhi(phi_bump, [theta, betas, bump], T["bbox"])); phib.geom_params = [0, 2]
g = phib.geometry_t(cfgs[0]); print(f"    bump geometry: B {len(g['Z'])} Nc {len(g['col'])}; min y of col near the bump {g['col'][np.abs(g['col'][:,0]-2.5)<0.2][:,1].min():.4f} (wall y0 {th0[1]:.4f})")
Jb, _, gb_t, _ = forward_backward(phib, cfgs, mics, ys, beta_fn=beta_bump, sampling_grad="torch")
Jb2, _, gb_fd, _ = forward_backward(phib, cfgs, mics, ys, beta_fn=beta_bump, sampling_grad="fd")
def fdJb(p, idx, h=1e-4):
    with torch.no_grad(): p.view(-1)[idx] += h
    Jp = forward_backward(phib, cfgs, mics, ys, want_grad=False, beta_fn=beta_bump)[0]
    with torch.no_grad(): p.view(-1)[idx] -= 2*h
    Jm = forward_backward(phib, cfgs, mics, ys, want_grad=False, beta_fn=beta_bump)[0]
    with torch.no_grad(): p.view(-1)[idx] += h
    return (Jp - Jm)/(2*h)
print(f"    J {10*np.log10(Jb):.3f} dB")
worst = 0.0
for pi, name, idxs in ((0, "walls", [1, 2]), (2, "bump", range(4))):
    for i in idxs:
        a = float(gb_t[pi].view(-1)[i]); s = float(gb_fd[pi].view(-1)[i]); f = fdJb([theta, betas, bump][pi], i); r = a/f if f else np.nan; worst = max(worst, abs(r - 1))
        print(f"    {name}[{i}]   {a:+.4e}  {s:+.4e}  {f:+.4e}   {r:.4f}")
print(f"    worst |torch/FD - 1| = {worst:.4f}")

# (6) many coefficients: wall residual psi(x) = sum_k w_k exp(-|x - c_k|^2 / 2 s^2), K Gaussian centres along the bottom wall
K = 40; cx = np.linspace(th0[0] + 0.1, th0[2] - 0.1, K); C = torch.tensor(np.stack([cx, np.full(K, th0[1])], 1)); SIG = 0.15
w = torch.tensor(0.02*np.sin(np.linspace(0, 3*np.pi, K)), requires_grad=True)
R0 = 0.30   # corner gate: the residual must vanish near the skeleton corners (as HybridSDF r0); a residual that reaches a corner makes the
            # UNSNAPPED corner vertex's position along the curve depend on the grid-edge sliding of the polyline vertices -> J smooth but
            # autograd (normal motion of the fixed vertices) and FD (re-extracted vertices) differ by 2x for the end coefficients (12/02 test)
def gate(p):
    cn = torch.stack([torch.stack([theta[i], theta[j]]) for i, j in ((0, 1), (2, 1), (2, 3), (0, 3))])
    d = torch.cdist(p, cn).min(dim=-1).values/R0; t = torch.clamp(d, 0.0, 1.0); return t*t*t*(t*(6.0*t - 15.0) + 10.0)
def phi_res(p):
    room = box_sdf_t(p, theta[0], theta[1], theta[2], theta[3])
    return room + gate(p)*(torch.exp(-((p[:, None, :] - C[None])**2).sum(-1)/(2*SIG**2)) @ w)
phir = setup(TorchPhi(phi_res, [theta, betas, w], T["bbox"])); phir.geom_params = [0, 2]
t0 = time.time(); Jr, _, gr_t, _ = forward_backward(phir, cfgs, mics, ys, beta_fn=beta_bump, sampling_grad="torch"); t_t = time.time() - t0
t0 = time.time(); Jr2, _, gr_fd, _ = forward_backward(phir, cfgs, mics, ys, beta_fn=beta_bump, sampling_grad="fd"); t_fd = time.time() - t0
a = gr_t[2].numpy(); f = gr_fd[2].numpy()
print(f"(6) K = {K} residual coefficients (+4 walls, corner gate r0 {R0} m): J {10*np.log10(Jr):.3f} dB; time torch {t_t:.2f} s vs fd-samples {t_fd:.1f} s; "
      f"grad w: max |torch - fd| / max |fd| = {np.abs(a - f).max()/np.abs(f).max():.2e}, corr {np.corrcoef(a, f)[0,1]:.6f}")
def fdJr(idx, h=1e-4):
    with torch.no_grad(): w[idx] += h
    Jp = forward_backward(phir, cfgs, mics, ys, want_grad=False, beta_fn=beta_bump)[0]
    with torch.no_grad(): w[idx] -= 2*h
    Jm = forward_backward(phir, cfgs, mics, ys, want_grad=False, beta_fn=beta_bump)[0]
    with torch.no_grad(): w[idx] += h
    return (Jp - Jm)/(2*h)
for i in (0, 2, 13, 27, 37, 39):
    fdv = fdJr(i); print(f"    w[{i}]   torch {a[i]:+.4e}  fd-samples {f[i]:+.4e}  central-FD {fdv:+.4e}   torch/FD {a[i]/fdv:.4f}")
print("GRADCHECK TSAMPLER DONE")

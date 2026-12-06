# Diagnostic for 5-4 (a): how accurate is the ESM forward model AT THE TRUE bump geometry (basis projection of the bump, true walls/beta)?
# BVP (prediction-type) field at interior points vs FEM, per frequency, for bump heights and discretisation settings.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, dataclasses, numpy as np, torch
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import method_b_esm as b
from diffesm import TorchPhi, box_sdf_t
from likelihood import bvp_field
from fem_cache import get_fem_room
from scene import scene_cfgs
from geometry_sdf_proj import SDFGeometryProj
from rooms_real import BETA_SET
from rooms_bump import make_rect_bump, bump_true
torch.set_default_dtype(torch.float64)
SIG, SP, R0 = 0.15, 0.15, 0.30
for a in (0.10, 0.30):
    T = make_rect_bump(a); geo_t = SDFGeometryProj(T["sdf"](), T["bbox"]); src = np.array([T["src"]])
    pts = geo_t.sample_interior(200, np.random.default_rng(5), margin=0.3, avoid=src[0], avoid_r=0.3)
    theta = torch.tensor([0, 0, 5, 4.]); betas = torch.tensor([[bb.real, bb.imag] for bb in BETA_SET[:4]])
    nb = int(round((5 - 2*R0)/SP)) + 1; xb = np.linspace(R0, 5 - R0, nb); C = torch.tensor(np.stack([xb, np.zeros(nb)], 1))
    Gm = np.exp(-((xb[:, None] - xb[None])**2)/(2*SIG**2)); w = torch.tensor(np.linalg.lstsq(Gm, bump_true(xb, a), rcond=None)[0])
    def gate(p):
        cn = torch.tensor([[0, 0], [5, 0], [5, 4], [0, 4.]]); d = torch.sqrt(((p[:, None, :] - cn[None])**2).sum(-1) + 1e-14).min(dim=-1).values/R0
        t = torch.clamp(d, 0, 1); return t*t*t*(t*(6*t - 15) + 10)
    for name, psi_on in (("rect (no bump)", False), ("basis bump", True)):
        def phi_fn(p):
            room = box_sdf_t(p, theta[0], theta[1], theta[2], theta[3])
            return room + gate(p)*(torch.exp(-((p[:, None, :] - C[None])**2).sum(-1)/(2*SIG**2)) @ w) if psi_on else room
        def beta_fn(col):
            col = np.atleast_2d(col); d = np.stack([np.abs(col[:, 1]), np.abs(col[:, 0] - 5), np.abs(col[:, 1] - 4), np.abs(col[:, 0])], 1)
            wid = np.argmin(d, 1); return torch.complex(betas[wid, 0], betas[wid, 1])
        for sm in ((1.0, 0.5) if psi_on else (1.0,)):
            phi = TorchPhi(phi_fn, [theta, betas, w], T["bbox"]); phi.wedges = False; phi.z_split = False; phi.corner_min_turn = 45.0; phi.autodelta = True; phi.spacing_mult = sm
            out = []
            for f in (200.0, 500.0, 1000.0):
                cfg = dataclasses.replace(scene_cfgs([f], M=10, src=T["src"])[0], known_strength=True); fem = get_fem_room(T["name"], T, cfg.k)
                p_true = cfg.beta_true*b.G(pts, src, cfg.k)[:, 0] + fem.reflected(pts)
                g = phi.geometry(cfg); bc = beta_fn(g["col"]).detach().numpy(); p = bvp_field(cfg, g, bc, pts)
                out.append(f"{f:.0f} Hz {b.nmse_db(p, p_true):6.1f} dB (B {len(g['Z'])}, Nc {len(g['col'])}, delta {g['loops'][0][0]*100:.1f} cm)")
            print(f"a {100*a:.0f} cm | {name:14s} | spacing x{sm} | " + " | ".join(out), flush=True)

# --- exact true SDF (polygon with bump AND wobble), autodelta as tol_model (spacing x0.5 and x1.0): the ESM discretisation itself
print("\nexact true SDF:")
from autodelta import auto_discretisation
for a in (0.10, 0.30):
    T = make_rect_bump(a); sdf = T["sdf"](); geo = SDFGeometryProj(sdf, T["bbox"]); src = np.array([T["src"]])
    pts = SDFGeometryProj(sdf, T["bbox"]).sample_interior(200, np.random.default_rng(5), margin=0.3, avoid=src[0], avoid_r=0.3)
    for sm in (1.0, 0.5):
        out = []
        for f in (200.0, 500.0, 1000.0):
            cfg = dataclasses.replace(scene_cfgs([f], M=10, src=T["src"])[0], known_strength=True); fem = get_fem_room(T["name"], T, cfg.k)
            p_true = cfg.beta_true*b.G(pts, src, cfg.k)[:, 0] + fem.reflected(pts)
            loops = geo.oriented_loops(0.0); g = auto_discretisation(geo, cfg.wavelength, loops=loops, spacing_mult=sm)
            gd = dict(Z=g["Z"], col=g["col"], n=g["n"], extra=None); bc = T["beta_imp"](g["col"]); p = bvp_field(cfg, gd, bc, pts)
            out.append(f"{f:.0f} Hz {b.nmse_db(p, p_true):6.1f} dB (B {len(g['Z'])}, Nc {len(g['col'])})")
        print(f"a {100*a:.0f} cm | exact SDF | spacing x{sm} | " + " | ".join(out), flush=True)
# --- basis representation error between the centres
for a in (0.10, 0.30):
    nb = int(round((5 - 2*R0)/SP)) + 1; xb = np.linspace(R0, 5 - R0, nb); Gm = np.exp(-((xb[:, None] - xb[None])**2)/(2*SIG**2)); w = np.linalg.lstsq(Gm, bump_true(xb, a), rcond=None)[0]
    xs = np.arange(1.5, 3.7, 0.005); fit = np.exp(-((xs[:, None] - xb[None])**2)/(2*SIG**2)) @ w; e = fit - bump_true(xs, a)
    print(f"a {100*a:.0f} cm | basis vs true bump between centres: rms {1e3*np.sqrt(np.mean(e**2)):.1f} mm, max {1e3*np.abs(e).max():.1f} mm")

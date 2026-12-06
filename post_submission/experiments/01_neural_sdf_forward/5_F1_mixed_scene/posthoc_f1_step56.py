# Post-hoc geometry diagnostics for F1 steps 5-6: normal-direction RMS error of every perturbed SDF (step 5) and
# the OFFSET level-set error (|phi_true(Z) - delta|) of the step-6 nets, which the forward solve depends on
# but the zero-set RMS does not show.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = next(p for p in Path(__file__).resolve().parents if (p / "lib").is_dir())
for d in ("lib",): sys.path.insert(0, str(ROOT/d))
import torch, torch.nn as nn
from geometry_sdf_proj import SDFGeometryProj
from neural_sdf import SDFNet, NeuralSDF
from scene import TRUE, scene_sdf, scene_bbox
sdf_true = scene_sdf(TRUE); bbox = scene_bbox(TRUE); geo_true = SDFGeometryProj(sdf_true, bbox)
x0, y0, x1, y1 = bbox; lo = np.array([x0 - 0.5, y0 - 0.5]); hi = np.array([x1 + 0.5, y1 + 0.5]); center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
S0, _ = geo_true.level_set(0.0, 0.01)
class TwoStage(nn.Module):
    def __init__(self, width=128, pe=4):
        super().__init__(); self.base = SDFNet(128, 4, pe=0); self.net = SDFNet(width, 4, pe=pe)
    def forward(self, x): return self.base(x) + self.net(x)
def load(name):
    net = TwoStage() if name.startswith("twostage") else SDFNet(128, 4, pe=0)
    net.load_state_dict(torch.load(HERE/f"net_f1_{name}.pt")); net.double().eval(); ns = NeuralSDF(net, center, scale); return ns.sdf, ns.grad
def diag(sdf, grad_fn=None, deltas=(0.069, 0.034)):
    geo = SDFGeometryProj(sdf, bbox, grad_fn=grad_fn); col, n = geo.level_set(0.0, 0.03)
    ang = np.degrees(np.arccos(np.clip(np.sum(n*geo_true.normals(col), 1), -1, 1))); out = dict(normal_rms_deg=float(np.sqrt(np.mean(ang**2))), normal_max_deg=float(ang.max()))
    for d in deltas:
        Z, _ = geo.level_set(d, 0.03); e = np.abs(sdf_true(Z) - d); out[f"offset_rms_mm_d{d*100:.1f}"] = 1e3*float(np.sqrt(np.mean(e**2))); out[f"offset_max_mm_d{d*100:.1f}"] = 1e3*float(e.max())
    return out
# step 6 nets (+ the one-stage base)
J6 = HERE/"f1_step6.json"; R6 = json.loads(J6.read_text())
for v in ("igr_w128_pe0", "twostage", "twostage_noband"):
    sdf, g = load(v); r = diag(sdf, g); print(v, {k: round(x, 3) for k, x in r.items()}, flush=True)
    R6["rows"].setdefault(v, {})["geom_diag"] = r
J6.write_text(json.dumps(R6, indent=1) + "\n")
# step 5 perturbations (recomputed exactly as in run_f1_step5)
J5 = HERE/"f1_step5.json"; R5 = json.loads(J5.read_text()); A = R5["args"]
net = SDFNet(128, 4, pe=0); net.load_state_dict(torch.load(HERE/f"net_f1_{A['net']}.pt")); net.double().eval(); sdf_net = NeuralSDF(net, center, scale).sdf
def field(ell, seed, K=40):
    rng = np.random.default_rng(seed); th = rng.uniform(0, 2*np.pi, K); kv = (2*np.pi/ell)*np.stack([np.cos(th), np.sin(th)], 1); ph = rng.uniform(0, 2*np.pi, K); amp = rng.standard_normal(K)
    eta = lambda q: np.cos(np.atleast_2d(q) @ kv.T + ph) @ amp
    s = np.sqrt(np.mean(eta(S0)**2)); return lambda q: eta(q)/s
for key, r in R5["rows"].items():
    if r["n_loops"] != 4: continue
    if key == "true": f = sdf_true
    elif key == "net": f = sdf_net
    elif key.startswith("net_a"): a = r["alpha"]; f = lambda q, a=a: sdf_true(q) + a*(sdf_net(q) - sdf_true(q))
    else: eta = field(r["ell"], r["seed"]); eps = r["target_mm"]*1e-3; f = lambda q, eps=eps, eta=eta: sdf_true(q) + eps*eta(q)
    d = diag(f, deltas=(0.069,)); r.update(d); print(key, {k: round(x, 3) for k, x in d.items()}, flush=True)
J5.write_text(json.dumps(R5, indent=1) + "\n"); print("POSTHOC DONE")

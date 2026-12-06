# =============================================================================
# Neural SDF for 2D rooms + wrapper that plugs into SDFGeometryProj.
#   model : MLP (softplus beta=100, IGR-style skip) on normalised coordinates
#   modes : "sdf" - regression on signed distances sampled from the shape (mesh-supervised)
#                   + boundary term + Eikonal
#           "igr" - boundary points + normals + Eikonal + off-surface repulsion only
#                   (point-cloud supervised, Gropp et al. 2020 / Sitzmann et al. 2020)
#   wrap  : NeuralSDF.sdf(pts)->phi, .grad(pts)->autodiff gradient, both numpy float64
# =============================================================================
import math, time
import numpy as np
import torch, torch.nn as nn

torch.set_num_threads(max(1, torch.get_num_threads() - 1))


class SDFNet(nn.Module):
    def __init__(self, width=256, depth=4, beta=100.0, skip=2, pe=0):
        """pe > 0: NeRF-style positional encoding with pe octaves [sin,cos](2^k pi x), k < pe,
        appended to the raw coordinates (finest wavelength 2/2^(pe-1) in normalised units)."""
        super().__init__()
        self.pe = pe; d0 = 2 + 4*pe
        dims = [d0] + [width]*depth + [1]
        self.skip = skip
        layers = []
        for i in range(len(dims) - 1):
            d_in = dims[i] + (d0 if i == skip else 0)
            layers.append(nn.Linear(d_in, dims[i+1]))
        self.layers = nn.ModuleList(layers)
        self.act = nn.Softplus(beta=beta)
        # geometric initialisation (Atzmon & Lipman 2020): starts as a sphere SDF
        for i, l in enumerate(self.layers):
            if i == len(self.layers) - 1:
                nn.init.normal_(l.weight, mean=math.sqrt(math.pi)/math.sqrt(l.in_features), std=1e-4); nn.init.constant_(l.bias, -0.5)
            else:
                nn.init.normal_(l.weight, 0.0, math.sqrt(2)/math.sqrt(l.out_features)); nn.init.constant_(l.bias, 0.0)

    def encode(self, x):
        if self.pe == 0:
            return x
        f = (2.0**torch.arange(self.pe, dtype=x.dtype))*math.pi
        xf = x[..., None]*f                                  # (..., 2, pe)
        return torch.cat([x, torch.sin(xf).flatten(-2), torch.cos(xf).flatten(-2)], -1)

    def forward(self, x):
        x = self.encode(x); h = x
        for i, l in enumerate(self.layers):
            if i == self.skip:
                h = torch.cat([h, x], -1) / math.sqrt(2)
            h = l(h)
            if i < len(self.layers) - 1:
                h = self.act(h)
        return h.squeeze(-1)


class NeuralSDF:
    """Callable SDF in metres backed by SDFNet in normalised coordinates."""
    def __init__(self, net, center, scale):
        self.net, self.center, self.scale = net, np.asarray(center, float), float(scale)

    def _x(self, pts):
        return torch.as_tensor((np.asarray(pts, float) - self.center) / self.scale, dtype=next(self.net.parameters()).dtype)

    def sdf(self, pts):
        with torch.no_grad():
            return self.net(self._x(pts)).double().numpy() * self.scale

    def grad(self, pts):
        x = self._x(pts).requires_grad_(True)
        y = self.net(x)
        g, = torch.autograd.grad(y, x, torch.ones_like(y))
        return g.detach().double().numpy()          # d(phi*scale)/d(x*scale) = dphi'/dx'

    __call__ = sdf


def train_neural_sdf(sdf_true, geo_true, bbox, mode="sdf", width=256, depth=4, iters=10000, batch=4096, pe=0,
                     lr=5e-4, margin=0.5, seed=0, checkpoints=(), callback=None, verbose=True,
                     model_factory=None, res_w=0.0, band=0.0, rep_w=0.0, band_inradius=False, off_clear=0.0):
    """Fit phi_theta to the shape described by (sdf_true, geo_true).
    Surface data: points + outward normals sampled from geo_true.level_set(0, 5 mm) (a dense
    oriented point cloud). mode='sdf' additionally regresses sdf_true at off-surface points
    (what a mesh would give). checkpoints: iteration numbers at which callback(nsdf, it) is called."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    x0, y0, x1, y1 = bbox
    lo = np.array([x0 - margin, y0 - margin]); hi = np.array([x1 + margin, y1 + margin])
    center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2)
    S, Ns = geo_true.level_set(0.0, 0.005)                      # dense oriented point cloud
    band_lim = None
    off_tree = None                                             # off_clear > 0: the repulsion term exp(-100|phi|) is applied only
    if off_clear > 0:                                           # to samples farther than off_clear from the point cloud; otherwise
        from scipy.spatial import cKDTree                        # it fights the surface term and a shifted zero set (|phi_s| = ln(10)/100
        off_tree = cKDTree(S)                                    # in normalised units, ~2 % of the box) becomes a stable minimum
    if band > 0 and band_inradius:                              # normal rays must not cross the medial axis of either side:
        from scipy.spatial import cKDTree                        # limit |t| by the local inradius computed from the point cloud
        from autodelta import ray_inradius
        tree = cKDTree(S); band_lim = 0.9*np.minimum(ray_inradius(S, Ns, tree, rmax=band), ray_inradius(S, -Ns, tree, rmax=band))
        band_lim_t = torch.as_tensor(band_lim, dtype=torch.float32)
    S_t = torch.as_tensor((S - center)/scale, dtype=torch.float32); N_t = torch.as_tensor(Ns, dtype=torch.float32)
    net = SDFNet(width, depth, pe=pe) if model_factory is None else model_factory(center, scale)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr*0.01)
    nsdf = NeuralSDF(net, center, scale)
    t0 = time.time(); hist = []
    for it in range(1, iters + 1):
        # off-surface sample: 50 % uniform in the padded box, 50 % near the surface
        n_u = batch//2
        xu = lo + rng.random((n_u, 2))*(hi - lo)
        idx = rng.integers(0, len(S), batch - n_u)
        xn = S[idx] + rng.normal(0, 0.05, (batch - n_u, 2))
        X = np.vstack([xu, xn]); X_t = torch.as_tensor((X - center)/scale, dtype=torch.float32).requires_grad_(True)
        sidx = torch.as_tensor(rng.integers(0, len(S), batch//2)); xs = S_t[sidx].requires_grad_(True)
        phi_x = net(X_t); gx, = torch.autograd.grad(phi_x, X_t, torch.ones_like(phi_x), create_graph=True)
        phi_off = phi_x if off_tree is None else phi_x[torch.as_tensor(off_tree.query(X)[0] > off_clear)]
        phi_s = net(xs);  gs, = torch.autograd.grad(phi_s, xs, torch.ones_like(phi_s), create_graph=True)
        l_surf = phi_s.abs().mean()
        l_norm = (gs - N_t[sidx]).norm(dim=-1).mean()
        l_eik = ((gx.norm(dim=-1) - 1.0)**2).mean()
        if mode == "sdf":
            phi_gt = torch.as_tensor(sdf_true(X)/scale, dtype=torch.float32)
            l_fit = (phi_x - phi_gt).abs().mean()
            loss = 10*l_fit + 10*l_surf + 1*l_norm + 0.1*l_eik
        elif mode == "igr":                                     # igr / siren style
            l_off = torch.exp(-100.0*phi_off.abs()).mean()      # no zero set away from the data
            loss = 10*l_surf + 1*l_norm + 0.1*l_eik + 1*l_off
        else:                                                   # "hyb": residual on a CSG skeleton -
            loss = 10*l_surf + 1*l_norm + 1.0*l_eik             # stronger Eikonal; repulsion optional (rep_w)
            if rep_w > 0:                                       # needed when the residual must create new boundary loops
                loss = loss + rep_w*torch.exp(-100.0*phi_off.abs()).mean()
            if band > 0:                                        # normal-ray supervision: phi(x_s + t n_s) = t, |t| <= band
                tb = torch.as_tensor(rng.uniform(-band, band, len(sidx)), dtype=torch.float32)
                xb = S_t[sidx] + (tb/scale)[:, None]*N_t[sidx]
                ok = torch.ones(len(sidx), dtype=torch.bool)
                if band_lim is not None: ok = tb.abs() < band_lim_t[sidx]
                if hasattr(net, "corners"):                     # a ray may cross the other wall only if it is longer
                    dcor = torch.cdist(torch.as_tensor(S[sidx.numpy()], dtype=torch.float32), net.corners).min(dim=1).values
                    ok = tb.abs() < 0.9*dcor                    # than the distance from its foot to the nearest corner
                l_band = ((net(xb[ok]) - tb[ok]/scale).abs()).mean() if ok.any() else torch.zeros(())
                loss = loss + 10*l_band
        if res_w > 0 and hasattr(net, "residual"):               # prior: stay close to the skeleton
            loss = loss + res_w*net.residual(X_t).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if verbose and (it % 500 == 0 or it == 1):
            print(f"  it {it:6d} loss {loss.item():.4e} surf {l_surf.item()*scale*1e3:.3f}mm norm {l_norm.item():.3e} eik {l_eik.item():.3e} [{time.time()-t0:.0f}s]", flush=True)
        if it in checkpoints and callback is not None:
            net.double(); callback(nsdf, it); net.float()
        hist.append((it, loss.item()))
    net.double()                                                # float64 for Newton projection
    return nsdf, hist

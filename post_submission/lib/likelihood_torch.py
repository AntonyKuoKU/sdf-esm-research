# =============================================================================
# torch version of lib/likelihood.py: the same two likelihoods (low = marginal complex Gaussian with the ESM
# coefficients integrated out; high = dephased band-energy likelihood on the prediction-type BVP), written in torch so that
# the gradient w.r.t. the sample points (Z, col, n), the wedge columns and the admittance comes from autograd (one forward +
# one backward instead of one forward per parameter).  The Hankel functions get a custom autograd Function (holomorphic:
# grad_z = grad_w * conj(f'(z));  H0' = -H1,  H1' = H0 - H1/z).  The geometry parameters enter through the sampling map
# (level-set extraction, numpy), which is differentiated by finite differences of the SAMPLES as in
# diffesm.forward_backward(sampling_grad="fd") and contracted with the autograd gradients (value_and_grad).
# Checked against the numpy likelihood and its finite differences in gradcheck_likelihood.py.
# =============================================================================
import numpy as np, torch
from scipy.special import hankel1
torch.set_default_dtype(torch.float64)
CD = torch.complex128


class _H01(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        zn = z.detach().numpy(); H0 = torch.as_tensor(hankel1(0, zn)); H1 = torch.as_tensor(hankel1(1, zn))
        ctx.save_for_backward(z, H0, H1); return H0, H1
    @staticmethod
    def backward(ctx, g0, g1):
        z, H0, H1 = ctx.saved_tensors
        return g0*(-H1).conj() + g1*(H0 - H1/z).conj()


def _dist(a, b):
    diff = a[:, None, :] - b[None, :, :]; return torch.sqrt((diff**2).sum(-1).clamp_min(1e-30)), diff


def G_t(r, z, k):
    d, _ = _dist(r, z); H0, _ = _H01.apply(k*d.to(CD)); return 0.25j*H0


def dGdn_t(col, n, z, k):
    """n . dG/dcol(col, z) = -(j/4) k H1(kd) (n.(col-z))/d  -> (Nc, B)"""
    d, diff = _dist(col, z); _, H1 = _H01.apply(k*d.to(CD))
    return (-0.25j*k)*H1*(torch.einsum('cbd,cd->cb', diff, n)/d).to(CD)


def blocks_t(cfg, mics, src, Z, col, n, beta_col, W):
    """A_obs (M,N), A_bc (Nc,N) unscaled, last column = direct source.  W = None or dict(obs=(M,nx), gq=(Nc,nx,2), col=(Nc,nx))
    wedge columns (constants w.r.t. autograd except through n)."""
    k = complex(cfg.k)
    obs = [G_t(mics, Z, k)] + ([W["obs"]] if W else []) + [G_t(mics, src, k)]
    bc = [dGdn_t(col, n, Z, k)] + ([torch.einsum('cbd,cd->cb', W["gq"], n.to(CD))] if W else []) + [dGdn_t(col, n, src, k)]
    A_obs = torch.cat(obs, 1); A_bc = torch.cat(bc, 1)
    if beta_col is not None:
        F = torch.cat([G_t(col, Z, k)] + ([W["col"]] if W else []) + [G_t(col, src, k)], 1)
        A_bc = A_bc - (1j*k)*beta_col[:, None]*F
    return A_obs, A_bc


def _chol(H):
    H = 0.5*(H + H.conj().transpose(-1, -2)); return torch.linalg.cholesky(H)


def nll_low_parts_t(cfg, mics, src, y, Z, col, n, beta_col, W, known_source=False, w=None, lam=None):
    A_obs, A_bc = blocks_t(cfg, mics, src, Z, col, n, beta_col, W); M, Nc = A_obs.shape[0], A_bc.shape[0]
    s_obs, s_bc = 1/np.sqrt(M), cfg.w_bc/(cfg.k0*np.sqrt(Nc))
    if w is None: w = (s_bc/s_obs)**2
    if lam is None: lam = cfg.lam_reg/s_obs**2
    sc = torch.sqrt((y.abs()**2).mean()); yn = y/sc
    if known_source:
        a_obs, a_bc = A_obs[:, -1]/sc, A_bc[:, -1]/sc; A_obs, A_bc = A_obs[:, :-1], A_bc[:, :-1]
    Lam = w*(A_bc.conj().T @ A_bc) + lam*torch.eye(A_bc.shape[1], dtype=CD)
    L = _chol(Lam); X = torch.linalg.solve_triangular(L, A_obs.conj().T, upper=False)
    if known_source:
        t = torch.linalg.solve_triangular(L, (w*(A_bc.conj().T @ a_bc))[:, None], upper=False)
        mu_c = -torch.linalg.solve_triangular(L.conj().T, t, upper=True)[:, 0]
        yn = yn - a_obs - A_obs @ mu_c
    Ct = X.conj().T @ X + torch.eye(M, dtype=CD); Lc = _chol(Ct)
    z = torch.linalg.solve_triangular(Lc, yn[:, None], upper=False)[:, 0]
    return (z.abs()**2).sum(), 2*torch.log(torch.real(torch.diagonal(Lc))).sum(), M


def nll_low_t(parts, s2="profile"):
    q = sum(p[0] for p in parts); ld = sum(p[1] for p in parts); N = sum(p[2] for p in parts)
    if s2 == "profile": s2 = q/N
    return q/s2 + N*np.log(s2) + ld if isinstance(s2, float) else q/s2 + N*torch.log(s2) + ld


def bvp_field_t(cfg, mics, src, Z, col, n, beta_col, W):
    A_obs, A_bc = blocks_t(cfg, mics, src, Z, col, n, beta_col, W); Aq, rhs = A_bc[:, :-1], -A_bc[:, -1]; nq = Aq.shape[1]
    L = _chol(Aq.conj().T @ Aq + cfg.lam_reg*torch.eye(nq, dtype=CD))
    t = torch.linalg.solve_triangular(L, (Aq.conj().T @ rhs)[:, None], upper=False); c = torch.linalg.solve_triangular(L.conj().T, t, upper=True)[:, 0]
    return A_obs[:, :-1] @ c + A_obs[:, -1]


def nll_high_t(P, ys, variance="band", noise_rel=1e-3, known_a=True):
    """P: list of (M,) complex tensors (BVP field per frequency), ys: list of (M,) complex tensors (observations)."""
    S = torch.stack([p.abs()**2 for p in P]); Y = torch.stack([y.abs()**2 for y in ys])
    if variance == "band": S = S.mean(0, keepdim=True).expand_as(S)
    S = S + noise_rel*S.mean(); r = Y/S; N = Y.numel()
    if known_a: return r.sum() + torch.log(S).sum()
    return N*torch.log(r.mean()) + torch.log(S).sum()


# ----------------------------------------------------------------------------- driver: value and gradient w.r.t. phi.params
def _wedge_t(g, mics_t):
    """wedge columns for the torch path: fields at the mics are constants, the BC rows are evaluated at the DIFFERENTIABLE
    collocation points (lib/corner_basis_t.py); the corner position/angle are constants (see TorchPhi.geometry_t)."""
    ex = g.get("extra")
    if ex is None: return None
    from corner_basis_t import to_torch
    ext = to_torch(ex); return dict(obs=torch.as_tensor(ex.field(mics_t.detach().numpy())), gq=ext.grad(g["colt"]), col=ext.field(g["colt"]))


def _leaves(g, mics):
    Z = torch.as_tensor(g["Z"]).requires_grad_(True); col = torch.as_tensor(g["col"]).requires_grad_(True); n = torch.as_tensor(g["n"]).requires_grad_(True)
    ex = g["extra"]; W = None
    if ex is not None:
        W = dict(obs=torch.as_tensor(ex.field(mics)).requires_grad_(True), gq=torch.as_tensor(ex.grad(g["col"])).requires_grad_(True), col=torch.as_tensor(ex.field(g["col"])).requires_grad_(True))
    return Z, col, n, W


def _contract(leaves, g1, mics):
    """sum of grad . (sample_perturbed - sample) over Z, col, n and the wedge columns (complex: Re(conj(grad) . dW))."""
    Z, col, n, W = leaves; s = 0.0
    s += float((Z.grad*(torch.as_tensor(g1["Z"]) - Z.detach())).sum()) + float((col.grad*(torch.as_tensor(g1["col"]) - col.detach())).sum()) + float((n.grad*(torch.as_tensor(g1["n"]) - n.detach())).sum())
    if W is not None:
        ex = g1["extra"]; W1 = dict(obs=torch.as_tensor(ex.field(mics)), gq=torch.as_tensor(ex.grad(g1["col"])), col=torch.as_tensor(ex.field(g1["col"])))
        for key in W:
            if W[key].grad is not None: s += float(torch.real(W[key].grad.conj()*(W1[key] - W[key].detach())).sum())
    return s


def value_and_grad(phi, cfgs, mics, ys, beta_fn, obj="low", known_source=False, known_a=True, variance="band", s2="profile", fd_h=1e-5, split=None, sampling="fd"):
    """obj: "low" | "high" | "mix" (low below `split` Hz, high above).  Returns (value, grads like phi.params).
    beta_fn(col_np) -> complex torch (Nc,) built from tensors in phi.params (autograd); geometry params (phi.geom_params, default
    all) get the finite-difference-of-samples gradient; phi.frozen is switched on (continuous sampling).
    sampling="torch": analytic sampling map (phi.geometry_t, lib/tsampler.py) -> the whole gradient from one backward."""
    if phi.frozen is None: phi.frozen = {}
    for p in phi.params: p.requires_grad_(True)
    mics_t = torch.as_tensor(mics); src_t = torch.as_tensor(np.array([cfgs[0].src]))
    for p in phi.params: p.grad = None
    if sampling == "torch":
        geoms = [phi.geometry_t(c) for c in cfgs]; leaves = [(g["Zt"], g["colt"], g["nt"], _wedge_t(g, mics_t)) for g in geoms]
    else:
        geoms = [phi.geometry(c) for c in cfgs]; leaves = [_leaves(g, mics) for g in geoms]
    lo = [i for i, c in enumerate(cfgs) if obj == "low" or (obj == "mix" and c.f < split)]; hi = [i for i in range(len(cfgs)) if i not in lo]
    parts, P = [], []
    for i, (cfg, y, g, lv) in enumerate(zip(cfgs, ys, geoms, leaves)):
        bt = beta_fn(g["col"]); Z, col, n, W = lv; yt = torch.as_tensor(np.asarray(y))
        if i in lo: parts.append(nll_low_parts_t(cfg, mics_t, src_t, yt, Z, col, n, bt, W, known_source))
        else: P.append(bvp_field_t(cfg, mics_t, src_t, Z, col, n, bt, W))
    Lt = torch.zeros(())
    if parts: Lt = Lt + nll_low_t(parts, s2)
    if P: Lt = Lt + nll_high_t(P, [torch.as_tensor(np.asarray(ys[i])) for i in hi], variance, known_a=known_a)
    Lt.backward()
    grads = [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for p in phi.params]
    if sampling == "torch": return float(Lt.detach()), grads
    idxs = range(len(phi.params)) if phi.geom_params is None else phi.geom_params
    for pi in idxs:
        p = phi.params[pi]
        for flat in range(p.numel()):
            with torch.no_grad(): p.view(-1)[flat] += fd_h
            try: g1s = [phi.geometry(c) for c in cfgs]
            finally:
                with torch.no_grad(): p.view(-1)[flat] -= fd_h
            acc = 0.0
            for g, g1, lv in zip(geoms, g1s, leaves):
                if len(g1["Z"]) != len(g["Z"]) or len(g1["col"]) != len(g["col"]): continue
                acc += _contract(lv, g1, mics)
            grads[pi].view(-1)[flat] += acc/fd_h
    return float(Lt.detach()), grads

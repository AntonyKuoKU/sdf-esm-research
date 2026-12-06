# =============================================================================
# Likelihood-based objectives for the coarse identification (11/29, 先生の指示: 「低周波モデル・高周波モデルで尤度を算出」).
#
# LOW-frequency model (coherent, phase kept): y = A_obs c + n,  n ~ CN(0, s2 I).  The ESM coefficients c (equivalent sources,
#   wedge columns, direct-source strength) are NOT fitted but integrated out under the Gaussian prior that the boundary rows
#   define,  c ~ CN(0, Lam^-1),  Lam = w A_bc^H A_bc + lam I  (w, lam = the weights of the existing least-squares, so that the
#   MAP of this model is exactly the current fit).  Marginal:  y ~ CN(0, C),  C = s2 (A_obs Lam^-1 A_obs^H + I)  (M x M).
#   nll = y^H C^-1 y + log det C.  The log-det term penalises geometries whose prior lets the sources fit anything
#   ("Occam"); this is what the fit-type residual lacked in 5-3 (b).  s2 can be profiled out (common over the band).
#
# HIGH-frequency model (dephased, "MRI"): the phase of y_m(f) is treated as random,  y_m(f) ~ CN(0, a S_m(f)),  with the
#   variance S from the PREDICTION-type ESM (BC rows only, unit source; nothing fitted to the data):
#   S_m = mean over the band of |p_m^BVP(f)|^2 ("band") or per frequency ("perfreq").  nll = sum |y|^2/(a S) + sum log(a S),
#   a (unknown source power) profiled out.  Only energies enter; the geometry enters through where the energy goes.
# =============================================================================
import dataclasses
import numpy as np
import method_b_esm as b


def _field_cols(cfg, pts, g):
    Z, extra = g["Z"], g["extra"]; src = np.array([cfg.src])
    return np.concatenate([b.G(pts, Z, cfg.k)] + ([extra.field(pts)] if extra is not None else []) + [b.G(pts, src, cfg.k)], 1)


def _bc_block(cfg, g, beta_col):
    """unscaled BC rows  dp/dn - j k beta p  for every column (last column = direct source)."""
    Z, col, n, extra = g["Z"], g["col"], g["n"], g["extra"]; src = np.array([cfg.src]); cfg0 = dataclasses.replace(cfg, beta_imp=0.0); k = cfg.k
    A = np.concatenate([b.bc_rows(col, n, Z, cfg0)] + ([np.einsum('nbd,nd->nb', extra.grad(col), n)] if extra is not None else []) + [b.bc_rows(col, n, src, cfg0)], 1)
    if beta_col is not None: A = A - 1j*k*np.asarray(beta_col)[:, None]*_field_cols(cfg, col, g)
    return A


# ----------------------------------------------------------------------------- low: marginal likelihood
def nll_low_parts(cfg, mics, y, g, beta_col, w=None, lam=None, known_source=False):
    """returns (q, logdet, M) for ONE frequency with y normalised to unit mean power:
    q = (y-mu)^H Ct^-1 (y-mu),  logdet = log det Ct,  Ct = A_obs Lam^-1 A_obs^H + I  (the noise variance s2 factored out).
    w, lam default to the least-squares weights of diffesm.assemble/solve: w = (s_bc/s_obs)^2, lam = lam_reg/s_obs^2.
    known_source: the direct-source strength is known (= 1, as cfg.beta_true = 1 in the simulations): its column leaves the
    unknowns, the BC rows give the remaining coefficients a non-zero prior mean, and y has the mean mu = A_src + A_obs' mu_c."""
    A_obs = _field_cols(cfg, mics, g); A_bc = _bc_block(cfg, g, beta_col); M, Nc = len(mics), A_bc.shape[0]
    s_obs, s_bc = 1/np.sqrt(M), cfg.w_bc/(cfg.k0*np.sqrt(Nc))
    if w is None: w = (s_bc/s_obs)**2
    if lam is None: lam = cfg.lam_reg/s_obs**2
    sc = np.sqrt(np.mean(np.abs(y)**2)); yn = y/sc
    if known_source:
        a_obs, a_bc = A_obs[:, -1]/sc, A_bc[:, -1]/sc; A_obs, A_bc = A_obs[:, :-1], A_bc[:, :-1]
    Lam = w*(A_bc.conj().T @ A_bc) + lam*np.eye(A_bc.shape[1])
    L = np.linalg.cholesky(Lam); X = np.linalg.solve(L, A_obs.conj().T)                   # Lam^-1 = L^-H L^-1 -> A Lam^-1 A^H = X^H X
    if known_source:
        mu_c = -np.linalg.solve(L.conj().T, np.linalg.solve(L, w*(A_bc.conj().T @ a_bc)))   # prior mean from the BC rows with the unit source
        yn = yn - a_obs - A_obs @ mu_c
    Ct = X.conj().T @ X + np.eye(M); Lc = np.linalg.cholesky(Ct); z = np.linalg.solve(Lc, yn)
    return float(np.sum(np.abs(z)**2)), float(2*np.sum(np.log(np.real(np.diag(Lc))))), M


def nll_low(cfgs, mics, ys, geoms, beta_cols, s2="profile", w=None, lam=None, known_source=False):
    """band total.  s2 = "profile": common noise variance (relative to unit signal power) maximised out;
    or a number (e.g. 10**(-snr/10)).  Returns nll (nats, constants dropped) and the parts."""
    parts = [nll_low_parts(c, mics, y, g, bc, w, lam, known_source) for c, y, g, bc in zip(cfgs, ys, geoms, beta_cols)]
    q = sum(p[0] for p in parts); ld = sum(p[1] for p in parts); N = sum(p[2] for p in parts)
    if s2 == "profile": s2 = q/N
    return q/s2 + N*np.log(s2) + ld, dict(q=q, logdet=ld, N=N, s2=s2)


# ----------------------------------------------------------------------------- high: dephased likelihood on a BVP variance
def bvp_field(cfg, g, beta_col, pts):
    """prediction-type ESM: BC rows only, unit direct source.  p(pts) = F(pts) [c; 1]."""
    A = _bc_block(cfg, g, beta_col); Aq, rhs = A[:, :-1], -A[:, -1]; nq = Aq.shape[1]
    c, *_ = np.linalg.lstsq(np.vstack([Aq, np.sqrt(cfg.lam_reg)*np.eye(nq)]), np.concatenate([rhs, np.zeros(nq)]), rcond=None)
    return _field_cols(cfg, pts, g) @ np.concatenate([c, [1.0]])


def nll_high(cfgs, mics, ys, geoms, beta_cols, variance="band", noise_rel=1e-3, P=None, known_a=False):
    """ys: list of (M,) complex per frequency of the band.  variance: "band" (S_m = band mean of the BVP energy) or
    "perfreq".  noise_rel: additive floor relative to the mean S (observation noise).  known_a: the source power is known
    (a = 1; the absolute energy level then carries information, e.g. on the absorption); else a is profiled out and only
    the distribution of the energy over the microphones (and frequencies) counts.  Returns nll and parts."""
    if P is None: P = np.array([bvp_field(c, g, bc, mics) for c, g, bc in zip(cfgs, geoms, beta_cols)])      # (F,M)
    Y = np.abs(np.array(ys))**2; S = np.abs(P)**2
    if variance == "band": S = np.broadcast_to(np.mean(S, 0, keepdims=True), S.shape)
    S = S + noise_rel*np.mean(S)
    r = Y/S; N = Y.size
    if known_a: return float(np.sum(r)) + float(np.sum(np.log(S))), dict(a=1.0, N=N, P=P)
    a = float(np.mean(r))
    return N*np.log(a) + float(np.sum(np.log(S))), dict(a=a, N=N, P=P)

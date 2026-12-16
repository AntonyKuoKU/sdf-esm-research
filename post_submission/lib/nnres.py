# =============================================================================
# Neural residual for the IDENTIFICATION models of chapter 5 (12/09 directive: chapter 5 must use neural SDFs too).
#   phi(x) = phi_skeleton(x; theta) + g(x; theta) * psi(x; w),      psi = ResidualMLP
# The same hybrid recipe as the forward experiments (neural_sdf.SDFNet / hybrid_sdf.HybridSDF: positional encoding,
# smooth activation, residual on a CSG skeleton, corner gate), reduced to what the inverse problem can afford:
#   * float64 and plain tensors (TorchPhi params), so the analytic sampler (lib/tsampler.py) differentiates through it
#   * input = coordinates in the SKELETON FRAME (u in [-1, 1]^2 of the current rectangle / object), so the residual moves
#     with the walls (as the Gaussian centres of 5-4 (a) and the radial profile of 5-4 (b))
#   * positional encoding with `pe` octaves: finest wavelength = (frame size) / 2^(pe-1)  -> the "basis resolution" knob
#   * last layer initialised to EXACTLY zero (X3 lesson, 10/2026): the model starts as the skeleton
#   * tanh activations (C-infinity: the Newton projection needs grad phi with create_graph)
#   * output scale `s_out` (m) so that Adam steps of 1e-2 on the weights move the wall by centimetres
# Prior: pointwise Gaussian prior on psi at skeleton points (ResidualMLP.prior), the analogue of the N(0, prior_w^2)
# prior on the Gaussian / Fourier coefficients of the linear residuals.
# =============================================================================
import math
import torch


class ResidualMLP:
    """psi(u) for u (N,2) in the skeleton frame.  Parameters are a flat list of float64 leaf tensors (TorchPhi.params)."""
    def __init__(self, pe=5, width=32, depth=2, s_out=0.10, seed=0, zero_last=True, out="linear", a_max=0.40, b0=-4.0, a_min=0.20):
        """out: output map of the raw last-layer value h (zero at initialisation).
           linear  : psi = s_out h                              (unbounded; the 5-4 (d) default)
           tanh    : psi = a_max tanh(s_out h / a_max)          (|psi| < a_max, psi = 0 and slope s_out at h = 0)
           sigmoid : psi = a_max sigmoid(4 s_out h / a_max + b0) (0 < psi < a_max, one-sided; psi = a_max sigmoid(b0) at h = 0)
           Two-sided bounded maps, -a_min < psi < a_max (bumps up to a_max AND dents down to a_min; 5-4 (h)):
           sigmoid2: psi = R sigmoid(4 s_out h / R + c) - a_min,  R = a_max + a_min, c = logit(a_min / R)   (ONE shifted sigmoid:
                     psi = 0 exactly at h = 0, slope 4 s_out (a_min/R)(a_max/R) there -> an asymmetric tanh)
           dsig    : psi = a_max sigmoid(4 s_out h1 / a_max + b0) - a_min sigmoid(4 s_out h2 / a_min + b0)   (TWO output units, a bump
                     channel minus a dent channel; each keeps the saturated, slow start of the one-sided sigmoid;
                     psi = (a_max - a_min) sigmoid(b0) at h = 0)"""
        g = torch.Generator().manual_seed(seed)
        self.pe, self.width, self.depth, self.s_out = pe, width, depth, s_out; self.out, self.a_max, self.b0, self.a_min = out, a_max, b0, a_min
        d0 = 2 + 4*pe; dims = [d0] + [width]*depth + [2 if out == "dsig" else 1]; self.params = []
        for i in range(len(dims) - 1):
            fan_in = dims[i]
            W = torch.randn(dims[i + 1], fan_in, generator=g, dtype=torch.float64)/math.sqrt(fan_in)
            b = torch.zeros(dims[i + 1], dtype=torch.float64)
            if i == len(dims) - 2 and zero_last: W.zero_()
            self.params += [W, b]
        self.freqs = (2.0**torch.arange(pe, dtype=torch.float64))*math.pi

    def n_params(self): return sum(p.numel() for p in self.params)

    def encode(self, u):
        if self.pe == 0: return u
        uf = u[..., None]*self.freqs                                   # (N, 2, pe)
        return torch.cat([u, torch.sin(uf).flatten(-2), torch.cos(uf).flatten(-2)], -1)

    def __call__(self, u):
        h = self.encode(u); L = len(self.params)//2
        for i in range(L):
            W, b = self.params[2*i], self.params[2*i + 1]
            h = h @ W.T + b
            if i < L - 1: h = torch.tanh(h)
        if self.out == "dsig":
            h = self.s_out*h
            return self.a_max*torch.sigmoid(4.0*h[..., 0]/self.a_max + self.b0) - self.a_min*torch.sigmoid(4.0*h[..., 1]/self.a_min + self.b0)
        h = self.s_out*h.squeeze(-1)
        if self.out == "sigmoid2":
            R = self.a_max + self.a_min; return R*torch.sigmoid(4.0*h/R + math.log(self.a_min/self.a_max)) - self.a_min
        if self.out == "tanh": return self.a_max*torch.tanh(h/self.a_max)
        if self.out == "sigmoid": return self.a_max*torch.sigmoid(4.0*h/self.a_max + self.b0)
        return h

    def prior(self, u, std):
        """Gaussian prior sum psi(u_j)^2 / (2 std^2) on skeleton points u_j (N,2) -> scalar tensor"""
        return (self(u)**2).sum()/(2*std**2)


def smootherstep(t):
    t = torch.clamp(t, 0.0, 1.0); return t*t*t*(t*(6.0*t - 15.0) + 10.0)


def corner_gate(p, corners, r0, r_in=0.0):
    """C2 gate: EXACTLY 0 within r_in of every corner (K,2 tensor), rising to 1 at r0.  Explicit distances (torch.cdist
    backward is NaN at 0).  The dead zone r_in matters: the corner snapping of the sampler fits the two wall lines on
    windows 3-6 cm from the corner and accepts the intersection only if |phi| < 1e-7 there; a smootherstep gate without
    dead zone still leaves 1-6 % of the residual in those windows, the snap fails, and the theta gradient of the analytic
    sampler no longer matches the re-extracted samples (5-4 (d) gradcheck, 12/10)."""
    d = torch.sqrt(((p[:, None, :] - corners[None])**2).sum(-1) + 1e-14).min(dim=-1).values
    return smootherstep((d - r_in)/(r0 - r_in))


def warm_step_lambda(warmup, step_size, gamma):
    """lr multiplier for torch LambdaLR: linear warm-up over `warmup` iterations x StepLR(step_size, gamma).
    The warm-up matters because Adam is re-created at every stage: its first steps move EVERY weight by ~lr
    regardless of the gradient size, so the first function-space jump scales like s_out*lr*width (12/10 tuning:
    width 128 / lr 0.02 blew the residual up to 0.5 m at the start of the 500 Hz stage)."""
    return lambda it: min(1.0, (it + 1)/max(1, warmup))*gamma**(it//max(1, step_size))


class StepCap:
    """Trust region in FUNCTION space for the residual: cap max|delta psi| per optimiser step on reference points.
    before(u_ref) remembers psi and the weights; after() shrinks the parameter step linearly (twice if the
    network's nonlinearity makes the first shrink miss) so that max|psi_new - psi_old| <= cap (m).  Non-finite
    steps are rejected entirely.  Counts how often it had to act (n_capped / n)."""
    def __init__(self, net, cap): self.net, self.cap, self.n_capped, self.n = net, cap, 0, 0
    def before(self, u_ref):
        with torch.no_grad(): self.u = u_ref.detach().clone(); self.psi0 = self.net(self.u); self.p0 = [p.detach().clone() for p in self.net.params]
    def after(self):
        with torch.no_grad():
            d = float((self.net(self.u) - self.psi0).abs().max()); self.n += 1
            if math.isfinite(d) and d <= self.cap: return d, False
            for _ in range(2):
                a = 0.0 if not math.isfinite(d) else self.cap/d
                for p, q in zip(self.net.params, self.p0): p.copy_(q + a*(p - q))
                d = float((self.net(self.u) - self.psi0).abs().max())
                if d <= 1.2*self.cap: break
            self.n_capped += 1; return d, True

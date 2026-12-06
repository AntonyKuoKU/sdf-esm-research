# =============================================================================
# FEM ground truth for rooms without an analytic solution (e.g. L-shaped).
# Split  p = beta*G + p_r :  the reflected field p_r solves the HOMOGENEOUS
# Helmholtz equation with Neumann data  dp_r/dn = -beta dG/dn  on rigid walls
# (no point-source singularity inside the FEM).  Complex k as everywhere else.
#   weak form:  int grad u . grad v  -  k^2 int u v  =  int_Gamma v g
# Mesh: tensor grid aligned with the walls (exact boundary for axis-aligned
# rooms), quadratic triangles (P2).  Validated against the image-source
# solution on the shoebox (see validate_shoebox()).
# =============================================================================
import numpy as np
import scipy.sparse.linalg as spla
from skfem import MeshTri, ElementTriP2, Basis, FacetBasis, BilinearForm, LinearForm, asm
from skfem.helpers import dot, grad as fgrad

import method_b_esm as b


def tensor_mesh(Lx, Ly, h, cutout=None):
    """Triangulated tensor grid on [0,Lx]x[0,Ly]; elements whose centroid lies
    in cutout=(x>cx, y>cy) are removed (L-shaped room). Grid lines must pass
    through cx, cy -> choose h dividing them."""
    x = np.linspace(0, Lx, int(round(Lx/h)) + 1)
    y = np.linspace(0, Ly, int(round(Ly/h)) + 1)
    m = MeshTri.init_tensor(x, y)
    if cutout is not None:
        cx, cy = cutout
        c = m.p[:, m.t].mean(axis=1)
        m = m.remove_elements(np.where((c[0] > cx + 1e-9) & (c[1] > cy + 1e-9))[0])
    return m


class FemRoom:
    def __init__(self, mesh, k, src, beta=1.0+0j, elem=None, beta_imp=0.0):
        """beta_imp: specific wall admittance (>0 absorbing); BC  dp/dn - i k beta_imp p = 0
        (0 = rigid).  Applied to the TOTAL field, so the reflected part gets
        Robin data  dp_r/dn - i k b p_r = -beta (dG/dn - i k b G)."""
        self.mesh, self.k, self.src, self.beta = mesh, k, np.asarray(src, float), beta
        self.beta_imp = beta_imp
        elem = elem or ElementTriP2()
        self.basis = Basis(mesh, elem)
        fb = FacetBasis(mesh, elem)
        K = asm(BilinearForm(lambda u, v, w: dot(fgrad(u), fgrad(v))), self.basis)
        M = asm(BilinearForm(lambda u, v, w: u*v), self.basis)
        src2 = self.src[None, :]

        has_imp = callable(beta_imp) or beta_imp != 0.0
        def bfun(w):                    # admittance at facet quadrature points (scalar, or callable beta(x) -> (n,), complex allowed)
            if not callable(beta_imp): return beta_imp
            x = np.stack([w.x[0].ravel(), w.x[1].ravel()], 1); return np.asarray(beta_imp(x)).reshape(w.x[0].shape)

        def g(w):                       # Robin data  -beta (dG/dn - i k b G)
            x = np.stack([w.x[0].ravel(), w.x[1].ravel()], 1)
            n = np.stack([w.n[0].ravel(), w.n[1].ravel()], 1)
            dG = np.einsum('nd,nd->n', b.gradG(x, src2, k)[:, 0, :], n)
            val = -beta*dG
            if has_imp:
                val = val + beta*1j*k*(np.ravel(bfun(w)) if callable(beta_imp) else beta_imp)*b.G(x, src2, k)[:, 0]
            return val.reshape(w.x[0].shape)
        br = asm(LinearForm(lambda v, w: v*np.real(g(w))), fb)
        bi = asm(LinearForm(lambda v, w: v*np.imag(g(w))), fb)
        A = (K - k**2*M).tocsc().astype(complex)
        if has_imp:                     # boundary mass term from  dp_r/dn = g + i k b p_r  (b complex: real/imag parts)
            Mbr = asm(BilinearForm(lambda u, v, w: np.real(bfun(w))*u*v), fb)
            Mbi = asm(BilinearForm(lambda u, v, w: np.imag(bfun(w))*u*v), fb)
            A = A - 1j*k*(Mbr.tocsc() + 1j*Mbi.tocsc())
        self.u = spla.spsolve(A, br + 1j*bi)
        self.ndof = A.shape[0]

    def reflected(self, pts):
        """p_r at interior points (N,2)."""
        P = self.basis.probes(np.asarray(pts, float).T)
        return P @ self.u

    def total(self, pts):
        return self.beta*b.G(pts, self.src[None, :], self.k)[:, 0] + self.reflected(pts)


def validate_shoebox(cfg, h, elem=None):
    """FEM vs image-source GT on the shoebox: returns NMSE [dB] of the
    reflected field on the standard evaluation grid."""
    mesh = tensor_mesh(cfg.Lx, cfg.Ly, h)
    fem = FemRoom(mesh, cfg.k, cfg.src, cfg.beta_true, elem)
    pts, _ = b.eval_grid(cfg)
    inner = (pts[:, 0] > 0) & (pts[:, 0] < cfg.Lx) & (pts[:, 1] > 0) & (pts[:, 1] < cfg.Ly)
    pts = pts[inner]
    p_img = b.gt_total(pts, cfg) - cfg.beta_true*b.G(pts, np.array([cfg.src]), cfg.k)[:, 0]
    p_fem = fem.reflected(pts)
    return b.nmse_db(p_fem, p_img), fem.ndof

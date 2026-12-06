# =============================================================================
# Rooms with non-CSG features for the hybrid parameterisation (and later stage 3):
#   CSG skeleton (sharp corners) + a smooth, compactly supported wall bump.
#   * outline      : dense closed polyline (5 mm chords on the bump)
#   * "true" SDF   : exact signed distance to that polyline (PolygonSDF)
#   * FEM mesh     : gmsh on the same polyline (boundary-conforming, size h)
#   * CSG skeleton : numpy + torch versions of the same CSG (for the hybrid model)
# =============================================================================
import numpy as np
from scipy.spatial import cKDTree
from matplotlib.path import Path as MplPath
from skfem import MeshTri


def bump_profile(u, a):
    """C-infinity compactly supported bump: a*exp(1 - 1/(1-u^2)) for |u|<1, 0 elsewhere."""
    u = np.asarray(u, float); out = np.zeros_like(u); m = np.abs(u) < 1
    out[m] = a*np.exp(1.0 - 1.0/(1.0 - u[m]**2))
    return out


class PolygonSDF:
    """Exact signed distance to a dense closed polyline (negative inside), optionally with holes.
    Nearest segment found via a KD-tree on the vertices (dense sampling => exact)."""
    def __init__(self, verts, ds=0.005, holes=()):
        loops = [np.asarray(verts, float)] + [np.asarray(h, float) for h in holes]
        loops = [v[:-1] if np.linalg.norm(v[0] - v[-1]) < 1e-12 else v for v in loops]
        self.path = MplPath(loops[0]); self.hole_paths = [MplPath(v) for v in loops[1:]]
        # densify every edge to <= ds so that the nearest vertex always lies on the nearest segment
        A, B = [], []
        for v in loops:
            dense = []
            for a, b_ in zip(v, np.roll(v, -1, axis=0)):
                n = max(int(np.ceil(np.linalg.norm(b_ - a)/ds)), 1)
                dense.append(a + (b_ - a)[None]*np.arange(n)[:, None]/n)
            d = np.vstack(dense); A.append(d); B.append(np.roll(d, -1, axis=0))
        self.seg_a = np.vstack(A); self.seg_b = np.vstack(B)
        self.v = self.seg_a; self.n = len(self.v); self.tree = cKDTree(self.v)
        # segment index neighbours must stay within a loop: build explicit prev/next index maps
        idx = np.arange(self.n); self.prev = idx.copy(); self.next = idx.copy(); o = 0
        for d in A:
            m = len(d); r = np.arange(o, o + m); self.prev[r] = o + (np.arange(m) - 1) % m; self.next[r] = o + (np.arange(m) + 1) % m; o += m
    def __call__(self, pts, k=8):
        p = np.atleast_2d(np.asarray(pts, float))
        _, idx = self.tree.query(p, k=k)                       # candidate vertices
        cand = np.concatenate([idx, self.prev[idx], self.next[idx]], axis=1)   # adjacent segments
        a = self.seg_a[cand]; b = self.seg_b[cand]              # (N, 3k, 2)
        ab = b - a; ap = p[:, None, :] - a
        t = np.clip(np.sum(ap*ab, -1) / np.maximum(np.sum(ab*ab, -1), 1e-30), 0, 1)
        d = np.linalg.norm(ap - t[..., None]*ab, axis=-1).min(1)
        inside = self.path.contains_points(p)
        for hp in self.hole_paths: inside &= ~hp.contains_points(p)
        return np.where(inside, -d, d)


def lroom_bump_outline(Lx=4.0, Ly=6.0, cx=2.0, cy=3.0, x0=2.8, a=0.10, W=0.40, ds=0.005):
    """L-room [0,Lx]x[0,Ly] minus {x>cx, y>cy}, with a bump of height a (into the room if a>0)
    and half-width W centred at x0 on the bottom wall y=0. CCW outline starting at (0,0)."""
    xs = np.arange(x0 - W, x0 + W + ds/2, ds)
    bump = np.stack([xs, bump_profile((xs - x0)/W, a)], 1)
    pts = [np.array([[0.0, 0.0]]), bump, np.array([[Lx, 0.0], [Lx, cy], [cx, cy], [cx, Ly], [0.0, Ly]])]
    v = np.vstack(pts)
    keep = np.r_[True, np.linalg.norm(np.diff(v, axis=0), axis=1) > 1e-9]
    return v[keep]


def decimate_polyline(v, min_step, min_turn_deg=5.0):
    """Keep a vertex if it is >= min_step from the last kept one or the polyline turns by more
    than min_turn_deg there (corners are always kept). Prevents gmsh from refining to a 5 mm outline."""
    v = np.asarray(v, float); n = len(v)
    t_in = v - np.roll(v, 1, axis=0); t_out = np.roll(v, -1, axis=0) - v
    ang = np.degrees(np.arccos(np.clip(np.sum(t_in*t_out, 1)/np.maximum(np.linalg.norm(t_in, axis=1)*np.linalg.norm(t_out, axis=1), 1e-30), -1, 1)))
    keep = [0]; last = v[0]
    for i in range(1, n):
        if ang[i] > min_turn_deg or np.linalg.norm(v[i] - last) >= min_step:
            keep.append(i); last = v[i]
    return v[keep]


def gmsh_polyline_mesh(verts, h, holes=()):
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    loops = []
    for vv in [verts] + list(holes):
        v = np.asarray(vv, float)
        if np.linalg.norm(v[0] - v[-1]) < 1e-12: v = v[:-1]
        v = decimate_polyline(v, 0.6*h)
        P = [gmsh.model.occ.addPoint(x, y, 0.0, h) for x, y in v]
        L = [gmsh.model.occ.addLine(P[i], P[(i + 1) % len(P)]) for i in range(len(P))]
        loops.append(gmsh.model.occ.addCurveLoop(L))
    gmsh.model.occ.addPlaneSurface(loops)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", h); gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    p = np.array(coords).reshape(-1, 3)[:, :2]
    _, elts, nodes = gmsh.model.mesh.getElements(2)
    t = np.array(nodes[0]).reshape(-1, 3) - 1
    remap = {tag: i for i, tag in enumerate(tags)}
    t = np.vectorize(lambda x: remap[x + 1])(t)
    gmsh.finalize()
    return MeshTri(p.T.copy(), t.T.copy())


# --- CSG skeleton of the L-room: numpy (geometry_sdf) and torch (hybrid model) ---------
def csg_lroom_torch(Lx=4.0, Ly=6.0, cx=2.0, cy=3.0):
    import torch
    def box(p, x0, y0, x1, y1):
        c = torch.tensor([(x0+x1)/2, (y0+y1)/2], dtype=p.dtype); hh = torch.tensor([(x1-x0)/2, (y1-y0)/2], dtype=p.dtype)
        q = (p - c).abs() - hh
        return torch.clamp(q, min=0).norm(dim=-1) + torch.clamp(torch.maximum(q[..., 0], q[..., 1]), max=0)
    return lambda p: torch.minimum(box(p, 0, 0, Lx, cy), box(p, 0, 0, cx, Ly))


def make_lroom_bump(x0=2.8, a=0.10, W=0.40, Lx=4.0, Ly=6.0, cx=2.0, cy=3.0):
    """Room dict in the style of method_b_anyroom.ROOMS plus skeleton info."""
    from geometry_sdf import sdf_lroom
    outline = lroom_bump_outline(Lx, Ly, cx, cy, x0, a, W)
    corners = np.array([[0, 0], [Lx, 0], [Lx, cy], [cx, cy], [cx, Ly], [0, Ly]], float)
    return dict(name=f"lroom_bump_x{x0}_a{a}_W{W}", sdf=lambda: PolygonSDF(outline), bbox=(0, 0, Lx, Ly), src=(1.3, 2.1),
                mesh=lambda h: gmsh_polyline_mesh(outline, h), outline=outline,
                csg=lambda: sdf_lroom(Lx, Ly, cx, cy), csg_torch=lambda: csg_lroom_torch(Lx, Ly, cx, cy), csg_corners=corners,
                bump=dict(x0=x0, a=a, W=W))


# =============================================================================
# More shapes for the "arbitrary shape" gallery. All share: 1 kHz defaults, src (1.3, 2.1).
# =============================================================================
def _box_torch(Lx, Ly, x0=0.0, y0=0.0):
    import torch
    def box(p):
        c = torch.tensor([x0 + Lx/2, y0 + Ly/2], dtype=p.dtype); hh = torch.tensor([Lx/2, Ly/2], dtype=p.dtype)
        q = (p - c).abs() - hh
        return torch.clamp(q, min=0).norm(dim=-1) + torch.clamp(torch.maximum(q[..., 0], q[..., 1]), max=0)
    return box


def make_curved_room(Lx=4.0, Ly=6.0, bow=-0.15, amp=(0.08, 0.05, 0.03), ds=0.005):
    """Shoebox whose left wall bows outward (sin^2 envelope, flat at the corners) and whose
    right wall is a smooth free-form curve (three sinusoids under a sin^2 envelope)."""
    t = np.arange(0, 1 + 1e-9, ds/Ly); env = np.sin(np.pi*t)**2
    left = np.stack([bow*env, (1 - t)*Ly], 1)                                   # (0,Ly) -> (0,0), x<0 = outward
    dev = env*(amp[0]*np.sin(2*np.pi*1.5*t + 0.4) + amp[1]*np.sin(2*np.pi*3.2*t + 1.3) + amp[2]*np.sin(2*np.pi*5.1*t + 2.2))
    right = np.stack([Lx - dev, t*Ly], 1)                                        # (Lx,0) -> (Lx,Ly), dev>0 = into room
    outline = np.vstack([[0.0, 0.0], right[1:-1], [Lx, Ly], left[1:-1]])
    outline = outline[np.r_[True, np.linalg.norm(np.diff(outline, axis=0), axis=1) > 1e-9]]
    from geometry_sdf import sdf_shoebox
    corners = np.array([[0, 0], [Lx, 0], [Lx, Ly], [0, Ly]], float)
    return dict(name=f"curved_bow{bow}_amp{amp[0]}", sdf=lambda: PolygonSDF(outline), bbox=(min(bow, 0) - 0.05, 0, Lx + 0.2, Ly), src=(1.3, 2.1),
                mesh=lambda h: gmsh_polyline_mesh(outline, h), outline=outline, holes=[],
                csg=lambda: sdf_shoebox(Lx, Ly), csg_torch=lambda: _box_torch(Lx, Ly), csg_corners=corners, true_corners=[])


def make_star_pillar_room(Lx=4.0, Ly=6.0, cx=2.6, cy=3.8, r0=0.35, a3=0.08, a5=0.05, ds=0.005):
    """Shoebox with a smooth star-shaped pillar r(th) = r0 + a3 cos 3th + a5 sin 5th.
    The skeleton is the box only: the pillar must be created entirely by the residual."""
    outline = np.array([[0, 0], [Lx, 0], [Lx, Ly], [0, Ly]], float)
    th = np.arange(0, 2*np.pi, ds/r0); r = r0 + a3*np.cos(3*th) + a5*np.sin(5*th)
    hole = np.stack([cx + r*np.cos(th), cy + r*np.sin(th)], 1)[::-1]            # CW (hole)
    from geometry_sdf import sdf_shoebox
    corners = np.array([[0, 0], [Lx, 0], [Lx, Ly], [0, Ly]], float)
    return dict(name=f"starpillar_r{r0}_a{a3}_{a5}", sdf=lambda: PolygonSDF(outline, holes=[hole]), bbox=(0, 0, Lx, Ly), src=(1.3, 2.1),
                mesh=lambda h: gmsh_polyline_mesh(outline, h, holes=[hole]), outline=outline, holes=[hole],
                csg=lambda: sdf_shoebox(Lx, Ly), csg_torch=lambda: _box_torch(Lx, Ly), csg_corners=corners, true_corners=[])


def make_lroom_wrong_skeleton(scale=1.10, Lx=4.0, Ly=6.0, cx=2.0, cy=3.0):
    """True room = exact L-room; skeleton = L-room with every dimension scaled by `scale`
    (rough dimensions off by 10 %). Tests what the residual must do when the skeleton is wrong."""
    outline = np.array([[0, 0], [Lx, 0], [Lx, cy], [cx, cy], [cx, Ly], [0, Ly]], float)
    from geometry_sdf import sdf_lroom
    sL = (Lx*scale, Ly*scale, cx*scale, cy*scale)
    corners = np.array([[0, 0], [sL[0], 0], [sL[0], sL[3]], [sL[2], sL[3]], [sL[2], sL[1]], [0, sL[1]]], float)
    return dict(name=f"lroom_skel{scale}", sdf=lambda: PolygonSDF(outline), bbox=(0, 0, Lx*scale, Ly*scale), src=(1.3, 2.1),
                mesh=lambda h: gmsh_polyline_mesh(outline, h), outline=outline, holes=[],
                csg=lambda: sdf_lroom(*sL), csg_torch=lambda: csg_lroom_torch(*sL), csg_corners=corners, true_corners=[((cx, cy), 270.0)])


ROOM_MAKERS = {"lroom_bump": lambda: make_lroom_bump(), "curved": make_curved_room, "starpillar": make_star_pillar_room,
               "starpillar_soft": lambda: make_star_pillar_room(a3=0.05, a5=0.0),
               "starpillar_big": lambda: make_star_pillar_room(r0=0.45, a3=0.04, a5=0.0),
               "starpillar_big2": lambda: make_star_pillar_room(r0=0.50, a3=0.05, a5=0.0), "lroom_skel": make_lroom_wrong_skeleton}

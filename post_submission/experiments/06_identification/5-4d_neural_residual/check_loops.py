"""Count the pieces of the zero level set of a saved neural-residual bump run (cavities / detached bumps / bubbles).
usage: python check_loops.py ident_bump_nn_a30.json [...]   -> pieces and the bounding boxes of the extra loops"""
import json, sys, pathlib, numpy as np, torch
sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))
from nnres import ResidualMLP, corner_gate
from diffesm import box_sdf_t
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def pieces(d):
    a = d["args"]; th = torch.tensor(d["theta"])
    net = ResidualMLP(pe=a["pe"], width=a["width"], depth=a["depth"], s_out=a["s_out"], seed=a["seed"])
    for p, v in zip(net.params, d["net_params"]): p.data = torch.tensor(v, dtype=torch.float64)
    corners = torch.stack([torch.stack([th[i], th[j]]) for i, j in ((0, 1), (2, 1), (2, 3), (0, 3))])
    c = torch.stack([(th[0] + th[2])/2, (th[1] + th[3])/2]); h = torch.stack([(th[2] - th[0])/2, (th[3] - th[1])/2])
    xs = np.linspace(-0.2, 5.2, 1081); ys = np.linspace(-0.2, 4.2, 881); X, Y = np.meshgrid(xs, ys)
    P = torch.tensor(np.stack([X.ravel(), Y.ravel()], 1))
    with torch.no_grad(): phi = box_sdf_t(P, th[0], th[1], th[2], th[3]) + corner_gate(P, corners, a["r0"], a["r_in"])*net((P - c)/h)
    segs = sorted(plt.contour(X, Y, phi.numpy().reshape(X.shape), levels=[0.0]).allsegs[0], key=len, reverse=True); plt.close("all")
    return len(segs), [(len(s), np.round([s[:, 0].min(), s[:, 0].max(), s[:, 1].min(), s[:, 1].max()], 2).tolist()) for s in segs[1:]]
if __name__ == "__main__":
    for f in sys.argv[1:]:
        n, extra = pieces(json.load(open(f))); print(f"{f:34s} pieces {n}", ("extra loops (npts, [xmin xmax ymin ymax]): " + str(extra[:4])) if n > 1 else "")

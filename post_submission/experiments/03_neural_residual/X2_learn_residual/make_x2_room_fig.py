# X2 whole-room figure: what the neural residual psi did over the ENTIRE room (not just the bump), from the saved nets.
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, numpy as np, sys, torch
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from rooms_hybrid import make_lroom_bump, lroom_bump_outline, PolygonSDF
from hybrid_sdf import HybridSDF
from geometry_sdf_proj import SDFGeometryProj
from diffesm import lroom_sdf_t, TorchPhi
for f in ("Hiragino Sans", "PingFang TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"; C_T, C_NN, C_SK = "#1baf7a", "#e34948", "#9a9892"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})

RT = make_lroom_bump(x0=2.8, a=0.10, W=0.40); bbox = RT["bbox"]; outline = RT["outline"]; sdf_true = PolygonSDF(outline)
lo = np.array(bbox[:2]) - 0.5; hi = np.array(bbox[2:]) + 0.5; center = (lo + hi)/2; scale = float(np.linalg.norm(hi - lo)/2); ctr = torch.as_tensor(center)
csg = lambda p: lroom_sdf_t(p, torch.tensor(4.0), torch.tensor(6.0), torch.tensor(2.0), torch.tensor(3.0))

def load(seed, width=64, pe=4, r0=0.15):
    net = HybridSDF(csg, RT["csg_corners"], center, scale, r0=r0, width=width, gate=True, pe=pe).double()
    net.load_state_dict(torch.load(HERE/f"x2_net_seed{seed}.pt")); net.eval()
    phi_fn = lambda x: net((x - ctr)/scale)*scale
    res_fn = lambda x: net.residual((torch.as_tensor(x) - ctr)/scale).detach().numpy()*scale
    return TorchPhi(phi_fn, list(net.net.parameters()), bbox), res_fn

# dense true outline with arc length, and projection of each outline point onto the learned zero set
def densify(V, h=0.01):
    out = []
    for a, b in zip(V, np.roll(V, -1, axis=0)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a)/h))); out.append(a + (b - a)*np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(out)
P = densify(outline); seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1); s_arc = np.concatenate([[0], np.cumsum(seg)[:-1]])
Ps, ss = P, s_arc
corners = np.array([[0, 0], [4, 0], [4, 3], [2, 3], [2, 6], [0, 6]], float)
s_corner = [ss[np.argmin(np.linalg.norm(Ps - c, axis=1))] for c in corners]
wall_names = ["底壁（凸部あり）", "右壁", "段の天井", "段の壁", "上壁", "左壁"]

seeds = [0, 1, 2]; dev = {}; zero_sets = {}; res_fields = {}
gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 420)); G = np.stack([gx.ravel(), gy.ravel()], 1)
for sd in seeds:
    phi, res_fn = load(sd)
    g = SDFGeometryProj(phi.sdf, bbox, grad_fn=phi.grad); Pp, _ = g.project(Ps.copy(), 0.0)
    d = np.linalg.norm(Pp - Ps, axis=1)*np.sign(-sdf_true(Pp))        # + = learned wall moved into the room
    dev[sd] = d*1e3; zero_sets[sd] = phi.sdf(G).reshape(gx.shape); res_fields[sd] = res_fn(G).reshape(gx.shape)
    print(f"seed {sd}: whole-perimeter |dev| rms {np.sqrt(np.mean(d**2))*1e3:.2f} mm, max {np.abs(d).max()*1e3:.1f} mm; "
          + ", ".join(f"{wall_names[i]} {np.sqrt(np.mean(d[(ss>=s_corner[i])&(ss<(s_corner[i+1] if i<5 else 1e9))]**2))*1e3:.1f}" for i in range(6)))

fig = plt.figure(figsize=(17, 9.6), facecolor=BG); gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.25], height_ratios=[1, 1], hspace=0.32, wspace=0.28)
# (a) whole room: learned zero sets vs truth, with gate discs
ax = fig.add_subplot(gs[:, 0]); ax.set_facecolor(BG); ax.set_aspect("equal")
ax.plot(*np.vstack([outline, outline[:1]]).T, color=C_T, lw=3, label="真の壁（L 字 ＋ 凸部）")
for sd in seeds: ax.contour(gx, gy, zero_sets[sd], levels=[0.0], colors=[C_NN], linewidths=1.3, alpha=0.8)
ax.plot([], [], color=C_NN, lw=1.3, label="学習した φ = 0（3 配置）")
for c in corners: ax.add_patch(plt.Circle(c, 0.15, fc="none", ec=C_SK, ls="--", lw=1.0))
ax.plot([], [], color=C_SK, ls="--", lw=1, label="ゲート（角 15 cm：残差 = 0）")
ax.plot(*RT["src"], marker="*", color="#2a78d6", ms=14, ls="none", label="音源")
ax.set_xlim(-0.3, 4.3); ax.set_ylim(-0.3, 6.3); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(loc="upper right", fontsize=9.5, frameon=False)
ax.set_title("(a) 部屋全体：学習した零等値面 vs 真の壁", loc="left")
# (b) residual field |psi| over the room for seed 0
ax = fig.add_subplot(gs[0, 1]); ax.set_facecolor(BG); ax.set_aspect("equal")
R = np.abs(res_fields[0])*1e3; im = ax.pcolormesh(gx, gy, R, cmap="magma_r", vmin=0, vmax=max(20, np.percentile(R, 99)), shading="auto")
ax.plot(*np.vstack([outline, outline[:1]]).T, color=C_T, lw=1.5); fig.colorbar(im, ax=ax, label="|ゲート × 残差 ψ| (mm)", shrink=0.9)
ax.set_xlim(-0.3, 4.3); ax.set_ylim(-0.3, 6.3); ax.set_title("(b) 残差 ψ の大きさ（配置 0）", loc="left"); ax.set_xlabel("x (m)")
# (c) zoom on bump
ax = fig.add_subplot(gs[1, 1]); ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax.plot(*np.vstack([outline, outline[:1]]).T, color=C_T, lw=3)
for sd in seeds: ax.contour(gx, gy, zero_sets[sd], levels=[0.0], colors=[C_NN], linewidths=1.3, alpha=0.85)
ax.set_xlim(1.8, 3.8); ax.set_ylim(-0.08, 0.3); ax.set_aspect("equal"); ax.set_title("(c) 凸部の拡大", loc="left"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
# (d) deviation along the whole perimeter
ax = fig.add_subplot(gs[:, 2]); ax.set_facecolor(BG); ax.grid(True, color=GRID); ax.set_axisbelow(True)
for sd in seeds: ax.plot(ss, dev[sd], color=C_NN, lw=1.2, alpha=0.8, label="学習した壁 − 真の壁（3 配置）" if sd == 0 else None)
ax.axhline(0, color=C_T, lw=2, label="真の壁")
for i, sc in enumerate(s_corner):
    ax.axvline(sc, color=C_SK, ls=":", lw=1); ax.text(sc + 0.05, ax.get_ylim()[1]*0.0 + 1, "", fontsize=8)
ylim = max(5, np.abs(np.concatenate(list(dev.values()))).max()*1.1); ax.set_ylim(-ylim, ylim)
for i in range(6):
    s_mid = 0.5*(s_corner[i] + (s_corner[i+1] if i < 5 else ss[-1] + seg[-1])); ax.text(s_mid, ylim*(0.93 if i % 2 == 0 else 0.84), wall_names[i], ha="center", fontsize=9, color=INK2)
ax.axvspan(2.4, 3.2, color=C_T, alpha=0.08); ax.text(2.8, -ylim*0.9, "凸部", ha="center", fontsize=9, color=C_T)
ax.set_xlabel("壁に沿った弧長 s (m)，(0,0) から反時計回り"); ax.set_ylabel("ずれ (mm)，＋ = 室内側"); ax.legend(loc="lower right", fontsize=9.5, frameon=False)
ax.set_title("(d) 周囲全体の壁のずれ", loc="left")
fig.suptitle("X2：神経残差 ψ は部屋全体で定義され，角のゲート以外は全周で自由。マイク観測だけから学習した結果：凸部の外側にも 1〜5 mm の波打ちが残る", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.savefig(HERE/"fig_x2_room.png", dpi=160, bbox_inches="tight", facecolor=BG); print("saved fig_x2_room.png")

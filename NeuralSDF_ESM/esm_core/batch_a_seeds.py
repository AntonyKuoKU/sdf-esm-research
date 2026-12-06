# =============================================================================
# Batch runner: Method A (PINN) multi-seed estimation runs + same-seed Method B
# reference, for the ICASSP table.   (item 1 of the to-do; item 2 = pass
# several --lam_bcs)
#
# Grid = seeds x losses x Ms x lam_bcs.  Each config is one JSON line in
# results/<shard>.jsonl; finished configs are skipped on restart (resumable).
#
# Lab GPU, single process:
#   python batch_a_seeds.py --device cuda
# Several processes sharing one GPU (4 shards, run concurrently):
#   for i in 0 1 2 3; do python batch_a_seeds.py --device cuda --shard $i/4 & done; wait
# Aggregate (table + figure) when done:
#   python batch_a_seeds.py --aggregate
#
# Deps: numpy scipy matplotlib torch   (files: method_b_esm.py, method_a_pinn.py)
# =============================================================================
import argparse, dataclasses, itertools, json, time
from pathlib import Path
import numpy as np

RES = Path("results"); RES.mkdir(exist_ok=True)


def config_grid(args):
    grid = list(itertools.product(args.losses, args.Ms, args.lam_bcs, args.seeds))
    i, n = map(int, args.shard.split("/"))
    return [g for j, g in enumerate(grid) if j % n == i]


def key(loss, M, lam_bc, seed):
    return f"loss{loss:g}_M{M}_lambc{lam_bc:g}_seed{seed}"


def done_keys():
    ks = set()
    for fp in RES.glob("*.jsonl"):
        for line in fp.read_text().splitlines():
            if line.strip():
                ks.add(json.loads(line)["key"])
    return ks


def run_grid(args):
    import torch
    import method_b_esm as b
    import method_a_pinn as a
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    out_fp = RES / f"shard{args.shard.replace('/', 'of')}.jsonl"
    finished = done_keys()
    todo = [g for g in config_grid(args) if key(*g) not in finished]
    print(f"[shard {args.shard}] {len(todo)} configs to run "
          f"({len(finished)} already done overall)", flush=True)

    for loss, M, lam_bc, seed in todo:
        k = key(loss, M, lam_bc, seed)
        cfg = dataclasses.replace(b.Config(), loss=loss, M=M, seed=seed)
        # --- Method B, same seed / mics / noise (milliseconds) ---------------
        mB = b.run(cfg, verbose=False, make_plots=False)
        # --- Method A ---------------------------------------------------------
        pc = a.PinnConfig(iters=args.iters, lbfgs_iters=args.lbfgs,
                          lam_pde=args.lam_pde, lam_bc=lam_bc,
                          wall_frac=args.wall_frac, width=args.width,
                          depth=args.depth, device=args.device,
                          dtype=args.dtype, seed=seed, save=False,
                          log_every=max(args.iters // 4, 1))
        t0 = time.time()
        mA = a.run(cfg, pc, verbose=args.verbose, make_plots=False, tag="")
        rec = {"key": k, "loss": loss, "M": M, "lam_bc": lam_bc, "seed": seed,
               "A": {m: float(mA[m]) for m in
                     ("NMSE_total_dB", "NMSE_refl_dB", "beta_err", "BC_res_est", "train_s")},
               "B": {m: float(mB[m]) for m in
                     ("NMSE_total_dB", "NMSE_refl_dB", "beta_err", "BC_res_est")},
               "pc": dataclasses.asdict(pc), "wall_s": time.time() - t0}
        with out_fp.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  {k:32s}  A: refl={mA['NMSE_refl_dB']:7.2f} tot={mA['NMSE_total_dB']:7.2f} "
              f"beta_err={mA['beta_err']:.3f}   B: refl={mB['NMSE_refl_dB']:7.2f} "
              f"tot={mB['NMSE_total_dB']:7.2f} beta_err={mB['beta_err']:.3f}   "
              f"[{rec['wall_s']:.0f}s]", flush=True)


def aggregate(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = []
    for fp in RES.glob("*.jsonl"):
        recs += [json.loads(l) for l in fp.read_text().splitlines() if l.strip()]
    if not recs:
        raise SystemExit("no results yet")
    groups = {}
    for r in recs:
        groups.setdefault((r["loss"], r["M"], r["lam_bc"]), []).append(r)

    def stat(v):
        v = np.asarray(v)
        return f"{np.median(v):7.2f} [{v.min():6.1f},{v.max():6.1f}]"

    def stat_b(v):
        v = np.asarray(v)
        return f"{np.median(v):.3f} [{v.min():.3f},{v.max():.3f}]"

    print(f"{'loss':>5} {'M':>3} {'lam_bc':>6} {'n':>2} | "
          f"{'A NMSE_refl med [min,max]':>26} {'A NMSE_tot':>26} {'A beta_err':>22} | "
          f"{'B NMSE_refl':>26} {'B NMSE_tot':>26} {'B beta_err':>22}")
    rows = []
    for (loss, M, lam), rs in sorted(groups.items()):
        A = {m: [r["A"][m] for r in rs] for m in ("NMSE_refl_dB", "NMSE_total_dB", "beta_err")}
        B = {m: [r["B"][m] for r in rs] for m in ("NMSE_refl_dB", "NMSE_total_dB", "beta_err")}
        print(f"{loss:5g} {M:3d} {lam:6g} {len(rs):2d} | "
              f"{stat(A['NMSE_refl_dB'])} {stat(A['NMSE_total_dB'])} {stat_b(A['beta_err']):>22} | "
              f"{stat(B['NMSE_refl_dB'])} {stat(B['NMSE_total_dB'])} {stat_b(B['beta_err']):>22}")
        rows.append((loss, M, lam, A, B))
    (RES / "summary.json").write_text(json.dumps(
        [{"loss": l, "M": M, "lam_bc": lam, "A": A, "B": B} for l, M, lam, A, B in rows], indent=1))

    # figure: NMSE_refl vs M, one panel per loss, A and B, seeds as dots
    losses = sorted({r["loss"] for r in recs})
    lam_main = sorted({r["lam_bc"] for r in recs})[0]
    fig, axes = plt.subplots(1, len(losses), figsize=(5.2*len(losses), 4.2),
                             squeeze=False, constrained_layout=True)
    for ax, loss in zip(axes[0], losses):
        for meth, c, lbl in (("A", "tab:red", "Method A: PINN"), ("B", "tab:blue", "Method B: ESM")):
            Ms = sorted({r["M"] for r in recs if r["loss"] == loss and r["lam_bc"] == lam_main})
            med, lo, hi = [], [], []
            for M in Ms:
                v = np.array([r[meth]["NMSE_refl_dB"] for r in recs
                              if r["loss"] == loss and r["M"] == M and r["lam_bc"] == lam_main])
                med.append(np.median(v)); lo.append(v.min()); hi.append(v.max())
                ax.scatter([M]*len(v), v, c=c, s=12, alpha=0.4)
            ax.plot(Ms, med, "o-", c=c, label=lbl + " (median)")
            ax.fill_between(Ms, lo, hi, color=c, alpha=0.12)
        ax.set_xscale("log", base=2); ax.set_xticks(Ms); ax.set_xticklabels(Ms); ax.minorticks_off()
        ax.set_xlabel("number of mics M"); ax.set_ylabel("NMSE of reflected field [dB]")
        ax.set_title(f"loss = {loss:g}  (Q = {1/(2*loss):.0f}),  lam_bc = {lam_main:g}")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fp = RES / "a_vs_b_seeds.png"
    fig.savefig(fp, dpi=150); print(f"figure -> {fp}")

    # lam_bc sensitivity figure (item 2) if several lam_bc were run
    lams = sorted({r["lam_bc"] for r in recs})
    if len(lams) > 1:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for loss in losses:
            for M in sorted({r["M"] for r in recs}):
                med = [np.median([r["A"]["NMSE_refl_dB"] for r in recs
                                  if r["loss"] == loss and r["M"] == M and r["lam_bc"] == lam])
                       for lam in lams]
                ax.plot(lams, med, "o-", label=f"A: loss={loss:g}, M={M}")
                refB = np.median([r["B"]["NMSE_refl_dB"] for r in recs if r["loss"] == loss and r["M"] == M])
                ax.axhline(refB, ls=":", lw=0.8, c="gray")
        ax.set_xscale("log"); ax.set_xlabel(r"$\lambda_{bc}$"); ax.set_ylabel("NMSE of reflected field [dB]")
        ax.set_title("Method A sensitivity to lam_bc  (dotted: Method B, no such knob)")
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
        fp = RES / "a_lambc_sensitivity.png"
        fig.tight_layout(); fig.savefig(fp, dpi=150); print(f"figure -> {fp}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--losses", type=float, nargs="+", default=[0.10, 0.05])
    ap.add_argument("--Ms", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--lam_bcs", type=float, nargs="+", default=[10.0],
                    help="several values -> lam_bc sensitivity sweep (item 2)")
    ap.add_argument("--lam_pde", type=float, default=100.0)
    ap.add_argument("--wall_frac", type=float, default=0.3)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--lbfgs", type=int, default=500)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th config starting at i")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    if args.aggregate:
        aggregate(args)
    elif args.dry_run:
        for g in config_grid(args):
            print(key(*g))
    else:
        run_grid(args)

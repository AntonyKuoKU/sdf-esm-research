# =============================================================================
# Mic-count sweep (professor's request):
#   M = 2, 4, 8, 16, 32 mics covering an inset "shell" just inside the walls
#   (vs. random interior placement), with and without the SDF/BC physics rows,
#   for BOTH geometries: 2D shoebox and 3D sphere.
#   Reference line: BC-only (no mics, known beta) = pure physics solution.
# Median NMSE over 5 seeds.
#
# Run: uv run --with numpy --with scipy --with matplotlib python sweep_mic_count.py
# =============================================================================
import dataclasses
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import method_b_esm as box
import method_b_esm_sphere as sph

Ms = [2, 4, 8, 16, 32]
SEEDS = range(5)


def curve(mod, cfg0, mic_mode, use_bc):
    med = []
    for M in Ms:
        vals = []
        for s in SEEDS:
            cfg = dataclasses.replace(cfg0, M=M, seed=s, mic_mode=mic_mode,
                                      use_bc_rows=use_bc, compute_cond=False)
            m = mod.run(cfg, verbose=False, make_plots=False)
            vals.append(m["NMSE_total_dB"])
        med.append(float(np.median(vals)))
        print(f"  {mic_mode:6s} bc={int(use_bc)} M={M:2d}: "
              f"median {med[-1]:7.2f} dB   seeds: "
              + " ".join(f"{v:6.1f}" for v in vals), flush=True)
    return med


def bc_only_ref(mod, cfg0):
    cfg = dataclasses.replace(cfg0, use_obs_rows=False, known_strength=True,
                              compute_cond=False)
    return mod.run(cfg, verbose=False, make_plots=False)["NMSE_total_dB"]


if __name__ == "__main__":
    results = {}
    for name, mod, cfg0 in [("shoebox (2D)", box, box.Config()),
                            ("sphere (3D)", sph, sph.Config())]:
        print(f"== {name} ==", flush=True)
        ref = bc_only_ref(mod, cfg0)
        print(f"  BC-only floor (no mics, known beta): {ref:.2f} dB", flush=True)
        res = {"ref": ref}
        for mode in ("shell", "random"):
            for bc in (True, False):
                res[(mode, bc)] = curve(mod, cfg0, mode, bc)
        results[name] = res

    styles = [
        (("shell",  True),  "o-",  "tab:blue",   "near-wall mics + BC"),
        (("random", True),  "s--", "tab:cyan",   "random mics + BC"),
        (("shell",  False), "o-",  "tab:red",    "near-wall mics, no BC"),
        (("random", False), "s--", "tab:orange", "random mics, no BC"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    for ax, (name, res) in zip(axes, results.items()):
        for key, fmt, c, lbl in styles:
            ax.plot(Ms, res[key], fmt, color=c, label=lbl, ms=5)
        ax.axhline(res["ref"], color="k", ls=":", lw=1.2,
                   label="BC only (no mics, known β)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ms); ax.set_xticklabels(Ms); ax.minorticks_off()
        ax.set_xlabel("number of mics M")
        ax.set_ylabel("NMSE$_{total}$ [dB]  (median over 5 seeds)")
        ax.set_title(name)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="center right")
    fig.savefig("figs/sweep_mics.png", dpi=150)
    print("figure -> figs/sweep_mics.png")

    np.save("cache_sphere/sweep_mics_results.npy",
            np.array([{k if isinstance(k, str) else str(k): v
                       for k, v in res.items()} for res in results.values()],
                     dtype=object))

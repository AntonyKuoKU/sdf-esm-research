import sys, dataclasses, numpy as np
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import method_b_esm as box
Ms=[2,4,8,16,32]
ref = box.run(dataclasses.replace(box.Config(), use_obs_rows=False, known_strength=True, compute_cond=False), verbose=False, make_plots=False)["NMSE_total_dB"]
print(f"shoebox BC-only floor: {ref:.2f} dB", flush=True)
for mode in ("shell","random"):
    for bc in (True, False):
        for M in Ms:
            vals=[box.run(dataclasses.replace(box.Config(), M=M, seed=s, mic_mode=mode, use_bc_rows=bc, compute_cond=False), verbose=False, make_plots=False)["NMSE_total_dB"] for s in range(5)]
            print(f"  {mode:6s} bc={int(bc)} M={M:2d}: median {np.median(vals):7.2f}  seeds " + " ".join(f"{v:6.1f}" for v in vals), flush=True)

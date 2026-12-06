# =============================================================================
# Reproduces figs/a_vs_b_vs_Q.png  (Method A PINN vs Method B ESM, pure BVP,
# NMSE of the reflected field versus cavity Q = 1/(2*loss), f = 1 kHz shoebox).
#   * Method A numbers are parsed from the PINN run logs (method_a_pinn.py,
#     --bvp --iters 10000 --lbfgs 500 --lam_pde 100 --lam_bc 10 --wall_frac 0.3):
#       figs/log_S1.txt   loss=0.01          figs/log_L002.txt loss=0.02
#       figs/log_L005.txt loss=0.05          figs/log_L010.txt loss=0.10
#       figs/log_F64.txt  loss=0.01, float64, 20k+1000 iterations
#     and the supervised-fit capacity check figs/log_san1.txt (sanity_siren_fit.py).
#   * Method B numbers are recomputed here (closed form, seconds).
# Run: uv run --with numpy --with scipy --with matplotlib python make_fig_q.py | tee logs/make_fig_q.log
# =============================================================================
import re, dataclasses, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import method_b_esm as b

def parse(fn, key="NMSE_refl_dB"):
    m = re.search(key + r"\s*:\s*([-\d.e+]+)", open(fn).read()); return float(m.group(1))
logs = {0.01: "figs/log_S1.txt", 0.02: "figs/log_L002.txt", 0.05: "figs/log_L005.txt", 0.10: "figs/log_L010.txt"}
loss = np.array(sorted(logs)); A = np.array([parse(logs[l]) for l in loss]); Q = 1/(2*loss)
A64 = parse("figs/log_F64.txt")
sup = float(re.search(r"NMSE_refl = ([-\d.]+) dB", open("figs/log_san1.txt").read()).group(1))
B = []
for l in loss:
    cfg = dataclasses.replace(b.Config(), loss=float(l), use_obs_rows=False, known_strength=True)
    m = b.run(cfg, verbose=False, make_plots=False); B.append(m["NMSE_refl_dB"])
    print(f"loss={l:.2f} Q={1/(2*l):4.0f}   A (PINN, BVP) = {parse(logs[l]):7.2f} dB   B (ESM, BVP) = {m['NMSE_refl_dB']:7.2f} dB   B BCres={m['BC_res_est']:.3g}")
print(f"A float64 + 2x iterations at loss=0.01: {A64:.2f} dB;  SIREN supervised fit: {sup:.2f} dB")
B = np.array(B)
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(Q, B, "s-", c="tab:blue", label="Method B: ESM (analytical, PDE exact)")
ax.plot(Q, A, "o-", c="tab:red", label="Method A: PINN (SIREN, PDE soft)")
ax.plot([1/(2*0.01)], [A64], "o", mfc="none", c="tab:red", ms=9, label="Method A, float64 + 2× iterations")
ax.axhline(sup, ls="--", c="gray", lw=1, label="SIREN supervised fit (capacity limit)")
ax.set_xscale("log"); ax.set_xticks(Q); ax.minorticks_off()
ax.set_xticklabels([f"{q:.0f}\n(loss={l})" for q, l in zip(Q, loss)])
ax.set_xlabel("cavity quality factor  Q = 1/(2·loss)"); ax.set_ylabel("NMSE of reflected field [dB]")
ax.set_title("Pure BVP (known β, no mics), f = 1 kHz, 4×6 m shoebox", fontsize=10)
ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left"); ax.set_ylim(-40, 1)
fig.tight_layout(); fig.savefig("figs/a_vs_b_vs_Q.png", dpi=150); print("figure -> figs/a_vs_b_vs_Q.png")

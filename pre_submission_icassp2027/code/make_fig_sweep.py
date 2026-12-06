# Generates revised/figs/fig3_sweep.png (paper Fig. 2: NMSE versus microphone count, L-shaped and pillar rooms)
# from verify_claude/extra_experiments.json (EXP3) and verify_claude/kernel_baseline.json (EXP1b).
# Run from this folder: python make_fig_sweep.py
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
e = json.load(open('verify_claude/extra_experiments.json')); k = json.load(open('verify_claude/kernel_baseline.json'))
Ms = [2, 4, 8, 16, 32]; Mk = [2, 4, 8, 16, 32, 64]
fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.7), constrained_layout=True, sharey=True)
for ax, room, ttl in zip(axes, ("lroom", "pillar"), ("L-shaped room", "Room with a pillar")):
    bc = [np.median(e['exp3'][room][str(M)]['bc']) for M in Ms]
    lo = [min(e['exp3'][room][str(M)]['bc']) for M in Ms]; hi = [max(e['exp3'][room][str(M)]['bc']) for M in Ms]
    nobc = [np.median(e['exp3'][room][str(M)]['nobc']) for M in Ms]
    krr = [np.median(k[room][str(M)]['krr_loo']) for M in Mk]
    ax.fill_between(Ms, lo, hi, color='tab:blue', alpha=0.18, lw=0)
    ax.plot(Ms, bc, 'o-', c='tab:blue', ms=3, lw=1.2, label='proposed')
    ax.plot(Ms, nobc, 's--', c='tab:red', ms=3, lw=1.2, label='ESM w/o boundary rows')
    ax.plot(Mk, krr, '^:', c='tab:green', ms=3, lw=1.2, label='kernel interpolation')
    ax.axhline(e['exp3'][room]['bvp_floor'], c='k', ls=':', lw=0.9, label='boundary rows only')
    ax.set_xscale('log', base=2); ax.set_xticks(Mk); ax.set_xticklabels(Mk, fontsize=7); ax.minorticks_off()
    ax.set_title(ttl, fontsize=8); ax.grid(alpha=0.3); ax.set_ylim(-55, 3); ax.tick_params(labelsize=7)
    ax.set_xlabel('microphones $M$', fontsize=8)
axes[0].set_ylabel('NMSE [dB]', fontsize=8); axes[0].legend(fontsize=5.5, loc='center right', frameon=False)
fig.savefig('fig3_sweep.png', dpi=220); print('fig3_sweep.png written')

# Self-convergence of the 3-D FEM truth: difference between two mesh sizes at the same probe points (evaluation grid, total field).
#   python fem_convergence.py 0.125 0.1 100,200,300
import sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; ha, hb = sys.argv[1], sys.argv[2]
for f in sys.argv[3].split(","):
    a = np.load(HERE/f"fem_box_f{f}_h{ha}.npz"); b = np.load(HERE/f"fem_box_f{f}_h{hb}.npz")
    d = lambda k: 10*np.log10(np.sum(np.abs(a[k] - b[k])**2)/np.sum(np.abs(b[k])**2))
    print(f"[{f} Hz] h {ha} vs h {hb}: total field {d('p_ev'):.1f} dB (grid) {d('p_mic'):.1f} dB (mic candidates), reflected part {d('p_ev_refl'):.1f} dB", flush=True)

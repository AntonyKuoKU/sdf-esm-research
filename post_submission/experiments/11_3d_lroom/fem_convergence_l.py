# Mesh convergence of the L-room FEM truth: difference between two solutions at the probe points (evaluation grid, microphone candidates).
#   python fem_convergence_l.py 0.125 0.1 100,200,300        python fem_convergence_l.py 0.1_g0 0.1 200   (ungraded vs graded)
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; a, b = sys.argv[1], sys.argv[2]
db = lambda x, r: 10*np.log10(np.sum(np.abs(x - r)**2)/np.sum(np.abs(r)**2))
for f in [float(x) for x in sys.argv[3].split(",")]:
    A, B = np.load(HERE/f"fem_l_f{f:.0f}_h{a}.npz"), np.load(HERE/f"fem_l_f{f:.0f}_h{b}.npz"); near = np.hypot(A["ev"][:, 0] - A["theta"][4], A["ev"][:, 1] - A["theta"][5]) < 0.5
    print(f"[{f:.0f} Hz] h {a} vs h {b}: total field {db(A['p_ev'], B['p_ev']):.1f} dB (grid; within 0.5 m of the edge {db(A['p_ev'][near], B['p_ev'][near]):.1f}), {db(A['p_mic'], B['p_mic']):.1f} dB (mic candidates)")

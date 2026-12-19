# Table of all identification runs of the wall-feature experiment (numbers quoted in README.md).  ident_bump3d_*.json -> stdout
import json, glob
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; rows = []
for f in sorted(glob.glob(str(HERE/"ident_bump3d_*.json"))):
    r = json.loads(Path(f).read_text()); a = r["args"]; rd = r["recon_dB"]; th0 = np.array(r["theta0"]) - np.array(r["theta_true"])
    kind = "rect" if a["model"] == "rect" else a.get("out", "linear") + ("+L1" if a.get("prior_l1", 0) > 0 else "") + ("+slope" if a.get("prior_grad", 0) > 0 else "")
    rows.append((a["name"], r["freqs"][-1], a["M"], kind, a["pe"], a["seed"], a["tag"], 1e3*np.sqrt(np.mean(th0**2)), r["wall_rms_mm"], r["beta_err"], r["surf_rms_mm"], r["feat_rms_mm"], r["feat_peak_est_mm"], r["feat_peak_true_mm"],
                 rd["est"]["inner"], rd["true_box_only"]["inner"], rd["true"]["inner"], rd["start"]["inner"]))
fmt = lambda v: " ".join(f"{x:6.1f}" for x in v)
print("feature             fmax  M  model       pe s tag                 walls: start -> final mm  beta   surf  feat  peak est/true | recon est | true box, feature ignored | true | start")
for q in sorted(rows, key=lambda q: (q[0], q[1], -q[2], q[3], q[5])):
    print(f"{q[0]:19s} {q[1]:4.0f} {q[2]:2d}  {q[3]:10s} {q[4]:2d} {q[5]} {q[6]:18s} {q[7]:5.0f} -> {q[8]:5.1f}   {q[9]:.3f} {q[10]:5.1f} {q[11]:5.1f} {q[12]:5.0f} / {q[13]:3.0f} | {fmt(q[14])} | {fmt(q[15])} | {fmt(q[16])} | {fmt(q[17])}")

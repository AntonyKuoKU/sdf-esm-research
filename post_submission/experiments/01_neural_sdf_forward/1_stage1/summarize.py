# Markdown table of the final (8k) checkpoints in stage1_results.json
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "lib").is_dir()) / "lib"))  # shared library: post_submission/lib
import json, sys
from pathlib import Path
R = json.loads((Path(__file__).resolve().parent/"stage1_results.json").read_text())
print("| 部屋 | 学習 | 幅 | 零等値面 RMS / 最大 (mm) | 法線 RMS (°) | オフセット面 RMS (mm) | 検出した角 (位置誤差 mm, 内角°) | BVP (dB) | 推定の中央値 (dB) | ＋真の角 BVP (dB) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for room, d in R.items():
    a = d["analytic"]; name = "L 形" if room == "lroom" else "柱"
    print(f"| {name} | 解析 SDF | – | 0 / 0 | 0 | 0 | {'(0, 270.0)' if a['corners'] else '–'} | {a['bvp_refl_dB']:.1f} | {a['est_median_dB']:.1f} | – |")
    for k, run in d.items():
        if k == "analytic": continue
        mode, w = k.split("_w"); rows = [r for r in run["rows"] if "error" not in r and r["iters"] == run["iters"]]
        main = [r for r in rows if not r.get("oracle_corners")][0]; oc = [r for r in rows if r.get("oracle_corners")]
        c = main["corners"]; cs = f"({c[0]['pos_err_mm']:.0f}, {c[0]['alpha_deg']:.0f})" if c else "–"
        print(f"| {name} | {mode} | {w} | {main['zero_rms_mm']:.2f} / {main['zero_max_mm']:.1f} | {main['normal_rms_deg']:.2f} | {main['offset_rms_mm']:.1f} | {cs} | {main['bvp_refl_dB']:.1f} | {main['est_median_dB']:.1f} | {oc[0]['bvp_refl_dB']:.1f} |" if oc else
              f"| {name} | {mode} | {w} | {main['zero_rms_mm']:.2f} / {main['zero_max_mm']:.1f} | {main['normal_rms_deg']:.2f} | {main['offset_rms_mm']:.1f} | {cs} | {main['bvp_refl_dB']:.1f} | {main['est_median_dB']:.1f} | – |")

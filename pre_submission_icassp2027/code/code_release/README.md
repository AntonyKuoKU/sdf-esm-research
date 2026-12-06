# SDF-driven equivalent source method — code and logs (ICASSP 2027 submission)

All experiments in the paper were produced with the scripts below (Python 3.11+;
`numpy scipy matplotlib scikit-fem gmsh torch`). Every command can be run with
`uv run --with numpy --with scipy --with matplotlib --with scikit-fem --with gmsh --with torch python <script>`.

## Core library (Method B, proposed)
| file | role |
|---|---|
| `method_b_esm.py` | 2D shoebox: image-source ground truth, hand-written geometry, weighted-LS solver (`solve_esm`), evaluation (`bc_residual`, NMSE). Also mic-placement modes (random / near-wall shell). |
| `geometry_sdf.py` | **Generic SDF geometry layer**: level sets (collocation, offset source surface), normals from the gradient, interior sampling, evaluation grid, automatic corner detection (`detect_corners`). |
| `corner_basis.py` | Exact wedge basis at re-entrant corners (`CornerBasis`, `corner_bases_from_sdf`) and the augmented solver `solve_esm_aug`. |
| `fem_gt.py` | Finite-element reference (P2, reflected-field formulation, rigid or impedance walls). |
| `method_b_lroom.py` | Method B on the L-shaped room (FEM reference, corners from the SDF). |
| `method_b_anyroom.py` | Method B on any room given (SDF, mesh generator): `lroom`, `pillar` (gmsh boundary-conforming mesh). |
| `method_b_esm_sphere.py` | 3D rigid sphere (modal ground truth), same solver. |

## Baselines
| file | role |
|---|---|
| `method_a_pinn.py` | Method A: SIREN PINN (obs + Helmholtz + BC losses, resampled SDF wall points, Adam + L-BFGS, impedance BC, FEM GT option). |
| `sanity_siren_fit.py` | Supervised fit of the same SIREN to the reference field (capacity check). |
| `diag_pinn.py` | PDE/BC residual maps of a saved PINN. |
| `batch_a_seeds.py` | Multi-seed / lambda_bc batch runner for Method A with same-seed Method B reference. |

## Experiments -> paper items
| script | produces |
|---|---|
| `sweep_mic_count.py` | mic-count sweep (near-wall vs random, shoebox + sphere), `figs/sweep_mics.png` |
| `exp_generalization.py` | 20 random source/mic configurations in the L-room (Sec. 4.3), `results/generalization_lroom.json` |
| `make_table2.py` | **Table 2** (rooms x spacing, boundary-value mode); log in `logs/make_table2.log` |
| `make_fig_q.py` | **`figs/a_vs_b_vs_Q.png`** (PINN vs ESM vs cavity Q); log in `logs/make_fig_q.log`; reads the PINN logs `logs/log_S1.txt, log_L002.txt, log_L005.txt, log_L010.txt, log_F64.txt, log_san1.txt` |
| `make_paper_figs.py` | Fig. 1 (overview) and Fig. 2 (pipeline) of the paper |
| impedance sweep, frequency sweep | run inline (see `logs/` and the session notes); reproducible with `method_b_anyroom.run(..., beta_imp=...)` and `method_b_esm.sweep_frequency` |

## Logs
`logs/log_*.txt` are the raw PINN training logs (file name = run tag: `S1` loss 0.01 scaled, `L002/L005/L010`
loss 0.02/0.05/0.10, `F64` float64 20k+1000, `R1..R4` early variants, `est*` estimation mode,
`fsw_<f>` frequency points, `imp*` impedance walls, `san*` supervised fits, `a_bc*` early lambda_bc sweep).
`results/*.jsonl` are the multi-seed batch results (`batch_a_seeds.py --aggregate` prints the tables).

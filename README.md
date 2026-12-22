# SDF-driven Equivalent Source Method for Room Sound Field Estimation

Research code by Kuo (Yoshii Lab, Kyoto University).

## Before / after the submission

| Folder | Contents |
|---|---|
| [`pre_submission_icassp2027/`](pre_submission_icassp2027/) | Code, experiment records and verification scripts as of the ICASSP 2027 submission (`code/code_release/` is the solver of the submitted version). The manuscript itself is not included. |
| [`post_submission/`](post_submission/) | Work after the submission: neural SDFs, the inverse problem, geometric tolerance, coarse identification, extension to 3-D. |

## Experiments after the submission (`post_submission/experiments/`)

The detailed records (README of each folder) are written in Japanese.

| Folder | Period (2026) | Experiments |
|---|---|---|
| [`00_projection_sampling`](post_submission/experiments/00_projection_sampling/) | 10-07 | Verification of the projection-sampling geometry layer |
| [`01_neural_sdf_forward`](post_submission/experiments/01_neural_sdf_forward/) | 10-08 – 11-12 | Stage 1, hybrid parameterisation, bump sweep, shape gallery, F1 mixed scene, G1 gallery of empty rooms, A1 tolerance of convex corners |
| [`02_inverse_known_room`](post_submission/experiments/02_inverse_known_room/) | 10-14 – 10-20 | E1–E5: known room + unknown object |
| [`03_neural_residual`](post_submission/experiments/03_neural_residual/) | 10-16 – 10-21 | X1–X3: differentiable forward problem, neural residual, joint estimation of θ and ψ |
| [`04_scene_search`](post_submission/experiments/04_scene_search/) | 10-21 – 10-29 | S0–S6: scene search with an unknown number of objects / wall features |
| [`05_geometry_tolerance`](post_submission/experiments/05_geometry_tolerance/) | 11-12 – 11-18 | Chapter 4: geometric tolerance of sound field reconstruction |
| [`06_identification`](post_submission/experiments/06_identification/) | 11-16 – 12-17 | Chapter 5: coarse identification (rectangle, objects, frequency staging, likelihood, CRB, wall features and object shapes, neural residual) |
| [`07_closed_loop`](post_submission/experiments/07_closed_loop/) | 12-14 – 12-16 | Chapter 6: identification from the observed sound only → reconstruction at unobserved points |
| [`08_3d_feasibility`](post_submission/experiments/08_3d_feasibility/) | 12-17 | Computational cost of the 3-D extension (CPU vs. GPU) |
| [`09_3d_shoebox`](post_submission/experiments/09_3d_shoebox/) | 12-18 | 3-D shoebox: identification of the six walls and their admittances |
| [`10_3d_tolerance`](post_submission/experiments/10_3d_tolerance/) | 12-18 – 12-19 | 3-D geometric tolerance: wall position error vs. reconstruction error |
| [`11_3d_lroom`](post_submission/experiments/11_3d_lroom/) | 12-18 – 12-19 | 3-D L-shaped room: identification of the eight walls and their admittances |
| [`12_3d_bump`](post_submission/experiments/12_3d_bump/) | 12-19 | 3-D shoebox with an unknown bump on a wall, found by a neural residual |
| [`13_3d_closed_loop`](post_submission/experiments/13_3d_closed_loop/) | 12-19 | 3-D end-to-end evaluation: identification → reconstruction, and its prediction |
| [`14_3d_crb`](post_submission/experiments/14_3d_crb/) | 12-19 | 3-D Cramér–Rao bounds for the walls, admittances and a wall bump |
| [`15_3d_object`](post_submission/experiments/15_3d_object/) | 12-21 – 12-22 | 3-D identification with one rigid sphere: walls, admittances, centre and radius of the object; tolerance of the start position |
| [`16_3d_object_shape`](post_submission/experiments/16_3d_object_shape/) | 12-22 | 3-D identification of one rigid object whose shape is not told (neural residual vs. spherical harmonics) |

The shared library is in `post_submission/lib/`. Each experiment folder holds the scripts, results (JSON / NPZ), network weights (.pt), logs and figures; the README of each group gives the detailed results.

Not included: the cache of FEM reference solutions (`post_submission/fem_cache/`, about 2.3 GB, rebuilt automatically at run time) and the Python virtual environment.

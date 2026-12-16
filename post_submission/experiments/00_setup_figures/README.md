# 実験の配置図（週報・卒論用）

`make_setup_figs.py` が各実験の「真値の部屋・物体・音源・マイク（M = 10）・モデルに与える初期値・壁の残差が作用する範囲」を 1 枚に描く。マイクと初期値は各実験の結果 JSON から読む。

| 図 | 実験 |
|---|---|
| `fig_setup_A_bump.png` | 壁の凸部（06_identification/5-4d_neural_residual，凸部 5 / 10 / 20 / 30 cm と対照） |
| `fig_setup_C_object.png` | 形を教えない物体 1 個（同上，物体版） |
| `fig_setup_D_rect.png` | 同定から再構成までの一貫評価，矩形 ＋ 物体 2 個（07_closed_loop/c1_rect） |
| `fig_setup_F_lroom.png` | 同，L 形 ＋ 物体 2 個（07_closed_loop/c2_lroom） |

橙色の帯は壁の残差（学習する補正）が作用する範囲：壁の全長で，角から 10 cm 以内は 0，30 cm で 1（ゲート）。凸部の場所だけに限定していない。

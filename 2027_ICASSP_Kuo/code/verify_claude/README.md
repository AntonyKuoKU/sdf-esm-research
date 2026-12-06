# Claude による code_release の検証（2026-09-15）

`code_release.zip` を展開したディレクトリで実行した検証スクリプトとログ。
実行環境は `~/github/fpi/venv.fem`（fem_convergence）と `~/github/fpi/venv.m1`（その他）。gmsh がないため柱室は未検証。

| ファイル | 内容 |
|---|---|
| `fem_convergence.py/.log` | 矩形室（像法比）と L 字室（逐次細分化）の FEM P2 収束。h=0.04/0.02/0.01 |
| `table2_check.py/.log` | Table 2 の L 字室・矩形室の行の再実行、角検出の確認、原稿既定での推定モード 1 例 |
| `gen_rerun.py/.log`, `gen_*.json` | L 字室 20 配置の再実行。コード既定（音源 λ/3・配点 λ/4・角固定）と原稿既定（音源 λ/4・配点 λ/5・自動角検出） |
| `sweep_check.py/.log` | 矩形室のマイク数掃引（近壁／ランダム、境界行あり／なし、5 seeds） |
| `pillar_check.py/.log` | 柱室の Table 2 行の再実行と FEM 収束（gmsh 4.15.2 を入れた `venv_gmsh` で実行） |
| `extra_experiments.py/.log/.json` | 追加実験 7 本（カーネル補間基線、正則化・境界重み感度、L 字・柱室のマイク数掃引、損失掃引、周波数掃引、柱室 20 配置、吸音掃引）。EXP1・2 は 1 回目の実行ログ、EXP3〜7 は再実行ログ |
| `extra_experiments2.py/.log/.json` | EXP8（壁アドミタンス未知：候補 η ごとに解き観測残差／leave-one-out で選択）と EXP9（幾何誤差感度：L 字の寸法誤差・位置ずれ、柱の半径・中心誤差） |
| `kernel_baseline.py/.log/.json` | EXP1b：Ueno 2018 の形に直したカーネルリッジ回帰基線（実波数 J₀ カーネル、RKHS ノルム正則化、既知位置の直達項、λ は観測の leave-one-out で選択。oracle 選択も併記）。矩形・L 字・柱、M=2〜64、5 seeds |

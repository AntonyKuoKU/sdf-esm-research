# code/ — ICASSP 2027 原稿のコード一式

| ディレクトリ・ファイル | 内容 |
|---|---|
| `code_release/` | 郭さんの実験コード（提案法 `method_b_*.py`, `geometry_sdf.py`, `corner_basis.py`, `fem_gt.py`，PINN `method_a_pinn.py`，実験スクリプト，PINN ログ `logs/`，結果 `results/`）．依存と実行法は同梱の README.md |
| `verify_claude/` | Claude による検証・追加実験（Table 1〜4 と図 2 の数値の出典）．各スクリプトは `code_release/` 内で実行する．内容は同梱の README.md |
| `make_fig_sweep.py` | 原稿の図 2（マイク数掃引）を `verify_claude/` の JSON から生成 |

原稿の数値と出典の対応は `../brushup_plan.md` §7 と §8.2，および `../codex_audit_round4.md` §4 にある．
実行環境は Python 3.11 以上，numpy・scipy・scikit-fem・contourpy・matplotlib・gmsh（柱室）・torch（PINN）．

# ICASSP 2027 (Kuo) 実験・改稿の総括

作成 2026-09-21。作業ディレクトリ `~/Desktop/2027_ICASSP_Kuo/`。対象は郭さんの ICASSP 2027 投稿原稿
(SDF 駆動の等価音源法、2D 室内音場推定) のブラッシュアップで、2026-09-15〜16 に Claude (本体) と Codex (監査) が行った
全実験・検証・改稿の経過と結果を、対応するコード・ログ・出力ファイルとともにまとめる。数値はすべてログ・JSON の実測値。

## 1. 経緯 (時系列)

| 日時 (JST) | 出来事 | 成果物 |
|---|---|---|
| 09-15 18:33 | 着手。`paper.md` (研究室の執筆規範) と `refs/` の研究室論文 3 本を基準に原稿を診断 | `brushup_plan.md` §0〜§6 |
| 09-15 19:27 | Codex 第 1 回監査 (設計書) | `codex_audit.md` |
| 09-15 22:01〜 | 郭さんの `code_release.zip` を展開し、原稿の全数値をコードで再実行・照合。FEM 収束、Table 2、20 配置、マイク数掃引、柱室 (gmsh 導入) | `verify_claude/{fem_convergence,table2_check,gen_rerun,sweep_check,pillar_check}.*` |
| 09-15 23:14 | 追加実験 EXP1〜7 (基線比較、感度、非矩形室掃引、損失・周波数・吸音掃引、柱 20 配置) | `verify_claude/extra_experiments.*` |
| 09-15 23:48 | Codex 第 2 回監査 (コード・全ログ・JSON との照合、独立診断 2 本) | `codex_audit_round2.md`, `build_codex/round2/` |
| 09-15 23:56 | 追加実験 EXP8 (壁アドミタンス未知の選択)・EXP9 (幾何誤差感度) | `verify_claude/extra_experiments2.*` |
| 09-16 00:07 | Codex 指摘を受け Ueno 2018 形のカーネルリッジ回帰基線を再実装 (EXP1b) | `verify_claude/kernel_baseline.*` |
| 09-16 00:36〜 | 第 2 次改稿計画 (`brushup_plan.md` §8) → 改稿設計 → `main.tex` 全面書き直し、図 2 生成、組版 | `revision_design.md`, `main.tex`, `figs/fig3_sweep.png` |
| 09-16 00:59 | Codex 第 3 回監査 (第 2 次改稿計画) | `codex_audit_round3.md` |
| 09-16 01:46 | Codex 第 4 回監査 (原稿本体。Codex 全面改稿版は 6 ページに超過したため、正確性に関わる修正だけを 4+1 ページ版へ移植) | `codex_audit_round4.md`, `build_codex/round4/main.tex.codex_full_revision` |
| 09-16 01:57〜02:01 | 著者順を Kuo, Kawano, Nugraha, Ito, Yoshii に変更して再組版。投稿一式 `revised/` とコード一式 `code/` を整理 | `revised/`, `code/` |
| 09-20〜21 | 追加作業なし (セッション再開のみ) | — |

## 2. 成果物の対応

| パス | 内容 |
|---|---|
| `revised/main.tex`, `main.bib`, `main.pdf` | 投稿原稿 (第 2 次改稿版)。本文 4 ページ (9 pt) + 文献 1 ページ、引用 23 件。単体で `pdflatex → bibtex → pdflatex ×2` が通ることを確認済み |
| `revised/figs/fig3_sweep.png` | 原稿の図 2 (マイク数掃引)。`code/make_fig_sweep.py` で `verify_claude/extra_experiments.json` + `kernel_baseline.json` から生成 (同一画像を確認) |
| `revised/figs/fig1_overview.png` | 図 1 (郭さんが再描画予定。画像内に旧数値 19 ms / −33 dB が残る) |
| `code/code_release/` | 郭さんの実験コード (提案法 `method_b_*.py`, `geometry_sdf.py`, `corner_basis.py`, `fem_gt.py`, PINN `method_a_pinn.py`), PINN 学習ログ 36 本 `logs/`, 結果 `results/` |
| `code/verify_claude/` | Claude の検証・追加実験のスクリプト・ログ・JSON (原稿の Table 1〜4・図 2 の数値の出典) |
| `build_codex/round2/` | Codex の独立診断 (`diagnose_mics.*`, `diagnose_pillar.*`, `reaggregate.*`) と環境記録 |
| `brushup_plan.md` | 設計書。§7 = コード検証記録 (数値照合表)、§8 = 第 2 次改稿計画 (§8.2 主張と証拠の対応) |
| `codex_audit*.md` | Codex 監査 4 回分 |

## 3. 実験一覧

共通条件 (原稿既定): 2D、1 kHz (λ ≈ 34 cm)、媒質損失 0.01 (Q ≈ 50)、剛壁、等価音源間隔 λ/4・配点 λ/5・オフセット δ = λ/4、
境界重み w_bc = 1、正則化 λ_r = 1e−8、SNR 30 dB、未知の音源振幅 β を同時推定。参照は FEM P2 (h = 0.02、反射場定式化)、
矩形室は像法。部屋は矩形 (4×6 m)、L 字 (4×6 から 2×3 を切除、再入角 1 個)、柱 (4×6 に半径 0.4 m の円柱)。
NMSE は評価格子上の全場 (total) または反射場 (refl)。「BVP」は β 既知・観測なしの境界値問題モード。

### 3.1 郭さんの元実験 (`code/code_release/`)

| 実験 | 目的・条件 | 結果 | スクリプト / ログ / 出力 | 原稿 |
|---|---|---|---|---|
| Table 2 (BVP、L 字) | 音源間隔 λ/3 楔なし / λ/3 / λ/4 / λ/5 の反射場 NMSE | −21.50 / −35.29 / −47.54 / −52.09 dB (B = 179/179/239/298) | `make_table2.py`, `logs/make_table2.log` | Table 1 |
| L 字 20 配置 (コード既定 λ/3・λ/4、角固定) | ランダム音源・M=10 | 全場中央値 −31.2 [−34.8, −28.3] dB、β 誤差最大 0.035、求解 19 ms、FEM 4 s | `exp_generalization.py`, `results/generalization_lroom.json` | 旧本文 (第 2 次改稿では原稿既定の再実行値に置換) |
| マイク数掃引 (矩形・球) | 近壁 vs ランダム | `figs/sweep_mics.png` | `sweep_mic_count.py` | 図は差し替え |
| PINN vs ESM の Q 依存 | 損失 0.01/0.02/0.05/0.1 (Q ≈ 50/25/10/5)、BVP 反射場 | PINN −2.56 / −6.68 / −23.17 / −34.18 dB、ESM −36.14 / −36.68 / −36.47 / −35.58 dB。float64 + 2 倍反復 −4.26 dB、SIREN 教師あり fit −29.50 dB | `make_fig_q.py`, `logs/make_fig_q.log`, `logs/log_{S1,L002,L005,L010,F64,san1}.txt`, `a_vs_b_vs_Q.png` | §4 PINN 段落 |
| PINN 多 seed バッチ | 損失 0.05/0.1、M = 5/10/20、境界係数 1/3/10/30/100 | 54 実行・14 群 (`summary.json`)。例: 損失 0.05・M=10・係数 10 の反射場中央値 PINN −9.95 / ESM −25.73 dB | `batch_a_seeds.py`, `results/shard*.jsonl`, `results/summary.json`, `results/a_vs_b_seeds.png` | §4 PINN 段落 |
| 周波数掃引 (旧) | 101 点、BVP と応答の相関 | corrcoef = 0.451 | `results/freq_sweep_B.npz` | 不採用 |
| 吸音壁 PINN | η > 0 | 4 本のログは最終 NMSE 未到達 → 未完了扱い | `logs/log_imp*.txt` | 不採用 |

### 3.2 Claude による再現検証 (`code/verify_claude/`)

| 実験 | 目的・条件 | 結果 | スクリプト / ログ / 出力 | 原稿 |
|---|---|---|---|---|
| FEM 収束 | 矩形 (像法比)、L 字 (逐次細分)、h = 0.04/0.02/0.01 | 矩形 −34.6 / −58.3 / −82.3 dB。L 字 h=0.04 vs 0.02 −34.0、0.02 vs 0.01 −57.5 dB、次数 p ≈ 3.9、h=0.02 の推定誤差 ≈ −57 dB | `fem_convergence.py/.log` (venv.fem) | §4.1 参照精度 −57 dB |
| 柱室 FEM 収束 | gmsh 境界整合メッシュ、同上 | −44.1 / −63.0 dB、p ≈ 3.2、h=0.02 の推定誤差 ≈ −62 dB | `pillar_check.py/.log` (venv_gmsh、gmsh 4.15.2) | §4.1 −63 dB |
| Table 2 再実行 | L 字・矩形・柱 × 4 列 (BVP 反射場) | L 字 −21.50/−35.29/−47.54/−52.09、矩形 −35.50/−35.50/−50.54/−53.39、柱 −22.16/−22.16/−44.43/−53.52 dB (柱は楔 0 項)。角検出: L 字 (2,3) 270° を検出 | `table2_check.py/.log`, `pillar_check.log` | Table 1 |
| 推定 1 例 (M=10, seed 0) | 境界行あり / なし | L 字 −32.84 / −0.67 dB (β 誤差 0.017 / 0.872)。柱 −33.67 / −0.65 dB (0.011 / 0.870) | 同上 | §4 境界行の効果 |
| L 字 20 配置の再実行 | コード既定 vs 原稿既定 (自動角検出) | コード既定 −31.20 [−34.8, −28.3]、β 最大 0.035、20.7 ms (元 JSON と 5e−13 dB 以内で一致)。原稿既定 **−35.05 [−39.8, −29.2] dB**、反射場 −32.83、β 最大 0.031、求解 33.4 ms | `gen_rerun.py/.log`, `gen_code_default_es3_col4_fixedcorner.json`, `gen_paper_default_es4_col5_autocorner.json` | Table 2 (L 字行) |
| 矩形マイク数掃引 | 近壁 / ランダム × 境界行あり / なし、M = 2〜32、5 seeds | 近壁 2 本 −22.3、ランダム 2 本 −24.1 dB。境界行なしは 32 本でも −0.7 / −2.1 dB。BVP 床 −39.7 dB | `sweep_check.py/.log` | 旧図の照合 |

### 3.3 Claude による追加実験 EXP1〜9, 1b (`code/verify_claude/extra_experiments*.py`, `kernel_baseline.py`)

| 実験 | 目的・条件 | 結果 | 出力 | 原稿 |
|---|---|---|---|---|
| EXP1 | 矩形・L 字、M = 2〜64、5 seeds。予備基線 (複素 J0 基底の係数リッジ、テスト最良 λ) と境界行なし ESM との比較 | 提案法 −34〜−31 (矩形)、−42〜−30 dB (L 字)。基線 −1.8〜−6.6 dB、境界行なし ESM −0.07〜−5.1 dB | `extra_experiments.json` exp1 | 予備値 (不採用、EXP1b に置換) |
| EXP1b | Ueno 2018 の形のカーネルリッジ回帰 (実波数 J0 カーネル、RKHS ノルム正則化、既知位置の直達項、λ を LOO で選択、oracle 併記)。三室、M = 2〜64、5 seeds | LOO 選択: 矩形 −1.5〜−6.7、L 字 −2.6〜−6.2、柱 −2.2〜−5.7 dB。oracle との差 ≤ 0.3 dB。提案法 −28〜−42 dB | `kernel_baseline.py/.log/.json` | 図 2 の基線、§4.2 |
| EXP2 | L 字、M=10、5 seeds。境界重み w_bc ∈ {0.1, 0.3, 1, 3, 10}、正則化 λ_r ∈ {1e−12 … 1e−2} を別々に変更 | w_bc: −25.4 / −35.8 / −36.4 / −36.8 / −38.7 dB。λ_r: −36.2 / −36.2 / −36.4 / −25.2 / −2.3 / −0.35 dB | `extra_experiments.json` exp2 | §4 感度の一文 |
| EXP3 | L 字・柱、原稿既定、M = 2〜32、境界行あり / なし、5 seeds + BVP 床 | L 字: BVP −50.67、M=2 −42.03 [−46.8, −34.4]、4 −36.76、8 −34.58、16 −34.79、32 −30.54 dB。柱: BVP −47.85、M=2 −28.30 [−37.8, −18.6]、4 −32.68、8 −33.10、16 −34.07、32 −31.36 dB。境界行なしは M=32 でも −1.8 dB | `extra_experiments.json` exp3, `extra_experiments.log` | 図 2 (主結果) |
| EXP4 | L 字、損失 0.001〜0.1 (Q ≈ 500〜5)、seed 0 | BVP 反射場 −41.1 / −43.5 / −47.5 / −46.1 / −19.0 dB。M=10 全場 −29.5 / −31.0 / −32.8 / −33.4 / −34.8 dB。反射/直達 RMS 比 1.76 → 0.01 | exp4 | §4 補足 |
| EXP5 | L 字、400〜1200 Hz (100 Hz 刻み)、h = 0.02 固定、seed 0 | BVP 反射場 −40.8〜−49.0 dB、M=10 全場 −23.3 (400 Hz、β 誤差 0.035) 〜 −34.4 dB (1100 Hz)。求解 8〜47 ms | exp5 | §4 補足 (「周波数によらず安定」とは書かない) |
| EXP6 | 柱、原稿既定、M=10、20 配置 (seed 123 系列) | 全場中央値 **−34.39 [−37.1, −27.7] dB**、反射場 −31.80、β 誤差最大 0.036、求解 37.4 ms、FEM 9.3 s | exp6 | Table 2 (柱行) |
| EXP7 | L 字・柱、損失 0.001、η ∈ {0, 0.02, 0.05, 0.1, 0.2, 0.4} (垂直入射吸音率 0〜0.82)、BVP 反射場 | L 字 −41.1 / −42.7 / −45.0 / −47.5 / −49.4 / −50.0 dB。柱 −16.9 / −26.0 / −33.4 / −39.9 / −44.8 / −46.9 dB | exp7 | Table 3 |
| EXP8 | 壁アドミタンス未知。L 字・柱、損失 0.001、η_true ∈ {0.05, 0.2}、M=10、5 seeds。候補 12 水準を観測残差 / LOO で選択 | 20 例すべてで真の η を選択。全場中央値 L 字 −33.3 / −36.9、柱 −31.5 / −35.8 dB (η 既知と同一)。剛壁を仮定すると −7.0〜−0.2 dB | `extra_experiments2.py/.log/.json` exp8 | Table 2 の η 選択列、§4 |
| EXP9 | 幾何誤差感度。真の部屋の FEM を参照、摂動 SDF で解く。M=10、5 seeds | L 字 寸法 ±1 % (壁 6 cm) で −3.9 dB、±2 % で −2 dB。位置ずれ 1 cm (λ/34) で −12.7、2 cm −6.6、5 cm −0.9 dB。柱 半径 ±2 cm で −16.7、±4 cm −11.3 dB、中心ずれ 2 / 5 cm で −18.6 / −11.6 dB (無摂動 −36.4 / −35.1 dB) | exp9 | §4 幾何感度、結論の限界 |

注: `extra_experiments.log` の前半は EXP1・2 完了後に空マイク配列の補間で一度失敗した記録 (EXIT=1)、後半が修正後の EXP3〜7 (ALL DONE, EXIT=0)。
最終 JSON は成功実行の値。失敗記録は削除していない。

### 3.4 Codex による独立診断 (`build_codex/round2/`)

| 診断 | 内容 | 結果 |
|---|---|---|
| `reaggregate.py/.json` | PINN バッチ JSONL (54 実行) を再集計し `summary.json` 14 群と照合 | 全保存指標が一致 |
| `diagnose_mics.py/.log/.json` | EXP1 L 字の M 増加時の悪化を無雑音 / 線形雑音伝播に分離 | 無雑音 NMSE −44.7 / −51.5 / −53.9 / −56.1 dB (M = 2/8/32/64) で悪化は消える。雑音の期待 MSE 中央値 −32.5 / −34.7 / −31.3 / −30.9 dB。「SNR 30 dB の普遍的上限」説は撤回。複素 J0 カーネルの非エルミート性 ‖K−K^H‖/‖K‖ 中央値 0.405 → EXP1b の再実装へ |
| `diagnose_pillar.py/.log/.json` | 柱・低損失 (0.001) の −16.9 dB の原因切り分け | FEM h=0.02 vs 0.01 の差は −49 dB で参照誤差ではない。音源/配点を λ/5・λ/6 で −31.2、λ/6・λ/7 で −36.2 dB に改善。SDF 抽出格子 0.005 → 0.0025 m では −11.0 dB に悪化。離散化感度として限定報告 |

## 4. 原稿の数値と出典の対応 (revised/main.tex)

| 本文の数値 | 出典 |
|---|---|
| 20 配置: L 字 −35.0 dB [−39.8, −29.2]、柱 −34.4 dB [−37.1, −27.7]、β 誤差最大 0.031 / 0.036、求解 33 / 37 ms | `gen_paper_default_es4_col5_autocorner.json`, `extra_experiments.json` exp6 |
| 図 2 (マイク数掃引・基線・BVP 床) | `extra_experiments.json` exp3, `kernel_baseline.json` |
| Table 1 (BVP 反射場、三室 × 4 列) | `table2_check.log`, `pillar_check.log` |
| FEM 収束 −57 / −63 dB | `fem_convergence.log`, `pillar_check.log` |
| η 選択 | `extra_experiments2.json` exp8 |
| Table 3 (吸音掃引) | `extra_experiments.json` exp7 |
| 幾何感度 | `extra_experiments2.json` exp9 |
| 感度 (w_bc, λ_r) | `extra_experiments.json` exp2 |
| PINN の Q 依存 | `code_release/logs/make_fig_q.log` |
| §4.3 図 3 段落「noiseless observations in the L-shaped configurations gave −44.7 to −56.1 dB」(M = 2 / 64 の無雑音 NMSE 中央値) | `build_codex/round2/diagnose_mics.log/.json` (`noiseless_nmse`; zip では `docs/codex_round2_diagnostics/`) |
| §4.3 Table 4 段落「−31 dB with λ/5 sources and λ/6 collocation」(柱・損失 0.001、vs FEM h=0.02 / 0.01 で −31.25 / −31.16 dB) | `build_codex/round2/diagnose_pillar.log/.json` (`source_divisor: 5`; 同上) |

## 5. 改稿で確定した主要な裁定

- 主貢献は「SDF による一貫した幾何生成 (配点・法線・オフセット音源・角検出) と既知の音響境界条件の統合」。角の楔基底はその具体化、線形求解は統合上の性質。SDF が壁材や境界条件を与えるとは書かない。
- 主結果は原稿既定・自動角検出の二室 20 配置 (L 字 −35.0、柱 −34.4 dB) と非矩形室のマイク数掃引。Table 1 の BVP は技術的検証として支える。
- 基線はカーネル補間 (Ueno 2018 形、EXP1b) と境界行なし ESM。「境界情報なしでは標準手法でも観測数が桁で足りない」という位置づけ。
- 撤回した主張: M 増加時の SNR 30 dB 上限説、周波数によらない安定性、吸音壁で楔基底に実用上問題がないという一般化、PINN との学習時間の一律比較 (9 分)。
- 結論に明記する限界: 音源位置既知、幾何は波長の数十分の一の精度で既知 (EXP9)、2D シミュレーションのみ。
- 各比較内で部屋・周波数・損失・音源情報・評価指標を一致させ、L 字の中央値を柱や BVP の値に代用しない。

## 6. 未完・著者判断事項 (codex_audit_round4.md §9 と最終報告より)

1. 図 1 の再描画 (郭さん)。画像内の旧数値 19 ms / −33 dB を外し、配点・法線・オフセット音源・角検出・固定 η の求解を示す。
2. 図 (推定例) の実図。現行は 1.5 cm 幅の空枠。入れる際は Table 1 (関連研究比較) の本文化など紙面の置き換えが要る。
3. 概要の 3 点 (「ESM は解析形状に制限されてきた」「勾配の不連続から角を検出」「微分可能」) が本文・実装と不整合。Codex §6 の置換案を採用するか。
4. 概要末尾の孤立行 (6 語) — 「per configuration」を削るか一語足す。
5. 著者順は Kuo, Kawano, Nugraha, Ito, Yoshii で確定済み (09-16 変更)。要再確認。
6. 主張を広げるなら追加評価が必要: 同じ形状・壁情報を与える既存法との比較、20 配置での境界行除去、候補外 η・複素 / 壁別 η、複数再入角、狭い障害物、学習 SDF、実測。
7. `make_fig_q.py` はログを `figs/log_*.txt` から読むが配布先は `logs/` (経路要修正)。PINN 学習時間の装置・スレッド数は未記録。

## 7. 再現手順

```
cd code/code_release
# 依存: Python 3.11+, numpy scipy scikit-fem contourpy matplotlib gmsh(柱室) torch(PINN)
python ../verify_claude/fem_convergence.py      # FEM 収束
python ../verify_claude/table2_check.py         # Table 1 (L 字・矩形)
python ../verify_claude/pillar_check.py         # Table 1 (柱) + FEM 収束  (gmsh 必要)
python ../verify_claude/gen_rerun.py            # L 字 20 配置
python ../verify_claude/extra_experiments.py    # EXP1-7
python ../verify_claude/extra_experiments2.py   # EXP8-9
python ../verify_claude/kernel_baseline.py      # EXP1b
python ../make_fig_sweep.py                     # 図 2 -> revised/figs/fig3_sweep.png
cd ../../revised && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

実行環境 (09-15): `~/github/fpi/venv.fem` (fem_convergence)、`~/github/fpi/venv.m1` (その他)、`venv_gmsh` (gmsh 4.15.2、柱室)。

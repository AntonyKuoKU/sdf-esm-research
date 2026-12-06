# 第2回監査の再集計と切り分け計算

このディレクトリは2026年9月15日の第2回監査に用いた記録を保持する．監査結果は [codex_audit_round2.md](../../codex_audit_round2.md)，修正した設計書は [brushup_plan.md](../../brushup_plan.md) にある．提供された実験の全面再実行やPINNの再学習は行っていない．

## 1. 記録の構成

保存データの再集計と，結果の解釈を切り分ける追加計算を分けて保存した．追加計算は提供コードの基底・FEM部品を利用し，独立した物理ソルバとの照合や投稿用基線の代用にはしていない．

| ファイル | 内容 |
|---|---|
| `brushup_plan.before.md` | 監査開始時の設計書．復元・差分比較用 |
| `reaggregate.py`，`reaggregate.log`，`reaggregated.json` | 両配布ディレクトリの全テキスト77ファイルの一覧とハッシュ，JSON・JSONL全数値の解析，中央値・範囲・試行数，再実行との差，PINN54記録・14群の照合，旧周波数NPZの相関 |
| `diagnose_mics.py`，`diagnose_mics.log`，`diagnose_mics.json` | L字の元の30ケースを再現し，同じマイク配置で無雑音誤差と条件付き期待誤差を計算．複素J0行列のエルミート性も確認 |
| `diagnose_pillar.py`，`diagnose_pillar.log`，`diagnose_pillar.json` | 柱室の損失0.001・剛壁・既知βのBVP．h=0.02／0.01のFEM，音源・配点密度とSDF抽出格子への感度 |
| `pillar_low_loss_fields.npz` | 柱の共通評価点と二つのFEM反射場．推定場の全配列は保存していない |
| `environment_m1.json`，`environment_gmsh.json` | 使用した二つのPython環境の版情報 |
| `protected_before.json`，`protected_after.json`，`final_checks.py`，`final_checks.json` | 保護対象101ファイルの集合・SHA-256，見出し・表構造，内部リンク，主要再集計値の最終確認 |
| `brushup_plan.diff`，`structure.before.txt` | 設計書の変更差分と開始時の構造 |
| `revise_plan.py`，`revise_plan_tail.py` | 初回の文章置換作業の記録．以後に直接修正しているため，最終版の再生成には使わない |

## 2. 再実行方法

作業ディレクトリをこの `build_codex/round2/` にして実行する．提供コードは読み取り専用で参照し，`-B` でバイトコードの生成を抑え，図・一時データ・Matplotlibのキャッシュもこの配下へ置く．以下のコマンドは対応する監査結果ファイルを再生成する．

```bash
cd /Users/yoshii/Desktop/2027_ICASSP_Kuo/build_codex/round2
MPLCONFIGDIR="$PWD/mpl" /Users/yoshii/github/fpi/venv.m1/bin/python -B reaggregate.py > reaggregate.log 2>&1
MPLCONFIGDIR="$PWD/mpl" /Users/yoshii/github/fpi/venv.m1/bin/python -B diagnose_mics.py > diagnose_mics.log 2>&1
MPLCONFIGDIR="$PWD/mpl" /private/tmp/claude-501/-Users-yoshii-Desktop-2027-ICASSP-Kuo/2faf8bfc-0b97-4a36-819c-cbe64a6a8dca/scratchpad/venv_gmsh/bin/python -B diagnose_pillar.py > diagnose_pillar.log 2>&1
/Users/yoshii/github/fpi/venv.m1/bin/python -B final_checks.py
```

gmsh環境は一時ディレクトリにあるため，後日の再実行時には存在を確認する．今回の版はNumPy 2.5.3，SciPy 1.18.1，scikit-fem 12.0.2，contourpy 1.4.0，gmsh 4.15.2である．マイク検算は別環境のNumPy 2.5.1，SciPy 1.18.0，scikit-fem 12.0.2，contourpy 1.3.3を使った．環境による時間差を元の実験との速度比較には使わない．

## 3. 雑音検算の定義

マイク検算は，1 kHz，損失0.01，剛壁，音源(1.3,2.1)，音源間隔λ/4，配点間隔λ/5，境界重み1，正則化10⁻⁸を固定する．M=2,4,8,16,32,64の各5配置で，元の雑音付き全場NMSEとの誤差が10⁻⁷ dB未満であることをコードで確認した．参照はh=0.02のL字FEMで，0.04 m格子から音源半径0.25 mを除いた点を使う．

期待誤差は，推定場を観測の線形写像として組み立て，無雑音の二乗誤差と雑音分散の寄与を加えて計算する．JSONの `expected_total_nmse` は，その配置を固定した条件付き期待二乗誤差を参照場の二乗ノルムで割り，dBへ変換した値である．dB値の期待値ではなく，有限個の雑音実現の中央値でもない．報告した中央値はこの値を5個の配置間で集計している．

単位室応答とβだけの推定は，同じFEM応答を真値と推定側へ与えた理想条件の検算である．観測SNRが場のNMSEの普遍的な上限にならないことを示す目的で用い，独立した参照による新たな性能基線として扱わない．複素J0の検査はエルミート性の欠損を測るものであり，修正したカーネル法を実装したものでもない．

## 4. 柱室検算の定義と限界

柱室検算は，1 kHz，損失0.001，剛壁，音源(1.3,2.1)，既知β，観測なしを固定する．直線辺の三角形メッシュ上のP2 FEMでh=0.02と0.01を比較し，0.04 mの全内部格子と壁から3 cm離した格子の両方で反射場の差を計算した．FEM自由度は273798と1091004である．

音源・配点間隔はλ/3・λ/4からλ/6・λ/7まで同時に変更し，別に原稿既定の間隔でSDF抽出格子を0.005から0.0025 mへ変更した．JSONの条件数は正則化を加える前の重み付き境界行列の値である．密度変更と抽出格子変更は複数の離散化要素に影響するため，法線，位置，正則化，近傍共鳴を一つずつ同定した実験ではない．固有値解析と近傍周波数掃引は実施していない．

## 5. 読み方と再利用

元データの出典は `code_release/` と `verify_claude/` のままである．再集計JSONはその確認用であり，元の学習を再現した証拠や全条件の物理精度保証にはしない．最終チェックは保護対象の無変更と文書・保存値の整合を確認するものであり，原稿の4ページ適合や新しい比較法の検証を代替しない．

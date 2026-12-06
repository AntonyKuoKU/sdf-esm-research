# SDF-driven Equivalent Source Method for Room Sound Field Estimation

Research code by Kuo (Yoshii Lab, Kyoto University).

## 投稿前 / 投稿後

| 資料夾 | 內容 |
|---|---|
| [`pre_submission_icassp2027/`](pre_submission_icassp2027/) | ICASSP 2027 投稿時的程式、實驗紀錄與驗證腳本（`code/code_release/` 為投稿版求解器）。論文原稿不包含在內。 |
| [`post_submission/`](post_submission/) | 投稿後的研究：neural SDF、逆問題、幾何容許度、粗略同定。 |

## 投稿後的實驗（`post_submission/experiments/`）

| 資料夾 | 期間 | 實驗 |
|---|---|---|
| [`00_projection_sampling`](post_submission/experiments/00_projection_sampling/) | 2026-10-07 | 投影採樣幾何層的驗證 |
| [`01_neural_sdf_forward`](post_submission/experiments/01_neural_sdf_forward/) | 10-08 〜 11-12 | 階段 1、混合參數化、凸包掃描、形狀圖庫、F1 混合場景、G1 空房間圖庫、A1 凸角容許量 |
| [`02_inverse_known_room`](post_submission/experiments/02_inverse_known_room/) | 10-14 〜 10-20 | E1–E5：已知房間 + 未知物體 |
| [`03_neural_residual`](post_submission/experiments/03_neural_residual/) | 10-16 〜 10-21 | X1–X3：可微分順問題、神經殘差、θ 與 ψ 同時推定 |
| [`04_scene_search`](post_submission/experiments/04_scene_search/) | 10-21 〜 | S0–S6：個數未知的物體/凹凸的場景搜尋 |
| [`05_geometry_tolerance`](post_submission/experiments/05_geometry_tolerance/) | 11-12 〜 11-18 | 第 4 章：音場重建的幾何容許度 |
| [`06_identification`](post_submission/experiments/06_identification/) | 11-16 〜 12-05 | 第 5 章：粗略同定（矩形、物體、頻率分段、似然、CRB、凸部與物體形狀） |

共用程式庫在 `post_submission/lib/`，每個實驗資料夾內放腳本、結果（JSON/NPZ）、網路權重（.pt）、log 與圖。各組的 README 有詳細結果。

未包含：FEM 參照快取（`post_submission/fem_cache/`，約 2.3 GB，執行時自動重建）與 Python 虛擬環境。

# 研究方向（2026-10-07 定）

教授的三句話：先從複雜形狀做 → 接著只輸入大概尺寸 → 看 SDF 能反映反射/凹凸到多詳細。

| 教授的話 | 意思 | 對應 |
|---|---|---|
| 先從複雜的形狀做 | 直接上 neural SDF，房間要夠複雜（凹角、柱、壁龕、曲牆） | 跳過純 CSG |
| 接下來輸入大概尺寸 | 先驗是粗略外形，用聲學觀測精化 SDF | φ = φ_CSG(大概尺寸) + δφ_θ(r)，學殘差 |
| SDF 能反映到多詳細 | 聲學觀測對幾何的解析度極限 | 計畫的核心科學問題 |

## 物理預期
- 可解析尺度 ≈ λ/2 of 最高觀測頻率（1 kHz 約 17 cm；5 cm 凹凸需 ~3.5 kHz）。此為非參數成像極限；參數化凹凸可超解析，殘差自由度會移動轉折點。
- 低於極限的凹凸以等效阻抗出現（均質化）。等效邊界條件以電抗性（虛部）為主 → η 必須放開為複數、隨頻率變。文獻：Tolstoy boss model、Brekhovskikh 小擾動理論、"effective impedance rough surface homogenization acoustics"。
- 主圖：x 軸特徵尺寸/λ，y 軸恢復誤差，不同麥克風數幾條線，轉折點預期 ~0.5。

## 三階段
1. **Neural SDF × 順問題（4–6 週）**：2–3 個複雜 2D 形狀，FEM GT；IGR 式擬合 + Eikonal；只換幾何供給層。主圖 = SDF 擬合誤差 → 音場 NMSE 放大率曲線（EXP9：1 cm → −12.7 dB）。
   角的處理：混合參數化（CSG 骨架含尖角 + neural 殘差，殘差在角點附近歸零）。無楔基底的 L 形為 −21.5 dB vs 有楔 −52 dB，圓角不是退化而是失效。
2. **從大概尺寸出發的逆問題（冬季）**：對 (θ_coarse, ψ, η) 最小化多頻觀測殘差，梯度穿過閉形式線性求解（隱函數定理）；Eikonal + 殘差幅度懲罰；先確定論梯度法。
3. **解析度研究**：平滑牆上單一凹凸，掃描尺寸 2–50 cm × f_max 0.5–4 kHz × 麥克風數；參數化凹凸 vs neural 殘差兩種設定；轉折以下看 η 是否隨粗糙度變化。
   計算量：4 kHz 時等價源 ×4、FEM 自由度 ×16，網格與 GT 要快取。

## 本週動作
1. ✅ 幾何供給層改投影採樣（`lib/geometry_sdf_proj.py`，驗證見 `experiments/00_projection_sampling/README.md`）
2. 選三個複雜形狀建 FEM GT：L 形+壁龕（多重入角）、矩形+弧牆+柱（gmsh）、鋸齒牆齒寬可調（階段 3 的控制形狀）
3. 實作 neural SDF 擬合（IGR 式、Eikonal 損失）
4. 接進 `SDFGeometryProj(sdf=net, grad_fn=autodiff)`，跑 neural SDF vs 解析 SDF 的 NMSE 對比
5. 讀 Dokmanić PNAS 2013；粗糙面等效阻抗綜述

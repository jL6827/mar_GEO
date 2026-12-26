# mar_GEO — W 区域地转物理基线（主方法：RG-GEO；补充：GEO）

新建项目：2026-12-19。最初按“建议一”实现了 GEO（使用 test 时刻 raw 3D T/S）；
随后按要求**改用“建议二”的 RG-GEO**（只用 W 测试行的跃层深度场 \(z_0\) + 训练期 T/S 估计的约化重力 \(g'\)）。
GEO-130/GEO-0/GEO-CLIM 的结果保留为补充诊断，不再作为主结果。

项目只读取旧的 raw 和 W 数据，不修改 `mar_PINN-2 - 副本`、`baseline_rerun_W`、论文文件或其它旧项目。
本方法不是 THS/THC：THS 是诊断量，RG-GEO 是 1.5 层约化重力地转反演。

---

## 1. 数据与输入口径

- 原始三维温盐：`E:\Python_where\Python\PythonProject\mar_PINN-2\data\SouthChinaSea\raw\2023_0_150.nc`
  - MERCATOR GLORYS12V1，214 天（2023-03-01..09-30），24 层（0.494–130.666 m），289×277 水平网格。
  - 变量 `thetao, so, uo, vo`；`thetao` 是 `sea_water_potential_temperature`（位温），
    `so` 是 practical salinity；**没有 `zos`/SSH**。
  - SHA256 `0C1A5E9D219ED6EC2F640FEF42137BD96BB16EC15C48A24DEAD545494EF4A3AC`。
- W 数据副本：`data/processed_data_mean_train.csv`（198 天，17,820 行）和
  `data/processed_data_mean_test.csv`（16 天，1,440 行，90 段）。SHA256 与 W 原始目录一致，见 `data_manifest.json`。
- **RG-GEO 的输入口径（主方法）**：
  - 只用 W test CSV 每行的 `date, segment 经纬度, depth`（depth 即跃层深度 \(z_0\)）；
  - raw T/S **只在训练期**用于估计一个标量 \(g'\)；
  - **不使用 test T/S、不使用 test uo/vo、不用 test 调 \(g'\)**。
  - 因此它与 Marble/ViT/UNet/FNO 的“坐标/时间/深度”输入口径更接近（RG-GEO 额外利用了同一天 90 段 \(z_0\) 的
    空间梯度，而这些 \(z_0\) 值本来就在 test CSV 中）。
- **GEO 补充方法**使用 test 时刻 raw 3D T/S，输入信息更多，只作补充诊断，不与主表混排。

---

## 2. RG-GEO（当前主方法，纯物理）

1.5 层约化重力地转，取 \(h=z_0\)（跃层深度，向下为正）：

\[
u_g = -\frac{g'}{f}\frac{\partial z_0}{\partial y},
\qquad
v_g = +\frac{g'}{f}\frac{\partial z_0}{\partial x},
\qquad
g' = g\,\frac{\rho_{\text{lower}}-\rho_{\text{upper}}}{\rho_0}.
\]

- **\(g'\) 估计（只用训练期 T/S）**：
  - 读取 198 个训练日的 raw `thetao,so`，用 TEOS-10 计算现场密度；
  - 对每个 segment，用最近 raw 网格柱的训练期平均密度剖面和训练期平均 \(z_0\)，
    分别求 \(z_0\) 以上、以下所有层的平均密度，得到该 segment 的 \(g'\)；
  - 主标量取 90 个 segment 的**中位数**。
  - 主值 **\(g'=0.029626\ \mathrm{m^2\,s^{-2}}\)**；per-segment p10/p90 约
    0.02380/0.03337；备选定义（仅敏感性，不用于选主值）：
    \(z_0\pm10\) m 密度差给出 0.011312，surface-to-deepest 给出 0.049039。
- **\(z_0\) 场**：每天把 90 个 segment 的 \(z_0\) 用线性 `griddata` 插值到 W 原始 28×70 网格，
  凸包外用最近值填充；再在网格上做中央差分（边界/缺测用单侧差分），物理距离
  \(dx=R\cos\varphi\Delta\lambda, dy=R\Delta\varphi\)。
- **输出到 1,440 行**：对每个 test 日期，将网格上的 \(u_g,v_g\) 双线性插值回 90 个 segment 的
  (lat, lon)，按 (date, segment_id) 对齐。1.5 层模型假设上层流速垂向均匀，所以该速度
  就是跃层深度处的上层速度；不再做垂向插值。
- 没有训练轮数/seed；唯一从数据估计的常数是 \(g'\)（训练期 T/S）。不根据 test 结果选择 \(g'\)。

### 2.1 RG-GEO 结果（同一 1,440 行 W test 集）

| 方法 | MAE_u | MAE_v | MAE_vec | RMSE_u | RMSE_v | R²_u | R²_v | R²_vec | 方向误差(°) | 行数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RG-GEO（主，纯物理）** | 0.16704 | 0.18665 | 0.29093 | 0.22378 | 0.26331 | 0.48090 | -0.25513 | 0.21290 | 73.45 | 1440 |
| TBL-Net（参考，未重跑） | 0.12885 | 0.11234 | — | — | — | — | — | — | — | — |

- 行对齐：`output/row_alignment_check_RG-GEO.json` 为
  `n_rows=1440, n_days=16, n_segments=90, all_pred_finite=true, keys_match_test_csv=true`。
- **RG-GEO 的 MAE 劣于 TBL-Net 参考值**；这是一个诚实的一阶纯物理基线，不应为追结果改 \(g'\) 或改参考定义。
- \(g'\) 敏感性（线性缩放，`output/RG-GEO/gprime_sensitivity.csv`）：

| \(g'\) 定义 | \(g'\) | MAE_u | MAE_v | MAE_vec | R²_u | R²_v |
|---|---:|---:|---:|---:|---:|---:|
| 主：层平均 | 0.029626 | 0.16704 | 0.18665 | 0.29093 | 0.48090 | -0.25513 |
| \(z_0\pm10\) m 局部密度差 | 0.011312 | 0.20152 | 0.17860 | 0.31501 | 0.21250 | -0.03959 |
| surface-to-deepest | 0.049039 | 0.17919 | 0.22413 | 0.33036 | 0.40488 | -0.73333 |

主定义同时不是 test 上最优的那个（例如 \(z_0\pm10\) m 的 MAE_v 更低），这正好说明不能拿 test 选 \(g'\)。

- **训练期 sanity check**（12 个等间隔训练日，1,080 行，仅用于确认符号/量级，不参与选参；
  `output/RG-GEO/train_sanity_check.json`）：
  - corr_u = 0.362，corr_v = -0.115
  - MAE_u = 0.1612，MAE_v = 0.2066
  - \(v\) 相关为负、\(u\) 相关偏弱，说明 1.5 层“上层均匀流速”假设对该区域的 \(v\) 尤其不足；
    主公式的符号由地转关系定义，并非按结果翻转。

### 2.2 为什么仍是弱基线 / 已知限制

- 1.5 层模型只给出**斜压上层流速**，没有正压分量；跃层深度场 \(z_0\) 是 90 个平滑 segment 的稀疏场，
  线性插值后的梯度有平滑/尺度依赖。
- 低纬（8.63–14.13°N），\(f\) 小；部分 segment 在浅水/陆架区。
- 上层流速垂向均匀、下层静止的假设很强；目标 \(u/v\) 是 GLORYS 再分析值，且与 T/S 同源。
- \(z_0\) 的 90 点/天插值到 28×70 网格，凸包外最近填充会改变边缘梯度。
- RG-GEO 不包含训练期平均流；若加入训练期参考流会变成混合方法（未做）。

---

## 3. GEO（补充诊断，非主结果）

见 `run_geo.py`、`geostrophy.py` 和 `output/GEO-*`、`output/geo_results_summary.csv`。
GEO 使用 **test 时刻 raw 3D T/S**：TEOS-10 密度 → 热成风切变 → 从参考层积分（GEO-130 取最深可用层，
GEO-0 取表面，GEO-CLIM 加训练期平均参考流）。结果：

| 方法 | MAE_u | MAE_v | MAE_vec | RMSE_u | RMSE_v | R²_u | R²_v | 说明 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| GEO-130 | 0.08911 | 0.11936 | 0.17114 | 0.13806 | 0.16646 | 0.80243 | 0.49837 | 补充；用 test T/S |
| GEO-0 | 0.28798 | 0.19799 | 0.40523 | 0.41155 | 0.25631 | -0.75573 | -0.18924 | 参考层敏感性 |
| GEO-CLIM | 0.08849 | 0.09166 | 0.14464 | 0.12458 | 0.11580 | 0.83912 | 0.75723 | 混合；用 train u/v 参考 |

GEO-130 的 130.666 m 层在部分浅水格点不可用，会退化到局部最深层；16.5% 的 test 日网格格点、
11.1% 的 test 行最近网格柱使用局部最深层作参考。详见 `output/run_config.json`。
GEO-SSH 未做：raw 没有 `zos`。

---

## 4. 与六个旧基线和 TBL-Net 的对比

- `output/table2_RG-GEO_primary.csv` / `.md`：**论文可直接用的主表**（六个 `baseline_rerun_W` 基线 +
  RG-GEO 主 + TBL-Net 参考；不含 GEO 补充变体）。
- `output/table2_with_RG-GEO.csv` / `.md`：包含六个 `baseline_rerun_W` 基线、RG-GEO（主）、
  GEO 三个补充变体及 TBL-Net 参考的扩展表。
- 旧六基线的输入口径见 `baseline_rerun_W/README.md`；其中 4DVarNet 用了评估点观测，
  THC 行是 sparse EOF+AR1 而非 THS。对比时请不要只看 MAE 排名。

---

## 5. 文件与复现

主要新增/修改文件：

- `rg_geo.py`：\(g'\) 估计、90 段 \(z_0\) 插值、约化重力速度、训练期 sanity check。
- `run_rg_geo.py`：RG-GEO 主流程、指标、对比表。
- `geostrophy.py`、`run_geo.py`：GEO 补充方法（原建议一）。
- `metrics.py`：与 `baseline_rerun_W` 一致的行级指标。
- `data/`、`data_manifest.json`：W 副本和 raw/W 哈希。
- `output/RG-GEO/`：`predictions_aligned.csv`, `metrics.json`, `metrics.csv`,
  `per_day_metrics.csv`, `gprime_estimate.json`, `gprime_sensitivity.csv`, `train_sanity_check.json`。
- `output/row_alignment_check_RG-GEO.json`、`output/run_config_RG-GEO.json`。
- `output/fields/rg_geo_fields_test.npz`（16 天 × 70 × 28 的 z0/u/v 场）。
- `output/RG-GEO/` 之外：`output/rg_geo_results_summary.csv`、
  `output/table2_RG-GEO_primary.csv/.md`、`output/table2_with_RG-GEO.csv/.md`。
- `output/GEO-*`、`output/geo_results_summary.csv`、`output/table2_with_geo.csv/.md`：GEO 补充结果。

环境：`E:\envs\Anaconda3\envs\mar_PINN-2\python.exe`（Python 3.11.14，gsw 3.6.23，
xarray 2026.7.0，scipy 1.16.0，netCDF4 1.7.4）；不需要 GPU，没有改动 conda 环境。

复现：

```powershell
cd E:\Python_where\Python\PythonProject\mar_GEO
# RG-GEO 主方法
E:\envs\Anaconda3\envs\mar_PINN-2\python.exe run_rg_geo.py
# GEO 补充诊断
E:\envs\Anaconda3\envs\mar_PINN-2\python.exe run_geo.py
```

---

## 6. 结论与后续

- 如果论文需要**与坐标/时间/深度输入口径一致的纯物理基线**，当前主结果就是 **RG-GEO**：
  MAE_u=0.16704，MAE_v=0.18665，MAE_vec=0.29093（1,440 行）。它弱于 TBL-Net，但输入口径更公平。
- 如果允许物理方法使用 test 时刻 T/S，GEO-130 是更强的物理诊断（MAE_u=0.08911，MAE_v=0.11936），
  但这与坐标类数据驱动方法不是同一输入集，应单独列。
- 可以进一步探索但不属于本项目的纯物理范围：加入训练期平均流/正压参考（混合）、改用 altimetry SSH
  参考（需要外部数据）、或对 \(z_0\) 采用不同平滑/梯度尺度做敏感性分析。

# 三种 4S 图谱的固定九图谱 mRS 回归

## 在原 C3 服务器运行

把 `C3_atlas_fixed9.zip` 放到 `/data02/linzhenzong/GB2/Pan-neuro/C3_CV/supplement_TH/` 解压。代码依赖随包提供，患者级数据沿用原 C3 服务器路径。

```bash
cd /data02/linzhenzong/GB2/Pan-neuro/C3_CV/supplement_TH
conda activate r2sn
unzip -n C3_atlas_fixed9.zip
python -u atlas_fixed9/20_compare_atlas_fixed9.py --check-only
python -u atlas_fixed9/20_compare_atlas_fixed9.py
```

| 输入 | 默认来源 |
|---|---|
| 随访名册、4S156 ABS Fisher Z 和 mean FDC | `tableone_outputs/s156/FDNT_absFDC_FisherZ_4S156_s156_m{3,6,12}.csv` |
| 4S256、4S356 ABS Fisher Z | `C3/FDC_NT_ABS_POS_NEG/<atlas>/FDC_ABS_NT_FisherZ_<atlas>.csv` |
| 4S256、4S356 mean FDC | 同目录 `FDC_ABS_ROI_mean_<atlas>.csv`，对每名患者的有效 ROI 取等权均值 |
| 临床及 CST | `FDC_NT_without_3death/` 中的 `merged_clinical_lesion.csv`、`phenotype.csv`、`cst_load.csv` |
| 高血压、糖尿病和血脂异常病史 | `C3_CV/c3_bl_v1y_210714.sas7bdat`，患者标识列为 `code_n` |

默认路径以上述 `Pan-neuro` 为根。可用 `--fdc-root`、`--tableone-root`、`--m3-fdnt`、`--m6-fdnt`、`--m12-fdnt` 和 `--help` 中的临床输入参数覆盖。若两个临床 CSV 已提供三项病史，可使用 `--no-baseline-sas`。

- `--native-156` 使 4S156 也从 `--fdc-root` 读取原生 Fisher Z 和 ABS ROI 均值，三个图谱的 mean FDC 此时均为有效 ROI 等权均值。
- `--mode SIGNED` 在各图谱上用 `FDC_SIGNED_ROI_mean_<atlas>.csv` 和 `NT_receptor_matrix.csv` 重算带符号 FDC–NT Fisher Z。`--signed-min-rois` 默认是 3。mean FDC 仍取 ABS ROI 均值。
- `--baseline both-means` 进一步调整对应图谱的 mean SDC，默认读取 `C3/C3_SDC_NT/<atlas>/SDC_mean_matrix_<atlas>.csv`，由 `--sdc-root` 覆盖。

## 分析与图表

剔除 D1、D2、DAT 和 VAChT，保留 5HT1A、5HT1B、5HT2A、5HT4、5HT6、5HTT、A4B2、GABAA_BZ 和 mGluR5。合并原 C3 的 3、6、12 个月随访名册并按患者去重，在三个图谱的九项 Fisher Z 均完整的共同患者中，每个图谱分别标准化九项指标并拟合一次 PCA。令 PC1 与等权正向载荷向量的内积为正，效应单位为共同 PCA 样本内该 PC1 的 1 个标准差。

分别在 3、6、12 个月对有效 mRS（0–6）拟合比例优势有序逻辑回归。每个时点的三个图谱使用相同的完整病例。基础模型调整 9 项临床协变量、CST 病灶负荷和对应图谱的 mean FDC，扩展模型加入对应的 PC1。OR 大于 1 表示 PC1 升高与更高 mRS 等级的优势增加相关。ΔAIC 为同一图谱上扩展模型减基础模型的 AIC。Wald 和似然比两组 P 值各自对九项检验做 Holm 校正。

每次运行在 `results_atlas_fixed9/` 下创建一个带时间戳的目录。可用 `--out-root` 改变输出位置。

| 文件 | 内容 |
|---|---|
| `sample_counts.csv` | 各时点的原始人数、各图谱特征覆盖及共同回归人数 |
| `pca_summary.csv` | 各图谱的 PCA 样本数、PC1 解释方差和定向 |
| `4S156/`、`4S256/`、`4S356/` | 各图谱的九项载荷、评分公式和患者级 PC1 |
| `pc1_mrs_ordinal.csv` | 九项 OR、Wald 95% CI、原始及 Holm 校正 P、ΔAIC、拟合状态 |
| `mrs_ordinal_exclude4_summary.png`、`.pdf` | 九项回归的森林图、样本量、原始似然比检验 P 和 ΔAIC |
| `run_manifest.json` | 输入路径、协变量、分析设置和运行状态 |

可单独重绘结果图。

```bash
python atlas_fixed9/20_compare_atlas_fixed9.py --plot-only /path/to/pc1_mrs_ordinal.csv
```

本地 `figures_C3/atlas_fixed9_archive_156/` 中的图使用 C3 已归档的 4S156 ABS 结果，原始数据表为 `figures_C3/source_data/fig2d_fixed9_ordinal_models.csv`。4S256 和 4S356 标为缺失，4S156 的三项估计来自当时的分析样本。三个模板的共同样本结果由上述正式命令生成。

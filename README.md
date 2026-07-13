# 家庭电力消耗多变量时间序列预测

基于 UCI *Individual household electric power consumption* 数据集，融合法国 92 省月度气象数据，
对家庭**每日总有功功率（global active power）**做多变量时间序列预测。

- **短期预测**：用过去 **90 天** 预测未来 **90 天**
- **长期预测**：用过去 **90 天** 预测未来 **365 天**
- 短/长期模型**分别独立训练**（长期模型参数不复用于短期）

三种方法：

| # | 模型 | 说明 |
|---|---|---|
| 1 | **LSTM** | 循环编码器 + 全连接多步输出（基线）|
| 2 | **Transformer** | encoder-only 自注意力 + 位置编码（基线）|
| 3 | **CDT-Net**（自提出）| Convolutional Decomposition Transformer：序列分解 + 多尺度空洞卷积 + Transformer + 趋势线性外推 |

## 目录结构

```
.
├── data/
│   ├── household_power_consumption.txt   # UCI 原始分钟级数据（自行下载，见下）
│   ├── MENSQ_92_previous-1950-2024.csv.gz# 92 省月度气象（自行下载）
│   ├── train.csv / tes.csv               # 预处理后的日级数据（preprocess.py 生成）
│   └── daily_full.csv                     # 含 coverage/imputed 标记的完整日级数据
├── src/
│   ├── preprocess.py        # 分钟→日聚合 + 气象融合 + 缺失处理 + 切分 train/tes
│   ├── dataset.py           # 滑动窗口、仅训练集标准化、验证集切分
│   ├── engine.py            # 训练（早停）/ 评测（kW 量纲 MSE、MAE）
│   ├── main.py              # 实验主程序：3 模型 × 2 长度 × 5 seed
│   ├── plot.py              # 预测 vs 真实 曲线图
│   └── models/
│       ├── lstm.py
│       ├── transformer.py
│       └── improved.py      # CDT-Net
├── results/
│   ├── metrics/             # raw_runs.csv, summary.csv
│   ├── predictions/         # 各模型 seed0 预测（用于画图）
│   └── figures/             # compare_h{90,365}.png, facet_h{90,365}.png
├── requirements.txt
└── README.md
```

## 数据准备

1. 下载 UCI 原始数据 [`household_power_consumption.txt`](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)，放入 `data/`。
2. 下载 92 省月度气象 `MENSQ_92_previous-1950-2024.csv.gz`
   （[data.gouv.fr 月度气象数据](https://www.data.gouv.fr/fr/datasets/donnees-climatologiques-de-base-mensuelles)），放入 `data/`。
3. 生成日级数据集：

```bash
python src/preprocess.py
```

### 预处理要点（数据质量）
- **聚合规则**：`global_active_power / reactive / sub_metering_1/2/3` 按天求和，`voltage / global_intensity` 按天取平均，月度气象广播到当月每一天。
- **缺失处理（关键）**：原始数据约 1.25% 分钟缺失。若直接对「当天存在的分钟」求和，缺失较多的天日总量会被严重低估，制造虚假低值离群点并污染评测。本项目改用 **「当天有效分钟均值 × 1440」** 的整日等效聚合；覆盖率 < 60% 的天标记为不可靠并用线性插值补齐（`daily_full.csv` 中以 `imputed` 标注，评测可选择性 mask）。
- **RR 单位**：MENSQ 月度 RR 本身即为毫米，未再除以 10。
- **划分**：按时间顺序切分，`train.csv` 902 天 / `tes.csv` 540 天（测试集自成体系，可容纳短期 361、长期 86 个滑窗）。

## 运行实验

```bash
python -m src.main            # 完整：5 seeds × 3 模型 × 2 长度，输出 mean±std
python -m src.main --quick    # 快速验证（2 seeds, 少 epoch）
python -m src.plot            # 生成预测 vs 真实 曲线图
```

- 评测指标：**MSE** 与 **MAE**，均在反标准化后的原始 kW·min 量纲上计算。
- 每个配置跑 **5 个随机种子**，报告**均值 ± 标准差**。
- 设备自动选择 MPS / CUDA / CPU。

## 结果

> 完整结果见 `results/metrics/`，曲线图见 `results/figures/`。下表为**官方划分、5 seeds、原始量纲**。

| 长度 | 模型 | MSE (mean±std) | MAE (mean±std) |
|---|---|---|---|
| 90  | 朴素(训练均值) | 257,075 | 401.9 |
| 90  | LSTM | 384,689 ± 17,385 | 508.5 ± 13.6 |
| 90  | Transformer | 305,760 ± 12,135 | 451.9 ± 9.2 |
| 90  | **CDT-Net** | **203,901 ± 2,242** | **352.9 ± 2.1** |
| 90  | SMD-Net (变体) | 203,444 ± 2,489 | 352.2 ± 2.4 |
| 365 | 朴素(训练均值) | 243,000 | 387.9 |
| 365 | LSTM | 270,916 ± 31,631 | 401.6 ± 19.1 |
| 365 | Transformer | 291,960 ± 16,610 | 428.9 ± 12.3 |
| 365 | **CDT-Net** | **163,025 ± 979** | **312.9 ± 1.0** |
| 365 | SMD-Net (变体) | 162,195 ± 442 | 312.4 ± 0.5 |

要点：CDT-Net 在受控对比中双双最佳且最稳；原始 LSTM/Transformer 难超朴素均值（与 DLinear 现象一致）。

## CDT-Net 设计思路

家庭日用电具有强**周/年季节性**、**缓变趋势**与**天气依赖**。CDT-Net 针对性地组合：

1. **序列分解（Series Decomposition）**：移动平均把输入分成趋势项与季节项，缓解非平稳性。
2. **多尺度空洞深度卷积**：dilation = 1/2/4/7 的并行卷积，显式提取「日内→周→月」的局部周期模式（纯注意力对长序列的局部归纳偏置较弱）。
3. **Transformer 编码器**：在卷积特征上建模年度等长程依赖。
4. **趋势线性外推（DLinear 式）**：单独以线性层外推趋势，避免注意力过度平滑缓变趋势。

最终预测 = 季节项预测 + 趋势项预测。

## 参考文献
- A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.
- S. Hochreiter, J. Schmidhuber. *Long Short-Term Memory.* Neural Computation 1997.
- H. Wu et al. *Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting.* NeurIPS 2021.
- A. Zeng et al. *Are Transformers Effective for Time Series Forecasting?* (DLinear) AAAI 2023.
- S. Bai et al. *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling.* (TCN) 2018.
- M. Liu et al. *SCINet: Time Series Modeling and Forecasting with Sample Convolution and Interaction.* NeurIPS 2022.
- UCI Machine Learning Repository. *Individual household electric power consumption Data Set.*

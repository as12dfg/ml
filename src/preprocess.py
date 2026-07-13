"""
将 UCI 每分钟原始电力数据汇总为「每天」，并融合法国 92 省（Hauts-de-Seine，
即 UCI 家庭所在的 Sceaux 附近）的月度气象数据，最终切分为 train.csv / tes.csv。

汇总规则（来自课程文档）：
  global_active_power, global_reactive_power, sub_metering_1/2/3  -> 每天求和(sum)
  voltage, global_intensity                                      -> 每天求平均(mean)
  RR, NBJRR1/5/10, NBJBROU (月度气象)                            -> 该月的值广播到当月每一天
  sub_metering_remainder = global_active_power*1000/60 - (sm1+sm2+sm3)

缺失处理（关键改进，避免「当天求和」被低估）：
  原始数据约 1.25% 的分钟缺失，且偶有整段缺失。直接对当天「存在的分钟」求和，会让
  缺失较多的天日总量被严重低估（例如某天只剩 152/1440 分钟，日总量会偏低约 10 倍），
  这些假的「低用电」离群点会同时污染训练目标和测试集 MSE/MAE。
  因此本脚本采用「整日等效」聚合：
    - 求和类列：对当天有效分钟取均值后 × 1440（等价于用当天均值填补缺失分钟再求和）；
      对覆盖完整的天，结果与直接求和完全一致。
    - 求平均类列：直接对有效分钟取均值。
    - 当天有效分钟覆盖率 < MIN_COVERAGE 的天，视为不可靠 -> 整天置 NaN，
      连同完全缺失的天一起，用时间上的线性插值补齐，保证日级时间序列连续。

运行：
  /opt/anaconda3/bin/python src/preprocess.py
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

POWER_TXT = os.path.join(DATA, "household_power_consumption.txt")
WEATHER_GZ = os.path.join(DATA, "MENSQ_92_previous-1950-2024.csv.gz")

MINUTES_PER_DAY = 1440
# 当天有效分钟覆盖率低于该阈值 -> 视为缺失并插值（0.6 表示要求至少 60% 的分钟存在）
MIN_COVERAGE = 0.6
# 测试集保留最后 N 天。长期预测一个样本需 input(90)+output(365)=455 天；
# 取 540 天可让测试集自成体系地容纳多个长/短期滑窗（短: 361 窗, 长: 86 窗）。
TEST_DAYS = 540

SUM_COLS = [
    "Global_active_power",
    "Global_reactive_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
MEAN_COLS = ["Voltage", "Global_intensity"]


def load_power_daily() -> pd.DataFrame:
    print("[1/4] 读取每分钟原始电力数据 ...")
    df = pd.read_csv(POWER_TXT, sep=";", na_values=["?", ""], low_memory=False)
    dt = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"])
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = dt.dt.normalize()
    print(f"      原始行数 = {len(df):,}，时间范围 {dt.min()} ~ {dt.max()}")

    grp = df.groupby("date")
    # 覆盖率：以总有功功率是否存在来衡量当天的有效分钟数
    valid_minutes = grp["Global_active_power"].apply(lambda s: int(s.notna().sum()))
    coverage = valid_minutes / MINUTES_PER_DAY

    # 「整日等效」聚合：对有效分钟取均值（mean 自动忽略 NaN）
    day_mean = grp[SUM_COLS + MEAN_COLS].mean()
    daily = pd.DataFrame(index=day_mean.index)
    for c in SUM_COLS:           # 均值 × 1440 = 整日等效总量
        daily[c] = day_mean[c] * MINUTES_PER_DAY
    for c in MEAN_COLS:          # 平均类列直接用均值
        daily[c] = day_mean[c]
    daily["coverage"] = coverage

    # 重建连续日索引，标记低覆盖率/完全缺失的天为缺失，再线性插值
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx)
    daily.index.name = "date"
    daily["coverage"] = daily["coverage"].fillna(0.0)

    unreliable = daily["coverage"] < MIN_COVERAGE
    daily["imputed"] = unreliable.astype(int)
    data_cols = SUM_COLS + MEAN_COLS
    daily.loc[unreliable, data_cols] = np.nan
    n_bad = int(unreliable.sum())
    daily[data_cols] = daily[data_cols].interpolate(method="linear", limit_direction="both")
    print(f"      汇总为 {len(daily)} 天；覆盖率 < {MIN_COVERAGE:.0%} 而插值的天 = {n_bad}")

    # 子表剩余能耗（在整日等效量上计算，线性关系依然成立）
    daily["sub_metering_remainder"] = (
        daily["Global_active_power"] * 1000 / 60
        - (daily["Sub_metering_1"] + daily["Sub_metering_2"] + daily["Sub_metering_3"])
    )
    return daily.reset_index()


def load_weather_monthly() -> pd.DataFrame:
    print("[2/4] 读取 92 省月度气象数据 ...")
    w = pd.read_csv(WEATHER_GZ, sep=";", low_memory=False)
    cols = ["AAAAMM", "RR", "NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU"]
    w = w[cols].copy()
    w["AAAAMM"] = w["AAAAMM"].astype(int)
    for c in ["RR", "NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU"]:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    # 同一个月有多个观测站 -> 取该省所有站点的月度均值，得到唯一代表值
    g = w.groupby("AAAAMM").mean(numeric_only=True).reset_index()
    # 说明：MENSQ 月度文件的 RR 已是「毫米」(月累计，约 50mm/月)，无需再除以 10。
    # 课程文档中「除以 10」针对的是日级 RR 编码（十分之一毫米），此处不适用。
    g["year"] = g["AAAAMM"] // 100
    g["month"] = g["AAAAMM"] % 100
    print(f"      气象月份数 = {len(g)}（{g['AAAAMM'].min()} ~ {g['AAAAMM'].max()}），RR 单位 = mm")
    return g[["year", "month", "RR", "NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU"]]


def main():
    daily = load_power_daily()
    weather = load_weather_monthly()

    print("[3/4] 按年月把月度气象广播到每一天 ...")
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    merged = daily.merge(weather, on=["year", "month"], how="left").drop(
        columns=["year", "month"]
    )
    for c in ["NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU"]:
        merged[c] = merged[c].fillna(0)
    merged["RR"] = merged["RR"].interpolate(limit_direction="both")

    feature_cols = [
        "date",
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
        "sub_metering_remainder",
        "RR",
        "NBJRR1",
        "NBJRR5",
        "NBJRR10",
        "NBJBROU",
    ]
    # daily_full.csv 额外保留 coverage / imputed，便于报告中对插值天做指标 mask（可选）
    full = merged[feature_cols + ["coverage", "imputed"]].copy()
    full[feature_cols[1:]] = full[feature_cols[1:]].round(4)
    full.to_csv(os.path.join(DATA, "daily_full.csv"), index=False)

    merged = merged[feature_cols].round(4)

    print("[4/4] 按时间切分 train / test ...")
    n = len(merged)
    n_test = min(TEST_DAYS, n // 3 * 2)  # 保护：测试集不超过总量 2/3
    train = merged.iloc[: n - n_test].copy()
    test = merged.iloc[n - n_test:].copy()

    train_path = os.path.join(DATA, "train.csv")
    test_path = os.path.join(DATA, "tes.csv")
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    print("\n========== 完成 ==========")
    print(f"总天数        : {n}  ({merged['date'].iloc[0].date()} ~ {merged['date'].iloc[-1].date()})")
    print(f"train.csv     : {len(train):>4} 天  ({train['date'].iloc[0].date()} ~ {train['date'].iloc[-1].date()})")
    print(f"tes.csv(test) : {len(test):>4} 天  ({test['date'].iloc[0].date()} ~ {test['date'].iloc[-1].date()})")
    print(f"插值(不可靠)天 : 全集 {int(full['imputed'].sum())} 天，其中测试集 "
          f"{int(full.iloc[n - n_test:]['imputed'].sum())} 天（可在评测时 mask）")
    print(f"列            : {list(merged.columns)}")
    print("\ntrain 预览：")
    print(train.head(3).to_string(index=False))
    print("\n缺失值统计（应全为 0）：")
    print(merged.isna().sum().to_string())


if __name__ == "__main__":
    main()

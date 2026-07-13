"""朴素基线（参考用）：用于判断深度模型是否真的学到了东西。
- mean   : 预测训练集目标均值（标准化空间的 0）
- persist: 用输入窗口最后一天的值重复 horizon 次
- seasonal_naive 不可用：输入窗口仅 90 天，无法回溯 365 天。
结果写入 results/metrics/naive_baselines.csv，可作为报告中的参照行。
"""
import os
import numpy as np
import pandas as pd
from .dataset import PowerData

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results", "metrics", "naive_baselines.csv")


def naive(horizon):
    d = PowerData(DATA, horizon=horizon)
    true = d.inverse_target(d.Y_te)
    rows = []
    # 训练均值预测（标准化空间填 0 即原始均值）
    pred = d.inverse_target(np.zeros_like(d.Y_te))
    rows.append(("mean", float(np.mean((pred - true) ** 2)), float(np.mean(np.abs(pred - true)))))
    # persistence：重复输入最后一天
    last = d.X_te[:, -1, d.target_idx]
    pred = d.inverse_target(np.repeat(last[:, None], horizon, axis=1))
    rows.append(("persistence", float(np.mean((pred - true) ** 2)), float(np.mean(np.abs(pred - true)))))
    return [(horizon, name, mse, mae) for name, mse, mae in rows]


if __name__ == "__main__":
    rows = []
    for h in (90, 365):
        rows += naive(h)
    df = pd.DataFrame(rows, columns=["horizon", "baseline", "mse", "mae"]).round(2)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))
    print(f"\nsaved {OUT}")

"""
数据管线：读取 train.csv / tes.csv，构造滑动窗口样本，仅用训练集拟合标准化，
并在训练集内部按时间顺序切出验证集用于早停。

样本定义（作业要求）：一个样本 = (input + output)
  X: 过去 input_len 天的全部特征 (input_len, F)
  Y: 未来 horizon 天的目标(Global_active_power) (horizon,)

标准化：StandardScaler 仅在训练集序列上拟合(均值/方差)，再套用到 train/val/test，
不存在信息泄漏；评测时把预测值反标准化回原始 kW 量纲再算 MSE/MAE。
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

TARGET = "Global_active_power"


def _make_windows(series: np.ndarray, target_idx: int, input_len: int, horizon: int):
    """series: (T, F) -> X:(N, input_len, F), Y:(N, horizon)"""
    T = len(series)
    N = T - input_len - horizon + 1
    if N <= 0:
        return (np.empty((0, input_len, series.shape[1]), np.float32),
                np.empty((0, horizon), np.float32))
    X = np.stack([series[i:i + input_len] for i in range(N)]).astype(np.float32)
    Y = np.stack([series[i + input_len:i + input_len + horizon, target_idx]
                  for i in range(N)]).astype(np.float32)
    return X, Y


class PowerData:
    def __init__(self, data_dir, input_len=90, horizon=90, val_frac=0.15,
                 batch_size=32, target=TARGET):
        train = pd.read_csv(os.path.join(data_dir, "train.csv"), parse_dates=["date"])
        test = pd.read_csv(os.path.join(data_dir, "tes.csv"), parse_dates=["date"])
        self.feature_cols = [c for c in train.columns if c != "date"]
        self.target_idx = self.feature_cols.index(target)
        self.input_len, self.horizon = input_len, horizon
        self.test_dates = test["date"].values

        tr = train[self.feature_cols].values.astype(np.float64)
        te = test[self.feature_cols].values.astype(np.float64)

        # 仅用训练集拟合标准化
        self.mean_ = tr.mean(0)
        self.std_ = tr.std(0)
        self.std_[self.std_ == 0] = 1.0
        tr_s = (tr - self.mean_) / self.std_
        te_s = (te - self.mean_) / self.std_
        self.t_mean = self.mean_[self.target_idx]
        self.t_std = self.std_[self.target_idx]

        # 训练序列内构造全部窗口，按时间顺序切出验证集（最后 val_frac）用于早停
        X_all, Y_all = _make_windows(tr_s, self.target_idx, input_len, horizon)
        n = len(X_all)
        n_val = max(1, int(val_frac * n))
        self.X_tr, self.Y_tr = X_all[:n - n_val], Y_all[:n - n_val]
        self.X_va, self.Y_va = X_all[n - n_val:], Y_all[n - n_val:]
        # 测试集窗口（自成体系，不借用训练集数据）
        self.X_te, self.Y_te = _make_windows(te_s, self.target_idx, input_len, horizon)

        self.n_features = len(self.feature_cols)
        self.batch_size = batch_size

    def loaders(self, generator=None):
        def mk(X, Y, shuffle):
            ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))
            return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle,
                              drop_last=False, generator=generator if shuffle else None)
        return (mk(self.X_tr, self.Y_tr, True),
                mk(self.X_va, self.Y_va, False),
                mk(self.X_te, self.Y_te, False))

    def inverse_target(self, y_std):
        """反标准化回原始 kW·min 量纲"""
        return y_std * self.t_std + self.t_mean

    def summary(self):
        return (f"features={self.n_features}, target={self.feature_cols[self.target_idx]}, "
                f"input={self.input_len}, horizon={self.horizon} | "
                f"train_win={len(self.X_tr)}, val_win={len(self.X_va)}, test_win={len(self.X_te)}")


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for h in (90, 365):
        d = PowerData(os.path.join(root, "data"), horizon=h)
        print(f"[horizon={h}] {d.summary()}")

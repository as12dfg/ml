"""基线一：LSTM 多步预测。
编码器读取过去 input_len 天的多变量序列，用最后时刻的隐状态经全连接层一次性
输出未来 horizon 天的目标值（direct multi-step，避免自回归误差累积）。
"""
import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    def __init__(self, n_features, horizon, hidden=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features, hidden_size=hidden, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x):                 # x: (B, L, F)
        out, (h_n, _) = self.lstm(x)
        last = h_n[-1]                    # (B, hidden) 最后一层最终隐状态
        return self.head(last)            # (B, horizon)

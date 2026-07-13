"""基线二：Transformer (encoder-only) 多步预测。
将多变量序列线性投影到 d_model，加正弦位置编码，经多层自注意力编码器后，
对时间维做平均池化得到全局表示，再经全连接层一次性输出 horizon 天预测。
"""
import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):                              # x: (B, L, d_model)
        return x + self.pe[:, :x.size(1)]


class TransformerForecaster(nn.Module):
    def __init__(self, n_features, horizon, d_model=128, nhead=8,
                 num_layers=3, dim_ff=256, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )

    def forward(self, x):                 # x: (B, L, F)
        h = self.pos(self.input_proj(x))
        h = self.encoder(h)               # (B, L, d_model)
        h = h.mean(dim=1)                 # 时间维平均池化
        return self.head(h)               # (B, horizon)

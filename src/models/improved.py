"""第三部分（开放题）：CDT-Net —— Convolutional Decomposition Transformer。

设计动机（家庭日用电的结构性先验）：
  1) 序列分解(Series Decomposition)：用移动平均把输入分成「趋势项」+「季节项」，
     缓解非平稳性，让两部分各用合适的方式建模（借鉴 Autoformer / DLinear）。
  2) 多尺度空洞深度卷积(Multi-scale dilated depthwise conv)：以 dilation = 1,2,4,7
     的并行卷积，显式提取「日内→周→月」的局部周期motif —— 这是纯自注意力在长序列上
     不易捕捉的局部归纳偏置（借鉴 TCN / SCINet 的多尺度思想）。
  3) Transformer 编码器：在卷积特征上做自注意力，建模年度等长程依赖。
  4) 趋势项用线性外推(DLinear 式)单独预测，避免注意力把缓慢趋势过度平滑。
最终预测 = 季节项预测 + 趋势项预测。

参考：
  Wu et al., Autoformer (NeurIPS'21)；Zeng et al., DLinear (AAAI'23)；
  Bai et al., TCN (2018)；Liu et al., SCINet (NeurIPS'22)。
"""
import torch
import torch.nn as nn
from .transformer import PositionalEncoding


class SeriesDecomp(nn.Module):
    """移动平均分解：trend = MA(x)，seasonal = x - trend（两端做复制填充以保持长度）。"""
    def __init__(self, kernel=25):
        super().__init__()
        self.kernel = kernel
        self.avg = nn.AvgPool1d(kernel_size=kernel, stride=1, padding=0)

    def forward(self, x):                         # x: (B, L, F)
        pad = (self.kernel - 1) // 2
        front = x[:, :1].repeat(1, pad, 1)
        end = x[:, -1:].repeat(1, self.kernel - 1 - pad, 1)
        xp = torch.cat([front, x, end], dim=1)    # 复制端点填充
        trend = self.avg(xp.transpose(1, 2)).transpose(1, 2)   # (B, L, F)
        return trend, x - trend                   # trend, seasonal


class MultiScaleConv(nn.Module):
    """多尺度空洞深度卷积，捕捉不同时间跨度的局部模式后做逐点融合。"""
    def __init__(self, d_model, dilations=(1, 2, 4, 7), kernel=3):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=kernel,
                      padding=d * (kernel - 1) // 2, dilation=d, groups=d_model)
            for d in dilations
        ])
        self.fuse = nn.Conv1d(d_model * len(dilations), d_model, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, h):                          # h: (B, d_model, L)
        feats = [b(h) for b in self.branches]
        return self.act(self.fuse(torch.cat(feats, dim=1)))


class CDTNet(nn.Module):
    def __init__(self, n_features, horizon, input_len=90, d_model=128, nhead=8,
                 num_layers=3, dim_ff=256, dropout=0.2, decomp_kernel=25, target_idx=0):
        super().__init__()
        self.target_idx = target_idx
        self.decomp = SeriesDecomp(decomp_kernel)

        # 季节项分支：投影 -> 多尺度卷积 -> Transformer -> 池化 -> 线性头
        self.input_proj = nn.Linear(n_features, d_model)
        self.msconv = MultiScaleConv(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.seasonal_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        # 趋势项分支：目标通道趋势的线性外推（DLinear 式）
        self.trend_head = nn.Linear(input_len, horizon)
        self.horizon = horizon

    def forward(self, x):                          # x: (B, L, F)
        trend, seasonal = self.decomp(x)

        # 趋势项：目标通道
        trend_t = trend[..., self.target_idx]      # (B, L)
        trend_pred = self.trend_head(trend_t)      # (B, H)

        # 季节项
        s = self.input_proj(seasonal)              # (B, L, d_model)
        s = self.msconv(s.transpose(1, 2)).transpose(1, 2)
        s = self.norm(s)
        s = self.pos(s)
        s = self.encoder(s)                        # (B, L, d_model)
        s = s.mean(dim=1)                          # 时间维池化
        seasonal_pred = self.seasonal_head(s)      # (B, H)

        return trend_pred + seasonal_pred

"""第三部分（开放题）创新模型：SMD-Net —— Seasonal-Memory Decomposition Network。

针对本题的根本难点：输入仅 90 天，无法在窗口内观测到 365 天的年度季节周期。
因此我们不让模型"从输入推断"年度季节性，而是把它当成【可学习参数】记下来，
再用输入上下文对其【条件调制】，使通用季节形状适配当前年份/regime。

结构：
  1) 序列分解：x -> trend + seasonal（移动平均）。
  2) 趋势分支：对目标通道趋势做线性外推（DLinear 式），负责缓慢水平。
  3) 季节记忆库 S ∈ R^{H×d}：为未来每一天学一个向量（存"典型季节形状"）。
  4) FiLM 调制：GRU 编码输入季节项得到上下文 c，生成 (γ,β) 对 S 逐元素缩放平移。
  5) 输出 = 趋势预测 + 季节预测。

与老师所举"卷积提局部特征+Transformer编码"的例子本质不同：核心是
【全局可学习季节记忆 + 输入条件 FiLM 调制】，直接解决"短窗口看不到长周期"。

参考：Oreshkin et al. N-BEATS (ICLR'20)；Perez et al. FiLM (AAAI'18)；
      Zeng et al. DLinear (AAAI'23)；Wu et al. Autoformer (NeurIPS'21)。
"""
import torch
import torch.nn as nn
from .improved import SeriesDecomp


class SMDNet(nn.Module):
    def __init__(self, n_features, horizon, input_len=90, d_model=96,
                 gru_layers=1, dropout=0.2, decomp_kernel=25, target_idx=0):
        super().__init__()
        self.target_idx = target_idx
        self.horizon = horizon
        self.decomp = SeriesDecomp(decomp_kernel)

        # 趋势分支：线性外推
        self.trend_head = nn.Linear(input_len, horizon)

        # 季节项上下文编码（GRU）
        self.input_proj = nn.Linear(n_features, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=gru_layers,
                          batch_first=True, dropout=dropout if gru_layers > 1 else 0.0)

        # 可学习季节记忆库：未来每一天一个向量
        self.season_memory = nn.Parameter(torch.randn(horizon, d_model) * 0.02)
        # FiLM：由上下文生成逐通道的缩放 γ 与平移 β
        self.film = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, 2 * d_model))
        self.dropout = nn.Dropout(dropout)
        self.season_out = nn.Linear(d_model, 1)

    def forward(self, x):                              # x: (B, L, F)
        trend, seasonal = self.decomp(x)
        trend_pred = self.trend_head(trend[..., self.target_idx])      # (B, H)

        h = self.input_proj(seasonal)                  # (B, L, d)
        _, hn = self.gru(h)                            # hn: (layers, B, d)
        c = hn[-1]                                      # (B, d) 上下文
        gamma, beta = self.film(c).chunk(2, dim=-1)    # (B, d) each

        mem = self.season_memory.unsqueeze(0)          # (1, H, d)
        modulated = mem * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)  # (B, H, d)
        modulated = self.dropout(torch.tanh(modulated))
        seasonal_pred = self.season_out(modulated).squeeze(-1)         # (B, H)

        return trend_pred + seasonal_pred

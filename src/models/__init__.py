from .lstm import LSTMForecaster
from .transformer import TransformerForecaster
from .improved import CDTNet
from .smd import SMDNet


def build_model(name, n_features, horizon, input_len=90, target_idx=0, **kw):
    name = name.lower()
    if name == "lstm":
        return LSTMForecaster(n_features, horizon, **kw)
    if name == "transformer":
        return TransformerForecaster(n_features, horizon, **kw)
    if name in ("improved", "cdtnet", "cdt"):
        return CDTNet(n_features, horizon, input_len=input_len, target_idx=target_idx, **kw)
    if name in ("smd", "smdnet"):
        return SMDNet(n_features, horizon, input_len=input_len, target_idx=target_idx, **kw)
    raise ValueError(f"unknown model: {name}")


# 主创新模型为 CDT-Net（improved）；SMD-Net 为轻量对比变体
MODELS = ["lstm", "transformer", "improved"]

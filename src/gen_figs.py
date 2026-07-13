"""在官方划分(data_theirs)上训练 seed0 各模型并保存预测，供报告画图。
保存名: lstm_h{H}.npz, transformer_h{H}.npz, improved_h{H}.npz(=CDT-Net), smd_h{H}.npz
"""
import os, numpy as np, torch
from .dataset import PowerData
from .models import build_model
from .engine import get_device, set_seed, train_one, evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data_theirs")
PRED = os.path.join(ROOT, "results", "predictions")
os.makedirs(PRED, exist_ok=True)
# 文件名键 -> 实际构建的模型
KEYS = {"lstm": "lstm", "transformer": "transformer", "improved": "cdt", "smd": "smd"}


def main():
    dev = get_device()
    for h in (90, 365):
        d = PowerData(DATA, horizon=h)
        for key, mname in KEYS.items():
            set_seed(0); g = torch.Generator().manual_seed(0)
            model = build_model(mname, d.n_features, h, input_len=90, target_idx=d.target_idx)
            model = train_one(model, d, dev, epochs=80, patience=12, generator=g)
            mse, mae, pred, true = evaluate(model, d, dev)
            np.savez(os.path.join(PRED, f"{key}_h{h}.npz"),
                     pred=pred, true=true, input_len=90,
                     test_dates=d.test_dates.astype("datetime64[D]").astype(str))
            print(f"  h={h} {key:12s}(={mname}) MSE={mse:,.0f} MAE={mae:.1f} -> saved")


if __name__ == "__main__":
    main()

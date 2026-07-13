"""训练 seed0 各模型并记录 train/val 损失曲线（标准化空间 MSE），输出到
results/figures/loss_h{90,365}.png。用于报告"结果与分析"小节。
"""
import os
import torch
import matplotlib.pyplot as plt
from .dataset import PowerData
from .models import build_model
from .engine import get_device, set_seed, train_one

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data_theirs")
FIG = os.path.join(ROOT, "results", "figures")
KEYS = {"lstm": "LSTM", "transformer": "Transformer", "improved": "CDT-Net"}
COLORS = {"lstm": "#1f77b4", "transformer": "#2ca02c", "improved": "#d62728"}


def main():
    dev = get_device()
    for h in (90, 365):
        d = PowerData(DATA, horizon=h)
        fig, ax = plt.subplots(1, len(KEYS), figsize=(15, 4), sharey=False)
        for i, (key, label) in enumerate(KEYS.items()):
            set_seed(0); g = torch.Generator().manual_seed(0)
            m = build_model(key, d.n_features, h, input_len=90, target_idx=d.target_idx)
            _, hist = train_one(m, d, dev, epochs=80, patience=12, generator=g, return_history=True)
            ax[i].plot(hist["train"], label="train", color=COLORS[key])
            ax[i].plot(hist["val"], label="val", color="black", ls="--")
            ax[i].set_title(f"{label} (h={h})"); ax[i].set_xlabel("epoch")
            ax[i].set_ylabel("MSE (standardized)"); ax[i].legend(); ax[i].grid(alpha=.3)
        plt.tight_layout()
        out = os.path.join(FIG, f"loss_h{h}.png")
        plt.savefig(out, dpi=150); plt.close()
        print("saved", out)


if __name__ == "__main__":
    main()

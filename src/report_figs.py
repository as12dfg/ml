"""为"逐模型"的结果小节生成单模型预测图（短期+长期并排），对齐范本格式。
读取 results/predictions/{key}_h{90,365}.npz（官方划分 seed0），输出：
  model_lstm.png / model_transformer.png / model_cdt.png / model_smd.png
每张含两子图：短期(90→90) 与 长期(90→365) 的 预测 vs 真实（取最后一个测试窗口）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "results", "predictions")
FIG = os.path.join(ROOT, "results", "figures")
MODELS = {"lstm": ("LSTM", "#1f77b4"), "transformer": ("Transformer", "#2ca02c"),
          "improved": ("CDT-Net", "#d62728"), "smd": ("SMD-Net", "#9467bd")}


def load(key, h):
    f = np.load(os.path.join(PRED, f"{key}_h{h}.npz"), allow_pickle=True)
    return f["pred"], f["true"], int(f["input_len"]), f["test_dates"]


def win_dates(td, L, w, h):
    return np.array(td[w + L: w + L + h], dtype="datetime64[D]")


def main():
    for key, (label, color) in MODELS.items():
        fig, ax = plt.subplots(1, 2, figsize=(14, 4))
        for j, h in enumerate((90, 365)):
            pred, true, L, td = load(key, h)
            w = pred.shape[0] - 1
            x = win_dates(td, L, w, h)
            ax[j].plot(x, true[w], color="black", lw=1.8, label="Ground Truth")
            ax[j].plot(x, pred[w], color=color, lw=1.5, label=label)
            ax[j].set_title(f"{label} — {'短期 90→90' if h==90 else '长期 90→365'}")
            ax[j].set_ylabel("daily power (kW·min)"); ax[j].grid(alpha=.3)
            ax[j].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax[j].legend(fontsize=9)
        plt.tight_layout()
        out = os.path.join(FIG, f"model_{ 'cdt' if key=='improved' else key }.png")
        plt.savefig(out, dpi=150); plt.close()
        print("saved", out)


if __name__ == "__main__":
    main()

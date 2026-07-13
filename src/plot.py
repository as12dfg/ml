"""绘制「预测 vs 真实(Ground Truth)」曲线对比图。
对每个预测长度(90 / 365)，取最后一个测试窗口，把三种模型的预测与真实值画在一起，
便于直观比较。另外输出各模型单独的子图版本。
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_DIR = os.path.join(ROOT, "results", "predictions")
FIG_DIR = os.path.join(ROOT, "results", "figures")
MODELS = ["lstm", "transformer", "improved", "smd"]
LABELS = {"lstm": "LSTM", "transformer": "Transformer",
          "improved": "CDT-Net (ours)", "smd": "SMD-Net (ours, variant)"}
COLORS = {"lstm": "#1f77b4", "transformer": "#2ca02c",
          "improved": "#d62728", "smd": "#9467bd"}
HORIZONS = [90, 365]


def load(model, horizon):
    f = np.load(os.path.join(PRED_DIR, f"{model}_h{horizon}.npz"), allow_pickle=True)
    return f["pred"], f["true"], int(f["input_len"]), f["test_dates"]


def window_dates(test_dates, input_len, win_idx, horizon):
    start = win_idx + input_len
    return np.array(test_dates[start:start + horizon], dtype="datetime64[D]")


def plot_horizon(horizon, win="last"):
    os.makedirs(FIG_DIR, exist_ok=True)
    preds = {m: load(m, horizon) for m in MODELS}
    n_win = preds["lstm"][0].shape[0]
    w = n_win - 1 if win == "last" else int(win)
    _, true0, input_len, test_dates = preds["lstm"]
    x = window_dates(test_dates, input_len, w, horizon)
    truth = true0[w]

    # 合并对比图
    plt.figure(figsize=(13, 4.5))
    plt.plot(x, truth, color="black", lw=2.2, label="Ground Truth")
    for m in MODELS:
        plt.plot(x, preds[m][0][w], color=COLORS[m], lw=1.4, alpha=0.9, label=LABELS[m])
    plt.title(f"Daily Global Active Power — {horizon}-day forecast (test window, seed 0)")
    plt.ylabel("power (daily sum, kW·min)"); plt.xlabel("date")
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.legend(ncol=4, fontsize=9); plt.grid(alpha=0.3); plt.tight_layout()
    out = os.path.join(FIG_DIR, f"compare_h{horizon}.png")
    plt.savefig(out, dpi=150); plt.close()
    print("saved", out)

    # 三模型分面图
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for ax, m in zip(axes, MODELS):
        ax.plot(x, truth, color="black", lw=2, label="Ground Truth")
        ax.plot(x, preds[m][0][w], color=COLORS[m], lw=1.5, label=LABELS[m])
        ax.legend(loc="upper right", fontsize=9); ax.grid(alpha=0.3)
        ax.set_ylabel("kW·min")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].set_title(f"{horizon}-day forecast vs Ground Truth (per model, seed 0)")
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"facet_h{horizon}.png")
    plt.savefig(out, dpi=150); plt.close()
    print("saved", out)


if __name__ == "__main__":
    for h in HORIZONS:
        plot_horizon(h)

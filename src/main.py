"""实验主程序：对 {LSTM, Transformer, CDT-Net} × {短期90, 长期365} × 5 个随机种子
分别训练并在测试集上评测，记录 MSE/MAE 的均值与标准差，并保存 seed=0 的预测用于画图。

运行：
  /opt/anaconda3/bin/python -m src.main                # 完整实验（5 seeds）
  /opt/anaconda3/bin/python -m src.main --quick        # 快速验证（2 seeds, 少 epoch）
"""
import os
import time
import argparse
import numpy as np
import pandas as pd
import torch

from .dataset import PowerData
from .models import build_model, MODELS
from .engine import get_device, set_seed, train_one, evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
METRICS_DIR = os.path.join(ROOT, "results", "metrics")
PRED_DIR = os.path.join(ROOT, "results", "predictions")
HORIZONS = [90, 365]


def run(seeds, epochs, patience, batch_size, input_len=90):
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)
    device = get_device()
    print(f"device = {device} | seeds = {seeds} | epochs = {epochs}")

    rows = []
    for horizon in HORIZONS:
        data = PowerData(DATA, input_len=input_len, horizon=horizon, batch_size=batch_size)
        print(f"\n##### horizon = {horizon} | {data.summary()} #####")
        for model_name in MODELS:
            mses, maes = [], []
            for seed in seeds:
                set_seed(seed)
                gen = torch.Generator().manual_seed(seed)
                model = build_model(model_name, data.n_features, horizon,
                                    input_len=input_len, target_idx=data.target_idx)
                t0 = time.time()
                model = train_one(model, data, device, epochs=epochs, patience=patience,
                                  generator=gen)
                mse, mae, pred, true = evaluate(model, data, device)
                dt = time.time() - t0
                mses.append(mse); maes.append(mae)
                rows.append(dict(horizon=horizon, model=model_name, seed=seed,
                                 mse=mse, mae=mae, sec=round(dt, 1)))
                print(f"  {model_name:12s} seed={seed} MSE={mse:11,.1f} MAE={mae:8,.1f} ({dt:.0f}s)")
                if seed == seeds[0]:
                    np.savez(os.path.join(PRED_DIR, f"{model_name}_h{horizon}.npz"),
                             pred=pred, true=true, input_len=input_len,
                             test_dates=data.test_dates.astype("datetime64[D]").astype(str))
            print(f"  -> {model_name:12s} MSE {np.mean(mses):,.1f}±{np.std(mses):,.1f} | "
                  f"MAE {np.mean(maes):,.1f}±{np.std(maes):,.1f}")

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(METRICS_DIR, "raw_runs.csv"), index=False)

    summary = (raw.groupby(["horizon", "model"])
               .agg(mse_mean=("mse", "mean"), mse_std=("mse", "std"),
                    mae_mean=("mae", "mean"), mae_std=("mae", "std"))
               .reset_index())
    # 按作业期望的模型顺序排列
    order = {m: i for i, m in enumerate(MODELS)}
    summary["__o"] = summary["model"].map(order)
    summary = summary.sort_values(["horizon", "__o"]).drop(columns="__o").round(2)
    summary.to_csv(os.path.join(METRICS_DIR, "summary.csv"), index=False)
    print("\n========== SUMMARY (kW·min scale, mean ± std over seeds) ==========")
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 seeds, 少量 epoch，用于快速验证流程")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.epochs, args.patience = [0, 1], 15, 6
    run(args.seeds, args.epochs, args.patience, args.batch_size)

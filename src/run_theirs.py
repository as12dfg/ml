"""在【对方的数据划分】(data_theirs) 上跑我们的 3 个模型 × 2 长度 × 5 seed，
并计算朴素基线，结果写入 results/metrics/summary_theirs.csv。用于同数据对比。
"""
import os, time
import numpy as np, pandas as pd, torch
from .dataset import PowerData
from .models import build_model, MODELS
from .engine import get_device, set_seed, train_one, evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data_theirs")
OUTDIR = os.path.join(ROOT, "results", "metrics")
SEEDS = [0, 1, 2, 3, 4]
HORIZONS = [90, 365]


def naive(d, horizon):
    true = d.inverse_target(d.Y_te)
    pm = d.inverse_target(np.zeros_like(d.Y_te))
    last = d.X_te[:, -1, d.target_idx]
    pp = d.inverse_target(np.repeat(last[:, None], horizon, axis=1))
    return (float(np.mean((pm - true) ** 2)), float(np.mean(np.abs(pm - true))),
            float(np.mean((pp - true) ** 2)), float(np.mean(np.abs(pp - true))))


def main():
    dev = get_device()
    rows = []
    for h in HORIZONS:
        data = PowerData(DATA, horizon=h)
        mm, ma, pm, pa = naive(data, h)
        print(f"\n### horizon={h} | {data.summary()} | naive-mean MSE={mm:,.0f} MAE={ma:.0f}")
        rows.append(dict(horizon=h, model="naive-mean", mse_mean=mm, mse_std=0, mae_mean=ma, mae_std=0))
        rows.append(dict(horizon=h, model="persistence", mse_mean=pm, mse_std=0, mae_mean=pa, mae_std=0))
        for m in MODELS:
            mses, maes = [], []
            for s in SEEDS:
                set_seed(s); g = torch.Generator().manual_seed(s)
                model = build_model(m, data.n_features, h, input_len=90, target_idx=data.target_idx)
                model = train_one(model, data, dev, epochs=80, patience=12, generator=g)
                mse, mae, _, _ = evaluate(model, data, dev)
                mses.append(mse); maes.append(mae)
            print(f"  {m:12s} MSE {np.mean(mses):,.0f}±{np.std(mses):,.0f} | MAE {np.mean(maes):.1f}±{np.std(maes):.1f}")
            rows.append(dict(horizon=h, model=m, mse_mean=np.mean(mses), mse_std=np.std(mses),
                             mae_mean=np.mean(maes), mae_std=np.std(maes)))
    df = pd.DataFrame(rows).round(2)
    df.to_csv(os.path.join(OUTDIR, "summary_theirs.csv"), index=False)
    print("\n========== SUMMARY (their split, kW·min) ==========")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

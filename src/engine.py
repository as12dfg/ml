"""训练 / 评测引擎。
- 损失：标准化空间的 MSE；Adam + 梯度裁剪 + 验证集早停。
- 评测：把预测反标准化回原始 kW 量纲后计算 MSE 与 MAE。
"""
import random
import numpy as np
import torch
import torch.nn as nn


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    preds, trues = [], []
    for xb, yb in loader:
        out = model(xb.to(device))
        preds.append(out.cpu().numpy())
        trues.append(yb.numpy())
    if not preds:
        return np.empty((0,)), np.empty((0,))
    return np.concatenate(preds), np.concatenate(trues)


def train_one(model, data, device, epochs=60, lr=1e-3, patience=10,
              weight_decay=1e-4, clip=1.0, verbose=False, generator=None,
              return_history=False):
    train_loader, val_loader, _ = data.loaders(generator=generator)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    crit = nn.MSELoss()

    best_val, best_state, wait = float("inf"), None, 0
    history = {"train": [], "val": []}
    for ep in range(epochs):
        model.train()
        ep_loss, nb = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            ep_loss += loss.item(); nb += 1

        vp, vt = _predict(model, val_loader, device)
        val_mse = float(np.mean((vp - vt) ** 2))
        history["train"].append(ep_loss / max(nb, 1)); history["val"].append(val_mse)
        sched.step(val_mse)
        if val_mse < best_val - 1e-6:
            best_val, wait = val_mse, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if verbose:
            print(f"    epoch {ep:02d} val_mse(std)={val_mse:.4f} best={best_val:.4f}")
        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return (model, history) if return_history else model


def evaluate(model, data, device):
    """返回原始 kW 量纲下的 MSE、MAE，以及反标准化后的预测/真值矩阵 (N, H)。"""
    _, _, test_loader = data.loaders()
    ps, ts = _predict(model, test_loader, device)
    pred = data.inverse_target(ps)
    true = data.inverse_target(ts)
    mse = float(np.mean((pred - true) ** 2))
    mae = float(np.mean(np.abs(pred - true)))
    return mse, mae, pred, true

from __future__ import annotations
from typing import Callable, Tuple

import torch


# loss_fn: callable(model, batch, device) -> (loss_tensor, dict_of_metrics)
def generic_train_epoch(model, loader, optimizer, device, loss_fn: Callable) -> Tuple[float, dict]:
    model.train()
    total_loss = 0.0
    n = 0
    metrics_acc = {}
    for batch in loader:
        loss, metrics = loss_fn(model, batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        bs = next(iter(batch.values())).size(0)
        total_loss += loss.item() * bs
        n += bs
        # accumulate other metrics
        for k, v in (metrics or {}).items():
            metrics_acc.setdefault(k, 0.0)
            metrics_acc[k] += float(v) * bs
    if n == 0:
        return 0.0, {}
    for k in list(metrics_acc.keys()):
        metrics_acc[k] = metrics_acc[k] / n
    return total_loss / n, metrics_acc


def generic_eval_epoch(model, loader, device, loss_fn: Callable) -> Tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    n = 0
    metrics_acc = {}
    with torch.no_grad():
        for batch in loader:
            loss, metrics = loss_fn(model, batch, device)
            bs = next(iter(batch.values())).size(0)
            total_loss += loss.item() * bs
            n += bs
            for k, v in (metrics or {}).items():
                metrics_acc.setdefault(k, 0.0)
                metrics_acc[k] += float(v) * bs
    if n == 0:
        return 0.0, {}
    for k in list(metrics_acc.keys()):
        metrics_acc[k] = metrics_acc[k] / n
    return total_loss / n, metrics_acc

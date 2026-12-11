"""Chưng cất tri thức: nhãn mềm = trung bình sigmoid(logit_thầy / T) trên các cửa sổ train KHÔNG augment."""

from __future__ import annotations

import numpy as np

from falldet.config import load_config
from falldet.features import gather_window
from falldet.inference import load_predictor


def soften(prob: np.ndarray, temperature: float) -> np.ndarray:
    """sigmoid(logit(p) / T), tính từ xác suất."""
    p = np.clip(np.asarray(prob, np.float64), 1e-7, 1 - 1e-7)
    return 1.0 / (1.0 + np.exp(-np.log(p / (1 - p)) / temperature))


def teacher_probs(run_dirs, ds, temperature: float, device: str = "cpu", batch_size: int = 1024) -> np.ndarray:
    """Xác suất làm mềm (trung bình các thầy) cho mọi cửa sổ trong `ds.all_index`, theo thứ tự hàng."""
    teachers = [load_predictor(r, load_config(f"{r}/config.yaml"), device) for r in run_dirs]
    out = np.zeros(len(ds.all_index), np.float64)
    for s in range(0, len(ds.all_index), batch_size):
        rows = ds.all_index[s : s + batch_size]
        J = np.stack([gather_window(ds.items[i]["joints"], e, ds.window) for i, e, *_ in rows])
        G = np.stack([gather_window(ds.items[i]["glob"], e, ds.window) for i, e, *_ in rows])
        for t in teachers:
            out[s : s + len(rows)] += soften(t.predict_proba(J, G), temperature)
    return (out / len(teachers)).astype(np.float32)


def distill_loss(logit, soft_target, temperature: float):
    """T² · BCE(logit / T, nhãn mềm): nhân T² để độ lớn gradient không phụ thuộc T."""
    from torch.nn.functional import binary_cross_entropy_with_logits as bce

    return bce(logit / temperature, soft_target) * temperature**2

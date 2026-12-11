"""Chạy mô hình trên toàn bộ video theo kiểu trực tuyến: cứ `stride` frame cập nhật một lần,
mỗi lần chỉ nhìn cửa sổ quá khứ kết thúc tại frame hiện tại."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from falldet.features import gather_window


class Predictor:
    """Bọc mô hình torch hoặc RuleModel với cùng giao diện predict_proba(joints, glob) -> (B,)."""

    def __init__(self, model, device: str = "cpu", use_global: bool = True):
        self.model = model
        self.device = device
        self.use_global = use_global
        if getattr(model, "is_torch", False):
            model.to(device).eval()

    def predict_proba(self, joints: np.ndarray, glob: np.ndarray) -> np.ndarray:
        if not self.use_global:
            glob = np.zeros_like(glob)
        if not getattr(self.model, "is_torch", False):
            return self.model.predict_proba(joints, glob)
        import torch

        with torch.no_grad():
            j = torch.from_numpy(np.ascontiguousarray(joints, np.float32)).to(self.device)
            g = torch.from_numpy(np.ascontiguousarray(glob, np.float32)).to(self.device)
            return torch.sigmoid(self.model(j, g)).cpu().numpy()


def predict_sequence(predictor: Predictor, joints, glob, window: int, stride: int, batch_size: int = 1024):
    """Trả về (end_idx, prob) với end_idx = 0, stride, 2*stride, ..."""
    ends = np.arange(0, len(joints), stride)
    probs = np.empty(len(ends), np.float32)
    for s in range(0, len(ends), batch_size):
        chunk = ends[s : s + batch_size]
        J = np.stack([gather_window(joints, e, window) for e in chunk])
        G = np.stack([gather_window(glob, e, window) for e in chunk])
        probs[s : s + len(chunk)] = predictor.predict_proba(J, G)
    return ends, probs


def load_predictor(run_dir: str | Path, cfg: dict, device: str = "cpu") -> Predictor:
    from falldet.models import build_model

    model = build_model(cfg)
    if getattr(model, "is_torch", False):
        import torch

        state = torch.load(Path(run_dir) / "best.pt", map_location="cpu")
        model.load_state_dict(state["model"])
    return Predictor(model, device, use_global=cfg["features"]["use_global"])

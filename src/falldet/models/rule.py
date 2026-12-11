"""Baseline không học sâu: ngã = hông hạ nhanh + thân nghiêng.

score = min(max_vy_trong_horizon / th_vy, góc_thân_hiện_tại / th_angle)
prob  = score / (1 + score)   -> prob >= 0.5 tương đương cả hai điều kiện vượt ngưỡng.
"""

from __future__ import annotations

import numpy as np


class RuleModel:
    is_torch = False

    def __init__(self, th_vy: float = 0.5, th_angle: float = 0.33, vy_horizon_s: float = 1.0, fps: float = 15):
        self.th_vy = th_vy
        self.th_angle = th_angle
        self.horizon = max(1, int(round(vy_horizon_s * fps)))

    def predict_proba(self, joints: np.ndarray, glob: np.ndarray) -> np.ndarray:
        """joints (B,W,17,3), glob (B,W,6) -> (B,). Chỉ dùng đặc trưng toàn thân."""
        vy = glob[:, -self.horizon :, 3].max(axis=1)  # vy > 0: hông đi xuống trong ảnh
        angle = glob[:, -1, 4]
        score = np.minimum(np.clip(vy, 0, None) / self.th_vy, angle / self.th_angle)
        score = np.clip(score, 0, None)
        return score / (1.0 + score)

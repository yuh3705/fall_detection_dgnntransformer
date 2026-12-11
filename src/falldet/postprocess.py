"""Hậu xử lý: biến chuỗi xác suất thành cảnh báo rời rạc.

Phát cảnh báo khi có ít nhất k trong n lần cập nhật gần nhất vượt ngưỡng,
sau đó khóa `cooldown_s` giây để không báo lặp cho cùng một lần ngã.
k=1, n=1, cooldown_s=0 tương đương "không hậu xử lý" (dùng cho ablation E3).
"""

from __future__ import annotations

from collections import deque

import numpy as np


class OnlineAlerter:
    def __init__(self, threshold: float, k: int = 3, n: int = 5, cooldown_s: float = 10.0):
        if k > n:
            raise ValueError("k phải <= n")
        self.threshold, self.k, self.cooldown_s = threshold, k, cooldown_s
        self.hist: deque[bool] = deque(maxlen=n)
        self.last_alert = -np.inf

    def update(self, t: float, prob: float) -> bool:
        self.hist.append(prob >= self.threshold)
        if t - self.last_alert < self.cooldown_s:
            return False
        if sum(self.hist) >= self.k:
            self.last_alert = t
            return True
        return False


def alerts_from_probs(times, probs, threshold: float, k: int, n: int, cooldown_s: float) -> list[float]:
    alerter = OnlineAlerter(threshold, k, n, cooldown_s)
    return [float(t) for t, p in zip(times, probs) if alerter.update(float(t), float(p))]

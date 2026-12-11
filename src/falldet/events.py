"""Đánh giá theo sự kiện trên video chưa cắt.

Một lần ngã [s, e] được tính là PHÁT HIỆN nếu có cảnh báo trong [s, e + tol].
- Cảnh báo đầu tiên trong cửa sổ của một lần ngã chưa ghép -> TP (ghép một-một).
- Cảnh báo khác rơi vào cửa sổ của lần ngã đã ghép -> duplicate (báo cáo riêng, không tính FA).
- Cảnh báo trong vùng ignore -> bỏ qua.
- Còn lại -> cảnh báo giả (FA).
Giờ ADL = thời lượng video trừ hợp các cửa sổ ngã và vùng ignore.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class VideoEval:
    n_events: int = 0
    tp: int = 0
    fa: int = 0
    duplicates: int = 0
    ignored: int = 0
    adl_seconds: float = 0.0
    latencies: list = field(default_factory=list)


def _union_length(intervals, lo: float, hi: float) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted((max(lo, s), min(hi, e)) for s, e in intervals):
        if e <= s:
            continue
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def evaluate_video(alerts, events, ignore, duration: float, tol: float) -> VideoEval:
    windows = [(s, e + tol) for s, e in events]
    matched = [False] * len(windows)
    r = VideoEval(n_events=len(events))
    for a in sorted(alerts):
        inside = [i for i, (ws, we) in enumerate(windows) if ws <= a <= we]
        free = [i for i in inside if not matched[i]]
        if free:
            i = free[0]
            matched[i] = True
            r.tp += 1
            r.latencies.append(a - events[i][0])
        elif inside:
            r.duplicates += 1
        elif any(s <= a <= e for s, e in ignore):
            r.ignored += 1
        else:
            r.fa += 1
    r.adl_seconds = max(0.0, duration - _union_length(windows + list(ignore), 0.0, duration))
    return r


def aggregate(results: list[VideoEval]) -> dict:
    n = sum(r.n_events for r in results)
    tp = sum(r.tp for r in results)
    fa = sum(r.fa for r in results)
    hours = sum(r.adl_seconds for r in results) / 3600.0
    lat = np.array([x for r in results for x in r.latencies], float)
    recall = tp / n if n else float("nan")
    precision = tp / (tp + fa) if (tp + fa) else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {
        "n_events": n,
        "tp": tp,
        "fa": fa,
        "duplicates": sum(r.duplicates for r in results),
        "adl_hours": hours,
        "event_recall": recall,
        "event_precision": precision,
        "event_f1": f1,
        "fa_per_hour": fa / hours if hours > 0 else float("nan"),
        "latency_median_s": float(np.median(lat)) if len(lat) else float("nan"),
        "latency_p95_s": float(np.percentile(lat, 95)) if len(lat) else float("nan"),
        "n_videos": len(results),
    }


def select_threshold(curve: list[dict], max_fa_per_hour: float) -> tuple[float, str]:
    """Trên validation: recall cao nhất với FA/h <= giới hạn (hòa thì chọn ngưỡng cao hơn); không có thì F1 cao nhất."""
    ok = [c for c in curve if c["fa_per_hour"] <= max_fa_per_hour and not np.isnan(c["event_recall"])]
    if ok:
        best = max(ok, key=lambda c: (c["event_recall"], c["threshold"]))
        return best["threshold"], f"max recall với FA/h <= {max_fa_per_hour}"
    best = max(curve, key=lambda c: (c["event_f1"], c["threshold"]))
    return best["threshold"], "không ngưỡng nào đạt giới hạn FA/h -> max event F1"

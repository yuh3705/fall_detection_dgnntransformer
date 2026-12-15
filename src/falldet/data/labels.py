"""Ánh xạ nhãn gốc -> NGÃ (1) / ADL (0) / BỎ QUA (-1) theo `configs/label_map.yaml`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FALL, ADL, IGNORE = 1, 0, -1
_EPS = 1e-6


def load_label_map(path: str | Path) -> dict:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {
        "fall": set(d.get("fall") or []),
        "ignore": set(d.get("ignore") or []),
        "unlabeled": d.get("unlabeled", "ignore"),  # "ignore" | "adl" như trong YAML
        "merge_gap_s": float(d.get("merge_gap_s", 0.0)),
    }


def _unlabeled(lm: dict) -> int:
    """Giá trị gán cho phần không có nhãn: chấp nhận "ignore"/"adl" (YAML) hoặc số -1/0."""
    u = lm.get("unlabeled", "ignore")
    if isinstance(u, str):
        return IGNORE if u.strip().lower() == "ignore" else ADL
    return int(u)


def map_label(raw: str, lm: dict) -> int:
    if raw in lm["fall"]:
        return FALL
    if raw in lm["ignore"]:
        return IGNORE
    return ADL


def _merge(intervals: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1] + gap + _EPS:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _rows(seg: pd.DataFrame, lm: dict):
    for s, e, lab in zip(seg["start_s"], seg["end_s"], seg["label"]):
        yield float(s), float(e), map_label(str(lab), lm)


def fall_events(seg: pd.DataFrame, lm: dict) -> list[tuple[float, float]]:
    """Các lần ngã (start_s, end_s); đoạn ngã cách nhau <= merge_gap_s được gộp thành một."""
    return _merge([(s, e) for s, e, y in _rows(seg, lm) if y == FALL], lm["merge_gap_s"])


def ignore_intervals(seg: pd.DataFrame, lm: dict, duration: float) -> list[tuple[float, float]]:
    """Vùng bỏ qua trong [0, duration]: đoạn có nhãn ignore + phần không có nhãn (nếu unlabeled: ignore)."""
    rows = list(_rows(seg, lm))
    out = [(s, e) for s, e, y in rows if y == IGNORE]
    if _unlabeled(lm) == IGNORE:
        t = 0.0
        for s, e in _merge([(s, e) for s, e, _ in rows], 0.0):
            if s > t + _EPS:
                out.append((t, s))
            t = max(t, e)
        if duration > t + _EPS:
            out.append((t, float(duration)))
    return [(s, min(e, float(duration))) for s, e in _merge(out, 0.0) if s < duration]


def frame_labels(seg: pd.DataFrame, times, lm: dict) -> np.ndarray:
    """Nhãn tại từng mốc thời gian; chồng lấn thì ưu tiên NGÃ > BỎ QUA > ADL."""
    t = np.asarray(times, np.float64)
    y = np.full(len(t), _unlabeled(lm), np.int8)
    rows = list(_rows(seg, lm))
    for target in (ADL, IGNORE, FALL):
        for s, e, lab in rows:
            if lab == target:
                y[(t >= s) & (t < e)] = target
    return y

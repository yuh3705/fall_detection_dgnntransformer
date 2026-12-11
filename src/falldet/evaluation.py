"""Gộp dự đoán của nhiều video thành chỉ số sự kiện + chỉ số cửa sổ."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from falldet.data import io
from falldet.data.labels import IGNORE, fall_events, ignore_intervals, load_label_map
from falldet.events import aggregate, evaluate_video
from falldet.postprocess import alerts_from_probs


def preds_dir(run_dir, dataset: str, split: str) -> Path:
    return Path(run_dir) / "preds" / f"{dataset}_{split}"


def load_preds(run_dir, dataset: str, split: str) -> dict[str, dict]:
    d = preds_dir(run_dir, dataset, split)
    files = sorted(d.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"Chưa có dự đoán trong {d}. Chạy scripts/predict.py trước.")
    out = {}
    for f in files:
        with np.load(f) as z:
            out[f.stem] = {k: z[k] for k in z.files}
    return out


def video_ground_truth(cfg: dict, dataset: str, durations: dict[str, float]) -> dict[str, dict]:
    """durations: video_id -> thời lượng (giây); cần để coi phần không có nhãn là vùng bỏ qua khi unlabeled=ignore."""
    lm = load_label_map(cfg["data"]["label_map"])
    seg = io.load_segments(cfg["paths"]["processed_dir"], dataset)
    gt = {}
    for vid, dur in durations.items():
        s = seg[seg["video_id"] == vid]
        gt[vid] = {"events": fall_events(s, lm), "ignore": ignore_intervals(s, lm, float(dur))}
    return gt


def event_metrics(preds: dict, gt: dict, threshold: float, pp: dict, tol: float) -> dict:
    results = []
    for vid, p in preds.items():
        alerts = alerts_from_probs(p["t"], p["prob"], threshold, pp["k"], pp["n"], pp["cooldown_s"])
        results.append(evaluate_video(alerts, gt[vid]["events"], gt[vid]["ignore"], float(p["duration"]), tol))
    m = aggregate(results)
    m["threshold"] = float(threshold)
    return m


def threshold_grid(cfg: dict) -> np.ndarray:
    g = cfg["eval"]["thresholds"]
    grid = np.arange(g["start"], g["stop"] + 1e-9, g["step"])
    return np.unique(np.round(np.r_[grid, g.get("extra", [])], 4))


def curve(preds: dict, gt: dict, cfg: dict) -> list[dict]:
    return [event_metrics(preds, gt, th, cfg["postprocess"], cfg["eval"]["tolerance_s"]) for th in threshold_grid(cfg)]


def window_metrics(preds: dict, threshold: float) -> dict:
    y = np.concatenate([p["label"] for p in preds.values()])
    s = np.concatenate([p["prob"] for p in preds.values()])
    keep = y != IGNORE
    y, s = y[keep], s[keep]
    if y.min() == y.max():
        return {"window_pr_auc": float("nan"), "window_f1": float("nan")}
    return {
        "window_pr_auc": float(average_precision_score(y, s)),
        "window_f1": float(f1_score(y, s >= threshold)),
        "window_pos_rate": float(y.mean()),
    }

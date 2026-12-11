"""Kiểm tra dữ liệu (data audit): số video, số người, số lần ngã, giờ ADL theo split; tỷ lệ mất pose.

python scripts/inspect_data.py --config configs/base.yaml --dataset safer
"""

import argparse

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.data import io
from falldet.data.labels import fall_events, ignore_intervals, load_label_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cfg = load_config(a.config, a.set)
    p = cfg["paths"]
    lm = load_label_map(cfg["data"]["label_map"])

    videos = io.load_videos(p["processed_dir"], a.dataset)
    seg = io.load_segments(p["processed_dir"], a.dataset)
    try:
        splits = io.load_splits(p["processed_dir"], a.dataset)
        videos = videos.merge(splits, on="video_id", how="left")
    except FileNotFoundError:
        videos["split"] = "chưa chia"

    rows = []
    for v in videos.itertuples():
        s = seg[seg["video_id"] == v.video_id]
        ev = fall_events(s, lm)
        dur = float(s["end_s"].max()) if len(s) else 0.0
        pose_missing = np.nan
        pp = io.pose_path(p["pose_dir"], a.dataset, v.video_id)
        if pp.exists():
            pose = io.load_pose(p["pose_dir"], a.dataset, v.video_id)
            pose_missing = 1.0 - pose["valid"].mean()
            dur = float(pose["t"][-1])
        ign = ignore_intervals(s, lm, dur)
        rows.append({
            "split": v.split, "subject_id": v.subject_id, "video_id": v.video_id, "duration_h": dur / 3600,
            "n_falls": len(ev), "ignore_h": sum(e - s for s, e in ign) / 3600, "pose_missing": pose_missing,
            "has_pose": pp.exists(),
        })
    df = pd.DataFrame(rows)
    summary = df.groupby("split").agg(
        videos=("video_id", "count"), subjects=("subject_id", "nunique"), hours=("duration_h", "sum"),
        falls=("n_falls", "sum"), ignore_hours=("ignore_h", "sum"), pose_cached=("has_pose", "sum"),
        pose_missing_mean=("pose_missing", "mean"),
    )
    pd.set_option("display.width", 160)
    print(summary.round(3))
    print("\nNhãn gốc (số đoạn):")
    print(seg["label"].value_counts().to_string())
    no_fall = (df["n_falls"] == 0).sum()
    print(f"\n{no_fall}/{len(df)} video không có lần ngã nào (ADL thuần).")


if __name__ == "__main__":
    main()

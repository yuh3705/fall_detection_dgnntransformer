"""Đọc/ghi định dạng chuẩn `data/processed/<dataset>/{videos,segments,splits}.csv` (docs/data.md)
và cache pose `data/pose/<dataset>/<video_id>.npz`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _read(processed_dir: str | Path, dataset: str, name: str) -> pd.DataFrame:
    p = Path(processed_dir) / dataset / name
    if not p.is_file():
        raise FileNotFoundError(p)
    df = pd.read_csv(p)
    if "video_id" in df.columns:
        df["video_id"] = df["video_id"].astype(str)
    return df


def load_videos(processed_dir: str | Path, dataset: str) -> pd.DataFrame:
    return _read(processed_dir, dataset, "videos.csv")


def load_segments(processed_dir: str | Path, dataset: str) -> pd.DataFrame:
    return _read(processed_dir, dataset, "segments.csv")


def load_splits(processed_dir: str | Path, dataset: str) -> pd.DataFrame:
    return _read(processed_dir, dataset, "splits.csv")


def videos_in_split(processed_dir: str | Path, dataset: str, split: str) -> list[str]:
    """Danh sách video_id của một split ("all" = mọi video), theo thứ tự trong videos.csv."""
    vids = load_videos(processed_dir, dataset)
    if split == "all":
        return vids["video_id"].tolist()
    sp = load_splits(processed_dir, dataset)
    keep = set(sp.loc[sp["split"] == split, "video_id"])
    return [v for v in vids["video_id"] if v in keep]


def filter_cameras(video_ids, processed_dir: str | Path, dataset: str, cameras) -> list[str]:
    """Giữ các video thuộc các góc `cameras`; None/rỗng = giữ tất cả."""
    video_ids = list(video_ids)
    if not cameras:
        return video_ids
    if isinstance(cameras, str):
        cameras = [cameras]
    vids = load_videos(processed_dir, dataset)
    cam = dict(zip(vids["video_id"], vids["camera_id"].astype(str)))
    want = {str(c) for c in cameras}
    return [v for v in video_ids if cam.get(v) in want]


def camera_tag(cameras) -> str:
    """Hậu tố tên file khi lọc theo góc camera: None -> "", ["d02"] -> "_d02"."""
    if not cameras:
        return ""
    if isinstance(cameras, str):
        cameras = [cameras]
    return "_" + "-".join(str(c) for c in cameras)


def pose_path(pose_dir: str | Path, dataset: str, video_id: str) -> Path:
    return Path(pose_dir) / dataset / f"{video_id}.npz"


def save_pose(path: str | Path, t, kpts, bbox, valid, fps: float) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t=np.asarray(t, np.float64), kpts=np.asarray(kpts, np.float32),
                        bbox=np.asarray(bbox, np.float32), valid=np.asarray(valid, bool), fps=np.float64(fps))


def load_pose(pose_dir: str | Path, dataset: str, video_id: str) -> dict:
    with np.load(pose_path(pose_dir, dataset, video_id)) as z:
        out = {k: z[k] for k in z.files}
    out["fps"] = float(out["fps"])
    return out

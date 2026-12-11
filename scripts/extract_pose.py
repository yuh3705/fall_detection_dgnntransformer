"""Trích pose YOLO cho mọi video trong videos.csv và lưu cache .npz (bỏ qua video đã có cache).

python scripts/extract_pose.py --config configs/base.yaml --dataset safer
python scripts/extract_pose.py --config configs/base.yaml --dataset safer --camera cam1 --limit 5
"""

import argparse
import time

from tqdm import tqdm

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.data.io import load_videos, pose_path, save_pose
from falldet.pose import PoseExtractor, extract_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--camera", help="Chỉ trích các video có camera_id này")
    ap.add_argument("--limit", type=int, help="Chỉ chạy N video đầu (để thử)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)

    videos = load_videos(cfg["paths"]["processed_dir"], a.dataset)
    if a.camera:
        videos = videos[videos["camera_id"].astype(str) == a.camera]
    if a.limit:
        videos = videos.head(a.limit)

    pc = cfg["pose"]
    ext = PoseExtractor(pc["model"], pc["conf"], pc["imgsz"], pc["device"])
    fps = cfg["data"]["fps"]
    t0, n_frames = time.time(), 0
    for row in tqdm(videos.itertuples(), total=len(videos)):
        out = pose_path(cfg["paths"]["pose_dir"], a.dataset, row.video_id)
        if out.exists() and not a.overwrite:
            continue
        t, k, b, v = extract_video(ext, row.video_path, fps, fps_hint=float(row.fps) or None)
        save_pose(out, t, k, b, v, fps)
        n_frames += len(t)
    dt = time.time() - t0
    if n_frames:
        print(f"{n_frames} frame trong {dt:.0f}s ({n_frames / dt:.1f} frame/s)")


if __name__ == "__main__":
    main()

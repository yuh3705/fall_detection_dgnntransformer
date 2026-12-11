"""Chạy mô hình đã train (hoặc baseline luật) trên toàn bộ video của một split, mô phỏng chạy trực tuyến.

python scripts/predict.py --run runs/e1_tcn_s0 --dataset safer --split val
python scripts/predict.py --run runs/e1_tcn_s0 --dataset imvia --split test
"""

import argparse
import time

import numpy as np
from tqdm import tqdm

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.data import io
from falldet.data.labels import frame_labels, load_label_map
from falldet.evaluation import preds_dir
from falldet.features import video_features
from falldet.inference import load_predictor, predict_sequence
from falldet.utils import resolve_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test", help="train | val | test | all")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    cfg = load_config(f"{a.run}/config.yaml")
    p = cfg["paths"]
    lm = load_label_map(cfg["data"]["label_map"])
    predictor = load_predictor(a.run, cfg, resolve_device(a.device))
    segments = io.load_segments(p["processed_dir"], a.dataset)
    out_dir = preds_dir(a.run, a.dataset, a.split)
    out_dir.mkdir(parents=True, exist_ok=True)

    W, stride, fps = cfg["data"]["window"], cfg["inference"]["stride"], cfg["data"]["fps"]
    t0, n_updates = time.time(), 0
    for vid in tqdm(io.videos_in_split(p["processed_dir"], a.dataset, a.split)):
        pose = io.load_pose(p["pose_dir"], a.dataset, vid)
        joints, glob = video_features(pose)
        ends, prob = predict_sequence(predictor, joints, glob, W, stride, cfg["inference"]["batch_size"])
        labels = frame_labels(segments[segments["video_id"] == vid], pose["t"], lm)
        np.savez_compressed(
            out_dir / f"{vid}.npz",
            t=pose["t"][ends], prob=prob, label=labels[ends],
            conf=pose["kpts"][ends, :, 2].mean(1), valid=pose["valid"][ends],
            duration=np.float64(pose["t"][-1] + 1.0 / fps),
        )
        n_updates += len(ends)
    dt = time.time() - t0
    print(f"{n_updates} lần cập nhật trong {dt:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()

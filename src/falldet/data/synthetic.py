"""Dữ liệu tổng hợp (người que COCO-17) để chạy thử pipeline khi chưa có dữ liệu thật. KHÔNG dùng số liệu của nó.

Mỗi video là chuỗi hoạt động: đứng, đi, ngồi xuống, cúi, nằm xuống chủ động (ADL) và ngã (đổ nhanh sang ngang rồi nằm).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from falldet.data import io

FPS = 15.0
# khung xương đứng thẳng trong hệ tọa độ thân (đơn vị = chiều cao người, gốc ở chân, trục y hướng lên)
_UP = np.array([
    [0.00, 0.93],                                # 0 mũi
    [-0.02, 0.95], [0.02, 0.95],                 # 1, 2 mắt
    [-0.05, 0.93], [0.05, 0.93],                 # 3, 4 tai
    [-0.11, 0.80], [0.11, 0.80],                 # 5, 6 vai
    [-0.14, 0.63], [0.14, 0.63],                 # 7, 8 khuỷu
    [-0.15, 0.48], [0.15, 0.48],                 # 9, 10 cổ tay
    [-0.07, 0.52], [0.07, 0.52],                 # 11, 12 hông
    [-0.07, 0.27], [0.07, 0.27],                 # 13, 14 gối
    [-0.07, 0.02], [0.07, 0.02],                 # 15, 16 mắt cá
], np.float32)


def _pose(theta: float, crouch: float, cx: float, ground_y: float, height: float) -> np.ndarray:
    """Tọa độ ảnh (17, 2) [0, 1] (y hướng xuống) của người que.
    theta: góc nghiêng cả thân quanh chân (0 đứng, pi/2 nằm ngang); crouch ∈ [0, 1]: gập gối/hông (ngồi, cúi);
    cx: tâm ngang; ground_y: vị trí chân trong ảnh; height: chiều cao người (tỷ lệ chiều cao ảnh)."""
    p = _UP.copy()
    if crouch > 0:  # hạ phần trên gối xuống, đẩy gối ra trước
        drop = 0.25 * crouch
        p[:13, 1] -= drop
        p[13:15, 0] += 0.12 * crouch
        p[13:15, 1] -= 0.08 * crouch
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, s], [-s, c]], np.float32)  # quay theo chiều kim đồng hồ: thân đổ sang phải
    p = p @ rot.T
    xy = np.empty_like(p)
    xy[:, 0] = cx + p[:, 0] * height * 0.6
    xy[:, 1] = ground_y - p[:, 1] * height
    return xy


def _video(rng, duration: float, height: float, noise: float):
    """Chuỗi hoạt động -> (kpts (T,17,3), bbox (T,4), valid (T,), đoạn nhãn)."""
    T = int(duration * FPS)
    theta, crouch, cx = np.zeros(T), np.zeros(T), np.zeros(T)
    segs, t = [], 0
    x = rng.uniform(0.3, 0.7)
    acts = ["stand", "walk", "sitting_down", "bend", "lie_down", "fall"]
    while t < T:
        a = rng.choice(acts, p=[0.15, 0.3, 0.15, 0.15, 0.1, 0.15])
        if a in ("stand", "walk"):
            n = int(rng.uniform(2, 6) * FPS)
            v = rng.uniform(-0.05, 0.05) if a == "walk" else 0.0
            for k in range(min(n, T - t)):
                x = float(np.clip(x + v / FPS, 0.15, 0.85))
                cx[t + k] = x
            segs.append((t, t + n, a))
        else:
            dn = int((rng.uniform(0.6, 1.0) if a == "fall" else rng.uniform(1.5, 2.5)) * FPS)  # ngã nhanh
            hold = int(rng.uniform(2, 4) * FPS)
            up = int(rng.uniform(1.5, 2.5) * FPS)
            n = dn + hold + up
            tgt_th = {"fall": np.pi / 2 * rng.uniform(0.9, 1.0), "lie_down": np.pi / 2, "bend": 0.9, "sitting_down": 0.15}[a]
            tgt_cr = {"fall": 0.1, "lie_down": 0.3, "bend": 0.2, "sitting_down": 1.0}[a]
            prof = np.r_[np.linspace(0, 1, dn) ** (2 if a == "fall" else 1), np.ones(hold), np.linspace(1, 0, up)]
            for k in range(min(n, T - t)):
                theta[t + k], crouch[t + k], cx[t + k] = tgt_th * prof[k], tgt_cr * prof[k], x
            if a == "fall":
                segs += [(t, t + dn, "fall"), (t + dn, t + dn + hold, "post_fall_lying_down"),
                         (t + dn + hold, t + n, "getting_up")]
            else:
                segs.append((t, t + n, a))
        t += n
    ground = rng.uniform(0.75, 0.92)
    xy = np.stack([_pose(theta[i], crouch[i], cx[i], ground, height) for i in range(T)])
    xy += rng.normal(0, noise, xy.shape)
    conf = np.clip(rng.normal(0.85, 0.08, (T, 17)), 0, 1)
    valid = rng.random(T) > 0.02
    kpts = np.concatenate([xy, conf[..., None]], -1).astype(np.float32)
    kpts[~valid] = 0
    bbox = np.concatenate([xy.min(1), xy.max(1)], 1).astype(np.float32)
    bbox[~valid] = 0
    rows = [(s / FPS, min(e, T) / FPS, lab) for s, e, lab in segs if s < T]
    return kpts, bbox, valid, rows


def generate(processed_dir, pose_dir, dataset: str, n_subjects: int, videos_per_subject: int, duration: float,
             height: float = 0.4, noise: float = 0.003, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    videos, segs = [], []
    for s in range(n_subjects):
        h = height * rng.uniform(0.85, 1.15)
        for k in range(videos_per_subject):
            vid = f"{dataset}_s{s:02d}_v{k}"
            kpts, bbox, valid, rows = _video(rng, duration, h, noise)
            t = np.arange(len(kpts)) / FPS
            io.save_pose(io.pose_path(pose_dir, dataset, vid), t, kpts, bbox, valid, FPS)
            videos.append({"video_id": vid, "dataset": dataset, "subject_id": f"{dataset}_s{s:02d}", "session_id": vid,
                           "camera_id": "cam0", "video_path": "", "fps": FPS})
            segs += [(vid, a, b, lab) for a, b, lab in rows]
    out = Path(processed_dir) / dataset
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(videos).to_csv(out / "videos.csv", index=False)
    pd.DataFrame(segs, columns=["video_id", "start_s", "end_s", "label"]).to_csv(out / "segments.csv", index=False)

"""Trích pose bằng Ultralytics YOLO-Pose (mặc định yolo26n-pose.pt) và resample nhân quả về `fps` mục tiêu."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from falldet.features import L_HIP, R_HIP, NUM_JOINTS

EMPTY_KPT = np.zeros((NUM_JOINTS, 3), np.float32)
EMPTY_BOX = np.zeros(4, np.float32)


def iter_frames(video_path: str, fps_hint: float | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Duyệt (timestamp_giây, frame BGR). Hỗ trợ file video hoặc thư mục ảnh (sắp xếp theo tên)."""
    import cv2

    p = Path(video_path)
    if p.is_dir():
        if not fps_hint:
            raise ValueError(f"Thư mục ảnh {p} cần fps trong videos.csv")
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
        for i, f in enumerate(files):
            yield i / fps_hint, cv2.imread(str(f))
        return
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise IOError(f"Không mở được video: {p}")
    native = cap.get(cv2.CAP_PROP_FPS) or fps_hint or 30.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield i / native, frame
        i += 1
    cap.release()


def select_person(kpts_px: np.ndarray, boxes_px: np.ndarray, box_conf: np.ndarray, w: int, h: int,
                  prev_hip: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Chọn người chính: gần vị trí hông trước đó nhất; nếu chưa có thì conf * diện tích lớn nhất."""
    if len(boxes_px) == 0:
        return None
    scale = np.array([w, h], np.float32)
    kn = kpts_px.copy().astype(np.float32)
    kn[..., :2] /= scale
    bn = boxes_px.astype(np.float32) / np.array([w, h, w, h], np.float32)
    if prev_hip is not None:
        hips = (kn[:, L_HIP, :2] + kn[:, R_HIP, :2]) / 2
        i = int(np.argmin(np.linalg.norm(hips - prev_hip, axis=1)))
    else:
        area = (bn[:, 2] - bn[:, 0]) * (bn[:, 3] - bn[:, 1])
        i = int(np.argmax(box_conf * area))
    return kn[i], bn[i]


class PoseExtractor:
    def __init__(self, model: str = "yolo26n-pose.pt", conf: float = 0.25, imgsz: int = 640, device: str | None = None):
        from ultralytics import YOLO

        self.model = YOLO(model)
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.prev_hip: np.ndarray | None = None

    def reset(self) -> None:
        self.prev_hip = None

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        h, w = frame.shape[:2]
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return EMPTY_KPT, EMPTY_BOX, False
        sel = select_person(r.keypoints.data.cpu().numpy(), r.boxes.xyxy.cpu().numpy(),
                            r.boxes.conf.cpu().numpy(), w, h, self.prev_hip)
        if sel is None:
            return EMPTY_KPT, EMPTY_BOX, False
        k, b = sel
        self.prev_hip = (k[L_HIP, :2] + k[R_HIP, :2]) / 2
        return k, b, True


def extract_video(extractor: PoseExtractor, video_path: str, target_fps: float, fps_hint: float | None = None):
    """Resample nhân quả: tại mỗi mốc thời gian mục tiêu, lấy frame đầu tiên có timestamp >= mốc đó."""
    extractor.reset()
    dt = 1.0 / target_fps
    next_t = 0.0
    ts, ks, bs, vs = [], [], [], []
    for t, frame in iter_frames(video_path, fps_hint):
        if t + 1e-6 < next_t:
            continue
        k, b, ok = extractor(frame)
        ts.append(next_t)
        ks.append(k)
        bs.append(b)
        vs.append(ok)
        next_t += dt
        while next_t <= t:  # video gốc thưa hơn mục tiêu: lặp lại frame này
            ts.append(next_t)
            ks.append(k)
            bs.append(b)
            vs.append(ok)
            next_t += dt
    return np.array(ts), np.array(ks, np.float32), np.array(bs, np.float32), np.array(vs, bool)

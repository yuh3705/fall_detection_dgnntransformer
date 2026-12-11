"""Tiền xử lý pose -> đặc trưng. Mọi phép tính đều NHÂN QUẢ (chỉ dùng hiện tại và quá khứ).

Đầu vào cho mỗi video (sau khi resample về `fps`):
    kpts  (T, 17, 3)  x, y theo ảnh chuẩn hóa [0, 1] + confidence, thứ tự khớp COCO-17
    bbox  (T, 4)      x1, y1, x2, y2 chuẩn hóa
    valid (T,)        có phát hiện người hay không

Đầu ra:
    joints (T, 17, 3) tọa độ tương đối theo tâm hông / chiều dài thân + confidence
    glob   (T, 6)     hip_x, hip_y, vx, vy, góc thân, log(rộng/cao bbox)
"""

from __future__ import annotations

import numpy as np

NUM_JOINTS = 17
NUM_GLOBAL = 6
GLOBAL_NAMES = ["hip_x", "hip_y", "vx", "vy", "trunk_angle", "log_aspect"]

# Chỉ số COCO-17
NOSE, L_SHO, R_SHO, L_HIP, R_HIP = 0, 5, 6, 11, 12
FLIP_PERM = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])
COCO_EDGES = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
    (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
]

DEFAULT_BOX = np.array([0.4, 0.3, 0.6, 0.9], np.float32)


class OnlineForwardFill:
    """Điền khớp thiếu bằng vị trí quan sát gần nhất trong QUÁ KHỨ; confidence của khớp thiếu = 0.

    Dùng chung cho xử lý offline (forward_fill) và demo trực tuyến, nên hai chế độ cho kết quả giống hệt.
    """

    def __init__(self, conf_th: float = 0.05):
        self.conf_th = conf_th
        self.last_xy = np.full((NUM_JOINTS, 2), np.nan, np.float32)
        self.last_box: np.ndarray | None = None

    def step(self, kpt: np.ndarray, box: np.ndarray, valid: bool) -> tuple[np.ndarray, np.ndarray]:
        k = np.array(kpt, np.float32, copy=True)
        if not valid:
            k[:, 2] = 0.0
        observed = k[:, 2] >= self.conf_th
        k[~observed, 2] = 0.0
        self.last_xy[observed] = k[observed, :2]
        seen = ~np.isnan(self.last_xy[:, 0])
        fill = ~observed & seen
        k[fill, :2] = self.last_xy[fill]
        k[~observed & ~seen, :2] = 0.5  # chưa từng thấy khớp này: đặt giữa ảnh, conf = 0

        if valid:
            self.last_box = np.asarray(box, np.float32)
        b = self.last_box if self.last_box is not None else DEFAULT_BOX
        return k, np.array(b, np.float32, copy=True)


def forward_fill(kpts: np.ndarray, bbox: np.ndarray, valid: np.ndarray, conf_th: float = 0.05):
    ff = OnlineForwardFill(conf_th)
    out_k = np.empty_like(kpts, dtype=np.float32)
    out_b = np.empty_like(bbox, dtype=np.float32)
    for t in range(len(kpts)):
        out_k[t], out_b[t] = ff.step(kpts[t], bbox[t], bool(valid[t]))
    return out_k, out_b


def compute_features(kpts: np.ndarray, bbox: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """kpts/bbox ĐÃ forward-fill. Trả về (joints (T,17,3), glob (T,6)) dạng float32."""
    xy = kpts[..., :2].astype(np.float32)
    conf = kpts[..., 2:3].astype(np.float32)

    hip = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    sho = (xy[:, L_SHO] + xy[:, R_SHO]) / 2
    torso = np.linalg.norm(sho - hip, axis=1)
    box_h = np.clip(bbox[:, 3] - bbox[:, 1], 1e-3, None)
    box_w = np.clip(bbox[:, 2] - bbox[:, 0], 1e-3, None)
    scale = np.maximum(np.maximum(torso, 0.25 * box_h), 1e-3)

    rel = (xy - hip[:, None, :]) / scale[:, None, None]
    joints = np.concatenate([np.clip(rel, -5, 5), conf], axis=-1)

    vel = np.zeros_like(hip)
    vel[1:] = (hip[1:] - hip[:-1]) * fps  # sai phân lùi: chỉ dùng frame trước
    vel = np.clip(vel, -5, 5)

    trunk = sho - hip  # trục y của ảnh hướng xuống: đứng thẳng => trunk_y < 0
    angle = np.arctan2(np.abs(trunk[:, 0]), -trunk[:, 1]) / np.pi  # 0 đứng, 0.5 nằm ngang, 1 lộn ngược
    log_aspect = np.log(box_w / box_h)

    glob = np.stack([hip[:, 0], hip[:, 1], vel[:, 0], vel[:, 1], angle, log_aspect], axis=1)
    return joints.astype(np.float32), glob.astype(np.float32)


def video_features(pose: dict, conf_th: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    k, b = forward_fill(pose["kpts"], pose["bbox"], pose["valid"], conf_th)
    return compute_features(k, b, float(pose["fps"]))


def gather_window(arr: np.ndarray, end: int, window: int) -> np.ndarray:
    """Cửa sổ [end-window+1, end]; phần trước frame 0 được lặp lại frame 0 (không dùng tương lai)."""
    idx = np.arange(end - window + 1, end + 1)
    return arr[np.clip(idx, 0, None)]

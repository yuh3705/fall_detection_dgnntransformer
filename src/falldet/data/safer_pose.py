"""Chuyển pose 2D có sẵn của SAFER (pickle định dạng NTU/pyskl) sang định dạng chuẩn của dự án.

Đã kiểm tra trên dữ liệu thật (docs/data_audit.md):
- FPS gốc 25; resample NHÂN QUẢ về 15 FPS: tại mỗi mốc lấy frame cuối cùng có timestamp <= mốc, không nội suy.
- Tọa độ trên ảnh `img_shape` (h, w); chuẩn hóa về [0, 1].
- `bbox_format` của pickle lab ghi 'xyxy' nhưng dữ liệu là 'xywh' -> suy định dạng từ keypoint (định dạng nào chứa nhiều
  keypoint hơn thì dùng).
- Score có NaN và > 1 -> NaN = 0, cắt về [0, 1]. Frame không có khớp nào score > 0 = mất pose (valid = False, kpts = 0).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

SRC_FPS = 25.0


def load_pickle(root: str | Path, name: str):
    """Tìm `name` trong `root` (kể cả thư mục con, vd sau khi giải nén zip pose_bboxes) rồi nạp."""
    root = Path(root)
    p = root / name
    if not p.exists():
        hits = sorted(root.rglob(name))
        if not hits:
            raise FileNotFoundError(f"Không thấy {name} trong {root}")
        p = hits[0]
    with open(p, "rb") as f:
        return pickle.load(f)


def resample_index(n_src: int, src_fps: float, target_fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Mốc thời gian đích t_k = k / target_fps (trong thời lượng video) và chỉ số frame gốc cuối cùng có ts <= t_k."""
    dur = (n_src - 1) / src_fps
    n = int(np.floor(dur * target_fps + 1e-9)) + 1
    t = np.arange(n) / target_fps
    idx = np.clip(np.floor(t * src_fps + 1e-9).astype(int), 0, n_src - 1)
    return t, idx


def _boxes_xyxy(bb: np.ndarray, kp: np.ndarray, sc: np.ndarray, declared: str) -> np.ndarray:
    """Đổi bbox về xyxy; định dạng suy từ tỷ lệ keypoint (score > 0) nằm trong hộp."""
    cand = {"xyxy": bb.copy(), "xywh": np.concatenate([bb[:, :2], bb[:, :2] + bb[:, 2:4]], 1)}
    ok = sc > 0
    if not ok.any():
        return cand.get(declared, cand["xyxy"])
    score = {}
    for name, b in cand.items():
        inside = ((kp[..., 0] >= b[:, None, 0] - 1) & (kp[..., 0] <= b[:, None, 2] + 1) &
                  (kp[..., 1] >= b[:, None, 1] - 1) & (kp[..., 1] <= b[:, None, 3] + 1))
        score[name] = (inside & ok).sum() / ok.sum()
    best = max(score, key=lambda k: (score[k], k == declared))
    return cand[best]


def convert_annotation(x: dict, src_fps: float = SRC_FPS, target_fps: float = 15.0) -> dict:
    """Một phần tử annotation của pickle -> dict t, kpts (T,17,3), bbox (T,4) xyxy chuẩn hóa, valid (T,), fps."""
    h, w = x.get("img_shape", (x.get("height"), x.get("width")))
    kp = np.asarray(x["keypoint"], np.float32)[0, ..., :2]  # người đầu tiên: (T, 17, 2)
    sc = np.nan_to_num(np.asarray(x["keypoint_score"], np.float32)[0], nan=0.0)
    sc = np.clip(sc, 0.0, 1.0)
    bb = np.asarray(x["bboxes"], np.float32)
    if bb.ndim == 3:
        bb = bb[0]
    bb = np.nan_to_num(bb[:, :4])
    valid = sc.max(1) > 0
    box = _boxes_xyxy(bb, kp, sc, str(x.get("bbox_format", "xyxy")).lower())
    box = np.clip(box, 0, [w, h, w, h]) / np.array([w, h, w, h], np.float32)
    kpts = np.concatenate([kp / np.array([w, h], np.float32), sc[..., None]], -1)
    kpts[~valid] = 0.0
    box[~valid] = 0.0
    t, idx = resample_index(len(sc), src_fps, target_fps)
    return {"t": t, "kpts": kpts[idx].astype(np.float32), "bbox": box[idx].astype(np.float32),
            "valid": valid[idx], "fps": float(target_fps)}


def label_alignment_error(frame_labels, bounds_s, src_fps: float) -> float:
    """Trung vị (theo frame) khoảng cách từ mỗi ranh giới nhãn CSV (giây × fps) tới điểm đổi nhãn gần nhất trong pickle.
    Gần 0 nghĩa là FPS giả định đúng và nhãn CSV khớp nhãn theo frame."""
    fl = np.asarray(frame_labels)
    changes = np.flatnonzero(fl[1:] != fl[:-1]) + 1
    b = np.asarray(bounds_s, float) * src_fps
    b = b[(b > 0) & (b < len(fl))]
    if len(changes) == 0 or len(b) == 0:
        return float("nan")
    return float(np.median(np.abs(b[:, None] - changes[None, :]).min(1)))

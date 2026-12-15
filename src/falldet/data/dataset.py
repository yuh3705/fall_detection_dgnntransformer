"""Cửa sổ huấn luyện (docs/logic.md mục 6).

- Mỗi video: cửa sổ W frame kết thúc tại end = 0, stride, 2·stride, ... (giống inference.predict_sequence;
  phần trước frame 0 lặp frame 0). Nhãn cửa sổ = nhãn frame cuối; cửa sổ có frame cuối thuộc vùng bỏ qua bị loại.
- Mất cân bằng lớp: mỗi epoch giữ mọi cửa sổ ngã + lấy ngẫu nhiên tối đa neg_ratio × số ngã cửa sổ ADL.
- Augmentation (chỉ train): lật ngang, nhiễu tọa độ, mất khớp ngẫu nhiên, mất pose cả đoạn (seq_drop).
"""

from __future__ import annotations

import numpy as np
import torch

from falldet.data import io
from falldet.data.labels import FALL, IGNORE, frame_labels, load_label_map
from falldet.features import FLIP_PERM, gather_window, video_features


def load_items(cfg: dict, dataset: str, split: str, cameras=None) -> list[dict]:
    """Nạp pose + đặc trưng + nhãn frame của mọi video trong split (lọc theo góc camera nếu có)."""
    p, fps = cfg["paths"], float(cfg["data"]["fps"])
    lm = load_label_map(cfg["data"]["label_map"])
    seg = io.load_segments(p["processed_dir"], dataset)
    vids = io.filter_cameras(io.videos_in_split(p["processed_dir"], dataset, split), p["processed_dir"], dataset, cameras)
    items = []
    for vid in vids:
        pose = io.load_pose(p["pose_dir"], dataset, vid)
        if abs(pose["fps"] - fps) > 1e-3:
            raise ValueError(f"{vid}: pose {pose['fps']} fps, cấu hình {fps} fps")
        joints, glob = video_features(pose)
        labels = frame_labels(seg[seg["video_id"] == vid], pose["t"], lm)
        items.append({"video_id": vid, "t": pose["t"], "joints": joints, "glob": glob, "labels": labels})
    return items


def drop_pose_block(joints: np.ndarray, glob: np.ndarray, aug: dict, rng, fps: float):
    """Giả lập YOLO mất người trong [a, a+n) của cửa sổ, cho ĐÚNG đặc trưng mà forward_fill tạo ra lúc suy luận:
    khớp và toàn thân giữ nguyên frame a-1, confidence 0, vận tốc 0; frame a+n (nếu có) có vận tốc tính từ frame a-1."""
    W = len(joints)
    lo, hi = aug.get("seq_drop_len", [3, 20])
    n = int(min(rng.integers(lo, hi + 1), W - 1))
    if rng.random() < aug.get("seq_drop_tail", 0.7):
        a = W - n
    else:
        a = int(rng.integers(1, W - n + 1))
    b = a + n
    joints[a:b, :, :2] = joints[a - 1, :, :2]
    joints[a:b, :, 2] = 0.0
    glob[a:b] = glob[a - 1]
    glob[a:b, 2:4] = 0.0
    if b < W:
        glob[b, 2:4] = np.clip((glob[b, 0:2] - glob[a - 1, 0:2]) * fps, -5, 5)
    return joints, glob


def augment_window(joints: np.ndarray, glob: np.ndarray, aug: dict, rng) -> tuple[np.ndarray, np.ndarray]:
    if aug.get("seq_drop", 0) > 0 and rng.random() < aug["seq_drop"]:
        joints, glob = drop_pose_block(joints, glob, aug, rng, float(aug.get("fps", 15)))
    if rng.random() < aug.get("hflip", 0):
        joints = joints[:, FLIP_PERM]
        joints[..., 0] = -joints[..., 0]
        glob[:, 0] = 1.0 - glob[:, 0]
        glob[:, 2] = -glob[:, 2]
    if aug.get("noise_std", 0) > 0:
        joints[..., :2] += rng.normal(0.0, aug["noise_std"], joints[..., :2].shape).astype(np.float32)
    if aug.get("joint_drop", 0) > 0:
        drop = rng.random(joints.shape[:2]) < aug["joint_drop"]
        joints[..., 2][drop] = 0.0
    return joints, glob


class WindowDataset(torch.utils.data.Dataset):
    """all_index: (N, 3) int64 = [chỉ số video, frame cuối, nhãn]; index: các hàng dùng trong epoch hiện tại."""

    def __init__(self, items: list[dict], window: int, stride: int, augment: dict | None = None, use_global: bool = True):
        self.items, self.window, self.stride = items, int(window), int(stride)
        self.augment, self.use_global = augment, use_global
        rows = []
        for i, it in enumerate(items):
            ends = np.arange(0, len(it["labels"]), self.stride)
            y = np.asarray(it["labels"])[ends]
            keep = y != IGNORE
            rows.append(np.stack([np.full(keep.sum(), i), ends[keep], y[keep]], 1))
        self.all_index = np.concatenate(rows).astype(np.int64) if rows else np.zeros((0, 3), np.int64)
        self.n_pos = int((self.all_index[:, 2] == FALL).sum())
        self.n_neg = int(len(self.all_index) - self.n_pos)
        self.rows = np.arange(len(self.all_index))
        self.soft: np.ndarray | None = None
        self._rng = np.random.default_rng(0)

    @property
    def index(self) -> np.ndarray:
        return self.all_index[self.rows]

    def resample_negatives(self, neg_ratio: float, seed: int = 0) -> None:
        pos = np.flatnonzero(self.all_index[:, 2] == FALL)
        neg = np.flatnonzero(self.all_index[:, 2] != FALL)
        rng = np.random.default_rng(seed)
        if neg_ratio > 0 and len(neg) > neg_ratio * len(pos):
            neg = rng.choice(neg, int(neg_ratio * len(pos)), replace=False)
        self.rows = np.sort(np.concatenate([pos, neg]))
        self._rng = np.random.default_rng(seed + 1)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, n: int):
        r = self.rows[n]
        i, end, y = self.all_index[r]
        it = self.items[i]
        j = gather_window(it["joints"], end, self.window).copy()
        g = gather_window(it["glob"], end, self.window).copy()
        if self.augment:
            j, g = augment_window(j, g, self.augment, self._rng)
        if not self.use_global:
            g = np.zeros_like(g)
        out = (j.astype(np.float32), g.astype(np.float32), np.float32(y))
        if self.soft is not None:
            out = out + (np.float32(self.soft[r]),)
        return out


def collate(batch):
    return tuple(torch.from_numpy(np.stack(col)) for col in zip(*batch))

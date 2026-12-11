"""Vẽ skeleton COCO-17 (tọa độ chuẩn hóa [0, 1]) lên frame BGR. Dùng chung cho demo và visualize_pose."""

from __future__ import annotations

import numpy as np

from falldet.features import COCO_EDGES

# BGR: tay trái/phải, chân trái/phải, thân/đầu khác màu để nhìn ra lỗi đảo trái-phải
LEFT, RIGHT, MID = (255, 160, 0), (0, 140, 255), (200, 200, 200)
_SIDE = {i: (LEFT if i % 2 == 1 else RIGHT) for i in range(1, 17)}
_SIDE[0] = MID


def draw_skeleton(frame: np.ndarray, kpt: np.ndarray, conf_th: float = 0.3, thickness: int = 2,
                  box: np.ndarray | None = None) -> None:
    import cv2

    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h), float(c)) for x, y, c in kpt]
    for i, j in COCO_EDGES:
        if pts[i][2] > conf_th and pts[j][2] > conf_th:
            color = _SIDE[i] if _SIDE[i] == _SIDE[j] else MID
            cv2.line(frame, pts[i][:2], pts[j][:2], color, thickness, cv2.LINE_AA)
    for k, (x, y, c) in enumerate(pts):
        if c > conf_th:
            cv2.circle(frame, (x, y), thickness + 1, (0, 255, 255), -1, cv2.LINE_AA)
    if box is not None and np.any(box):
        x1, y1, x2, y2 = (np.asarray(box) * [w, h, w, h]).astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (120, 120, 120), 1)

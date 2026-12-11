"""Kiểm tra bộ chuyển pose pickle SAFER -> .npz trên một annotation giả cùng cấu trúc."""

import _path  # noqa: F401
import numpy as np
import pytest

from falldet.data.safer_pose import convert_annotation, label_alignment_error, resample_index


def _fake(T=50, w=1920, h=1080, fmt="xywh"):
    kp = np.zeros((1, T, 17, 2), np.float32)
    kp[0, :, :, 0] = 100 + np.arange(T)[:, None] * 2.0  # x tăng theo frame để kiểm tra frame được chọn
    kp[0, :, :, 1] = 880.0  # trong hộp nếu hiểu là xywh (y tới 900), ngoài hộp nếu hiểu là xyxy (y tới 800)
    sc = np.full((1, T, 17), 1.2, np.float32)  # > 1 như dữ liệu thật
    sc[0, 10] = 0.0  # frame 10 mất pose
    sc[0, 20, 3] = np.nan  # pickle lab có vài score NaN
    bb = np.tile(np.array([-50, 100, 400, 800], np.float32), (T, 1))  # dữ liệu luôn là xywh, x âm
    return {"frame_dir": "apr_25_2023_fall_p005_d01.mp4", "keypoint": kp, "keypoint_score": sc, "bboxes": bb,
            "bbox_format": fmt, "width": w, "height": h, "img_shape": (h, w), "total_frames": T}


def test_resample_is_causal():
    t, idx = resample_index(50, 25.0, 15.0)
    assert np.allclose(np.diff(t), 1 / 15)
    assert (idx / 25.0 <= t + 1e-9).all()  # không dùng frame tương lai
    assert (t - idx / 25.0 < 1 / 25.0).all()  # frame gần nhất trong quá khứ
    assert idx[-1] <= 49 and len(t) == int(49 / 25 * 15) + 1


@pytest.mark.parametrize("fmt", ["xywh", "xyxy"])  # 'xyxy' = nhãn sai như pickle lab thật
def test_convert_normalizes_and_clips(fmt):
    r = convert_annotation(_fake(fmt=fmt), 25.0, 15.0)
    t, idx = resample_index(50, 25.0, 15.0)
    assert r["kpts"].shape == (len(t), 17, 3) and r["fps"] == 15.0
    v = r["valid"]
    assert v.sum() == len(t) - 1  # chỉ frame 10 mất pose
    assert np.allclose(r["kpts"][v, 0, 0], (100 + idx[v] * 2.0) / 1920)
    assert np.allclose(r["kpts"][v, 0, 1], 880 / 1080)
    assert np.isfinite(r["kpts"]).all() and r["kpts"][..., 2].max() <= 1.0
    b = r["bbox"][v][0]
    assert np.allclose(b, [0.0, 100 / 1080, 350 / 1920, 900 / 1080], atol=1e-6)  # xywh -> xyxy, clip x âm
    lost = idx == 10
    assert lost.any() and not r["valid"][lost].any() and (r["kpts"][lost] == 0).all()


def test_label_alignment():
    fl = np.zeros(250, int)
    fl[50:100] = 1
    fl[100:] = 2  # đổi nhãn ở frame 50 và 100 = 2 s và 4 s @ 25 fps
    assert label_alignment_error(fl, np.array([2.0, 4.0]), 25.0) == 0
    assert label_alignment_error(fl, np.array([2.0, 4.0]), 30.0) >= 10

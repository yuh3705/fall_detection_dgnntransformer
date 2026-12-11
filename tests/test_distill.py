"""Nhãn mềm phải đi đúng cửa sổ sau khi lấy mẫu lại ADL."""

import _path  # noqa: F401
import numpy as np

from falldet.data.dataset import WindowDataset
from falldet.distill import soften


def test_soft_target_follows_window_after_resampling():
    T = 120
    joints = np.zeros((T, 17, 3), np.float32)
    joints[:, 0, 0] = np.arange(T)  # đánh dấu frame cuối của cửa sổ
    labels = np.zeros(T, np.int8)
    labels[60:70] = 1
    labels[:6] = -1
    ds = WindowDataset([{"joints": joints, "glob": np.zeros((T, 6), np.float32), "labels": labels}], 30, 3)
    ds.soft = (ds.all_index[:, 1] / T).astype(np.float32)
    ds.resample_negatives(2, seed=1)
    assert 0 < len(ds) < len(ds.all_index)
    for n in range(len(ds)):
        j, _, y, q = ds[n]
        assert np.isclose(q, j[-1, 0, 0] / T)
        assert y == labels[int(j[-1, 0, 0])]


def test_soften():
    p = np.array([0.001, 0.5, 0.999])
    assert np.allclose(soften(p, 1.0), p)
    s = soften(p, 2.0)
    assert p[0] < s[0] < 0.5 < s[2] < p[2] and np.isclose(s[1], 0.5)

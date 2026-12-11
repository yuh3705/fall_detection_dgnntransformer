"""Augmentation mất pose cả đoạn phải cho ĐÚNG đặc trưng mà forward_fill tạo ra khi YOLO mất người lúc suy luận."""

import _path  # noqa: F401
import numpy as np

from falldet.data.dataset import drop_pose_block
from falldet.features import compute_features, forward_fill


def _pose(rng, T=30):
    t = np.arange(T)[:, None]
    kpts = np.zeros((T, 17, 3), np.float32)
    kpts[..., 0] = 0.4 + 0.2 * rng.random((T, 17)) + 0.01 * t
    kpts[..., 1] = 0.3 + 0.5 * rng.random((T, 17)) + 0.02 * t
    kpts[..., 2] = 0.9
    bbox = np.stack([kpts[..., 0].min(1), kpts[..., 1].min(1), kpts[..., 0].max(1), kpts[..., 1].max(1)], 1)
    return kpts, bbox


def _features(kpts, bbox, valid):
    k, b = forward_fill(kpts, bbox, valid)
    return compute_features(k, b, 15.0)


class _FixedRng:
    """Ép drop_pose_block chọn đúng đoạn [a, a+n)."""

    def __init__(self, n, a, tail):
        self.n, self.a, self.tail = n, a, tail

    def integers(self, lo, hi):
        return self.n if lo != 1 else self.a

    def random(self):
        return 0.0 if self.tail else 1.0


def test_tail_and_middle_block_match_forward_fill():
    rng = np.random.default_rng(0)
    kpts, bbox = _pose(rng)
    j0, g0 = _features(kpts, bbox, np.ones(30, bool))
    for n, a, tail in [(8, 22, True), (20, 10, True), (5, 7, False), (3, 1, False)]:
        a = 30 - n if tail else a
        valid = np.ones(30, bool)
        valid[a:a + n] = False
        j_true, g_true = _features(kpts, bbox, valid)
        aug = {"seq_drop_len": [n, n]}
        j_aug, g_aug = drop_pose_block(j0.copy(), g0.copy(), aug, _FixedRng(n, a, tail), 15.0)
        np.testing.assert_allclose(j_aug, j_true, atol=1e-5)
        np.testing.assert_allclose(g_aug, g_true, atol=1e-5)

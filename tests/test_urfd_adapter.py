"""Kiểm tra chuyển nhãn của URFD và Le2i sang đoạn + ánh xạ qua label_map.yaml."""

import _path  # noqa: F401
import numpy as np
import pandas as pd

from falldet.data.adapters import le2i_segments, urfd_segments
from falldet.data.labels import fall_events, ignore_intervals, load_label_map

LM = load_label_map("configs/label_map.yaml")


def _seg(seq, frames, labels):
    rows = urfd_segments(seq, np.array(frames), np.array(labels))
    return pd.DataFrame(rows, columns=["start_s", "end_s", "label"])


def test_fall_clip():
    # frame 1-based: 1..3 không nằm, 4..6 đang ngã, 7..9 nằm
    s = _seg("fall-01", list(range(1, 10)), [-1] * 3 + [0] * 3 + [1] * 3)
    assert s["label"].tolist() == ["adl", "fall", "post_fall_lying_down"]
    ev = fall_events(s, LM)
    assert len(ev) == 1 and np.isclose(ev[0][0], 3 / 30) and np.isclose(ev[0][1], 6 / 30)
    ig = ignore_intervals(s, LM, 9 / 30)
    assert len(ig) == 1 and np.isclose(ig[0][0], 6 / 30)  # trạng thái nằm sau ngã bị bỏ qua


def test_adl_lying_is_adl_and_gaps_are_ignored():
    # frame 1..2 không có nhãn (không có đặc trưng depth); ADL có nằm xuống chủ động
    s = _seg("adl-10", [3, 4, 5, 6, 7], [-1, -1, 0, 1, 1])
    assert s["label"].tolist() == ["adl", "lie_down", "lying_down"]
    assert fall_events(s, LM) == []
    ig = ignore_intervals(s, LM, 7 / 30)
    assert len(ig) == 1 and np.isclose(ig[0][0], 0.0) and np.isclose(ig[0][1], 2 / 30)


def test_le2i_fall_and_adl():
    s = pd.DataFrame(le2i_segments(26, 50, 100, 25.0), columns=["start_s", "end_s", "label"])
    assert s["label"].tolist() == ["adl", "fall", "post_fall_lying_down"]
    ev = fall_events(s, LM)
    assert np.isclose(ev[0][0], 1.0) and np.isclose(ev[0][1], 2.0)  # frame 26 (1-based) -> 1,0 s; frame 50 -> 2,0 s
    assert np.isclose(ignore_intervals(s, LM, 4.0)[0][0], 2.0)
    a = pd.DataFrame(le2i_segments(0, 0, 100, 25.0), columns=["start_s", "end_s", "label"])
    assert a["label"].tolist() == ["adl"] and fall_events(a, LM) == []

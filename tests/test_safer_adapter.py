"""Kiểm tra adapter SAFER trên một bản thu nhỏ dựng từ đúng định dạng CSV và split thật."""

import _path  # noqa: F401
import numpy as np

from falldet.data.adapters import build_safer, read_safer_csv, relabel_safer_context
from falldet.data.labels import FALL, IGNORE, fall_events, frame_labels, ignore_intervals

CSV = """apr_25_2023_fall_p005,Action,Start Time,End Time
1,walk,00:00:26.873,00:00:28.743
2,stand,00:00:28.743,00:00:30.186
3,unstable,00:00:30.186,00:00:30.850
4,fall,00:00:30.850,00:00:31.712
5,bend,00:00:31.712,00:00:34.807
6,getting_up,00:00:34.807,00:00:36.166
7,walk,00:00:36.166,00:00:37.020
11,sitting_down,00:00:40.496,00:00:41.451
12,sit_floor,00:00:41.451,00:00:44.015
13,lying_down,00:00:44.015,00:00:44.568
14,getting_up,00:00:44.568,00:00:48.117
15,unstable,00:00:48.117,00:00:48.718
16,walk,00:00:48.718,00:00:50.755
"""

LM = {"fall": {"fall"}, "ignore": {"unstable_pre_fall", "post_fall_bend", "post_fall_sit_floor",
                                   "post_fall_lie_down", "post_fall_lying_down", "mistake"},
      "merge_gap_s": 0.5, "unlabeled": "ignore"}


def test_context_relabel():
    acts = ["walk", "unstable", "fall", "bend", "getting_up", "sit_floor", "lying_down", "unstable", "walk"]
    assert relabel_safer_context(acts) == [
        "walk", "unstable_pre_fall", "fall", "post_fall_bend", "getting_up",
        "sit_floor", "lying_down", "unstable", "walk"]


def _fake_root(tmp_path):
    csv_dir = tmp_path / "raw/Safer-Activities-Full-Dataset/normal/CSVs"
    csv_dir.mkdir(parents=True)
    sp = tmp_path / "splits"
    sp.mkdir()
    train, test = [], []
    for p in ["p005", "p007", "p008", "p014", "p025", "p027", "p036"]:
        (csv_dir / f"apr_25_2023_fall_{p}.csv").write_text(CSV.replace("p005", p))
        train += [f"apr_25_2023_fall_{p}_d01.mp4", f"apr_25_2023_fall_{p}_d02.mp4"]
    (csv_dir / "apr_25_2023_fall_p013.csv").write_text(CSV.replace("p005", "p013"))
    test += ["apr_25_2023_fall_p013_d01.mp4", "apr_25_2023_fall_p013_d02.mp4"]
    (sp / "non_wheelchair_subject_train.txt").write_text("\n".join(train))
    (sp / "non_wheelchair_subject_test.txt").write_text("\n".join(test))
    return tmp_path


def test_build_safer_one_camera_and_splits(tmp_path):
    videos, segments, splits = build_safer(_fake_root(tmp_path), "safer", camera="d01")
    assert set(videos["camera_id"]) == {"d01"} and len(videos) == 8
    s = splits.merge(videos, on="video_id")
    assert set(s.loc[s["subject_id"] == "p013", "split"]) == {"test"}
    assert set(s["split"]) == {"train", "val", "test"}
    assert (s.groupby("subject_id")["split"].nunique() == 1).all()
    seg = segments[segments["video_id"] == "apr_25_2023_fall_p005_d01"]
    assert abs(seg["start_s"].min() - 26.873) < 1e-6

    assert fall_events(seg, LM) == [(30.85, 31.712)]
    t = np.arange(0, 52, 1 / 15)
    y = frame_labels(seg, t, LM)
    assert (y[t < 26.8] == IGNORE).all()  # trước khi có nhãn
    assert (y[(t > 30.9) & (t < 31.7)] == FALL).all()
    assert (y[(t > 32) & (t < 34.7)] == IGNORE).all()  # bend sau ngã
    assert (y[(t > 42) & (t < 44)] == 0).all()  # sit_floor chủ động = ADL
    assert (y[(t > 48.2) & (t < 48.7)] == 0).all()  # unstable không dẫn tới ngã = ADL
    ign = ignore_intervals(seg, LM, duration=52.0)
    assert (0.0, 26.873) in [(round(a, 3), round(b, 3)) for a, b in ign]


def test_csv_blank_rows_break_context(tmp_path):
    # CSV thật có dòng trống giữa file và phần đệm cuối file
    p = tmp_path / "x.csv"
    p.write_text("s_p001,Action,Start Time,End Time\n"
                 "1,unstable,00:00:01.000,00:00:02.000\n"
                 "2,,,\n"
                 "3,fall,00:00:03.000,00:00:04.000\n"
                 "4,lie_down,00:00:04.000,00:00:06.000\n"
                 "5,,,\n6,,,\n")
    seg = read_safer_csv(p)
    assert seg["label"].tolist() == ["unstable", "fall", "post_fall_lie_down"]


def test_all_cameras_and_filter(tmp_path):
    from falldet.data import io

    videos, segments, splits = build_safer(_fake_root(tmp_path), "safer")
    assert set(videos["camera_id"]) == {"d01", "d02"} and len(videos) == 16
    s = splits.merge(videos, on="video_id")
    assert (s.groupby("subject_id")["split"].nunique() == 1).all()  # mọi góc của một người cùng split

    out = tmp_path / "processed" / "safer"
    out.mkdir(parents=True)
    videos.to_csv(out / "videos.csv", index=False)
    ids = videos["video_id"].tolist()
    assert io.filter_cameras(ids, tmp_path / "processed", "safer", None) == ids
    d02 = io.filter_cameras(ids, tmp_path / "processed", "safer", ["d02"])
    assert len(d02) == 8 and all(v.endswith("_d02") for v in d02)
    assert io.camera_tag(["d02"]) == "_d02" and io.camera_tag(None) == ""

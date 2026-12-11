"""Chia train/val/test THEO NGƯỜI (mọi video của một người nằm trong cùng một tập).

python scripts/make_splits.py --dataset safer                       # 70/15/15 theo subject_id
python scripts/make_splits.py --dataset safer --official splits.csv # dùng split chính thức (cột video_id, split)
python scripts/make_splits.py --dataset imvia --all-test            # bộ ngoài miền: tất cả là test
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from falldet.data.io import load_videos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--official", help="CSV có cột video_id, split")
    ap.add_argument("--all-test", action="store_true")
    a = ap.parse_args()

    videos = load_videos(a.processed_dir, a.dataset)
    if a.official:
        splits = pd.read_csv(a.official, dtype={"video_id": str})[["video_id", "split"]]
    elif a.all_test:
        splits = pd.DataFrame({"video_id": videos["video_id"], "split": "test"})
    else:
        subjects = np.array(sorted(videos["subject_id"].astype(str).unique()))
        rng = np.random.default_rng(a.seed)
        rng.shuffle(subjects)
        n = len(subjects)
        n_tr = max(1, int(round(a.ratios[0] * n)))
        n_va = max(1, int(round(a.ratios[1] * n)))
        if n_tr + n_va >= n:
            raise ValueError(f"Chỉ có {n} người, không đủ để chia 3 tập")
        assign = {s: "train" for s in subjects[:n_tr]}
        assign.update({s: "val" for s in subjects[n_tr : n_tr + n_va]})
        assign.update({s: "test" for s in subjects[n_tr + n_va :]})
        splits = pd.DataFrame({"video_id": videos["video_id"], "split": videos["subject_id"].astype(str).map(assign)})

    out = Path(a.processed_dir) / a.dataset / "splits.csv"
    splits.to_csv(out, index=False)
    merged = splits.merge(videos[["video_id", "subject_id"]], on="video_id")
    print(merged.groupby("split").agg(videos=("video_id", "count"), subjects=("subject_id", "nunique")))
    leak = merged.groupby("subject_id")["split"].nunique()
    assert (leak == 1).all() or a.official, "Một người xuất hiện ở nhiều split!"
    print(f"-> {out}")


if __name__ == "__main__":
    main()

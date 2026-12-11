"""Chuyển nhãn gốc sang data/processed/<dataset>/{videos,segments,splits}.csv.

python scripts/build_manifest.py --dataset safer      --adapter safer      --root data/raw_safer             # mọi góc camera
python scripts/build_manifest.py --dataset safer      --adapter safer      --root data/raw_safer --camera d04  # chỉ một góc
python scripts/build_manifest.py --dataset safer_home --adapter safer_home --root data/raw_safer
python scripts/build_manifest.py --dataset imvia      --adapter csv        --root /path/to/imvia   # cần annotations.csv

Adapter trả về splits (SAFER: split chính thức theo người) thì ghi luôn splits.csv; nếu không, chạy make_splits.py.
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from falldet.data.adapters import ADAPTERS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--adapter", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--camera", default=None, help="Chỉ giữ một góc camera (SAFER: d01, d02, ...). Bỏ trống = mọi góc")
    ap.add_argument("--val-frac", type=float, default=0.15, help="Tỷ lệ số người train tách làm val (SAFER)")
    a = ap.parse_args()

    kwargs = {}
    if a.adapter.startswith("safer"):
        kwargs = {"camera": a.camera, "val_frac": a.val_frac}
    result = ADAPTERS[a.adapter](Path(a.root), a.dataset, **kwargs)
    videos, segments = result[0], result[1]
    splits = result[2] if len(result) > 2 else None

    out = Path(a.processed_dir) / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    videos.to_csv(out / "videos.csv", index=False)
    segments.to_csv(out / "segments.csv", index=False)
    print(f"{len(videos)} video, {len(segments)} đoạn nhãn -> {out}")
    print("Video theo camera:", videos["camera_id"].value_counts().sort_index().to_dict())
    if splits is not None:
        splits.to_csv(out / "splits.csv", index=False)
        s = splits.merge(videos, on="video_id")
        print("\nSplit (theo người):")
        print(s.groupby("split").agg(videos=("video_id", "size"), subjects=("subject_id", "nunique")).to_string())
    else:
        print("\nAdapter không trả về split: chạy scripts/make_splits.py tiếp theo.")
    print("\nNhãn sau khi gán theo ngữ cảnh (số đoạn):")
    print(segments["label"].value_counts().to_string())


if __name__ == "__main__":
    main()

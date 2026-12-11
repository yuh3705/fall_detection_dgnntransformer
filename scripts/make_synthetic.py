"""Sinh dữ liệu tổng hợp để chạy thử pipeline.

python scripts/make_synthetic.py            # tạo 'synth' (train/val/test) và 'synth_ood' (test ngoài miền)
"""

import argparse

import _bootstrap  # noqa: F401
from falldet.data.synthetic import generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--pose-dir", default="data/pose")
    ap.add_argument("--subjects", type=int, default=12)
    ap.add_argument("--videos-per-subject", type=int, default=3)
    ap.add_argument("--duration", type=float, default=120.0)
    a = ap.parse_args()

    generate(a.processed_dir, a.pose_dir, "synth", a.subjects, a.videos_per_subject, a.duration, seed=0)
    # "Ngoài miền": người nhỏ hơn trong ảnh, nhiễu pose lớn hơn
    generate(a.processed_dir, a.pose_dir, "synth_ood", 4, 3, a.duration, height=0.28, noise=0.008, seed=1)
    print("Đã tạo dataset 'synth' và 'synth_ood'. Tiếp theo: scripts/make_splits.py")


if __name__ == "__main__":
    main()

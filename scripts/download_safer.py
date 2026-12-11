"""Tải MỘT PHẦN SAFER-Activities: nhãn, split, pose có sẵn (chưa tải video).

Cần đăng nhập trước vì dataset yêu cầu xin quyền truy cập:
    pip install -U huggingface_hub
    hf auth login            # hoặc: huggingface-cli login

python scripts/download_safer.py
python scripts/download_safer.py --videos-pattern "raw/SAFER-Activites-Test-Dataset/Videos/*"   # tải thêm 30 video tại nhà
"""

import argparse

from huggingface_hub import snapshot_download

REPO = "SAFER-Activities/SAFER-Activities"
LIGHT = [
    "README.md",
    "splits/*",
    "raw/Safer-Activities-Full-Dataset/normal/CSVs/*",
    "raw/SAFER-Activites-Test-Dataset/CSVs/*",  # tên thư mục gốc viết "Activites" (thiếu i)
    "pose_bboxes/*",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw_safer")
    ap.add_argument("--videos-pattern", nargs="*", default=[], help="Mẫu đường dẫn video muốn tải thêm")
    a = ap.parse_args()
    patterns = LIGHT + a.videos_pattern
    path = snapshot_download(repo_id=REPO, repo_type="dataset", local_dir=a.out, allow_patterns=patterns)
    print(f"Đã tải vào {path}")
    print("Nếu thư mục trống: kiểm tra lại tên đường dẫn trên trang 'Files and versions' và sửa LIGHT.")


if __name__ == "__main__":
    main()

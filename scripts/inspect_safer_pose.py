"""Xem cấu trúc pose có sẵn của SAFER (định dạng MMAction2/PYSKL) bằng file nhỏ nhất (~292 MB).

python scripts/inspect_safer_pose.py --root data/raw_safer
python scripts/inspect_safer_pose.py --root data/raw_safer --file aic_normal_dataset_with_3d.pkl   # file lớn, cần ~8 GB RAM

Lưu ý: pickle có thể chạy code khi nạp; chỉ nạp file tải từ nguồn chính thức của dataset.
"""

import argparse
import pickle
import zipfile
from pathlib import Path

import numpy as np


def describe(v):
    if isinstance(v, np.ndarray):
        s = f"ndarray shape={v.shape} dtype={v.dtype}"
        if v.size and np.issubdtype(v.dtype, np.number):
            s += f" min={np.nanmin(v):.3f} max={np.nanmax(v):.3f}"
        return s
    if isinstance(v, (list, tuple)):
        return f"{type(v).__name__} len={len(v)}: {repr(v)[:100]}"
    if isinstance(v, dict):
        return f"dict keys={list(v.keys())[:10]}"
    return repr(v)[:100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw_safer")
    ap.add_argument("--file", default="aic_normal_test_set_with_split_3d.pkl")
    a = ap.parse_args()
    zpath = Path(a.root) / "pose_bboxes" / "3d_keypoints_pickle_ntu_format.zip"
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if n.endswith(a.file))
        print(f"Nạp {name} ...")
        with z.open(name) as fh:
            data = pickle.load(fh)

    print("Kiểu:", type(data).__name__)
    ann = data
    if isinstance(data, dict):
        print("keys:", list(data.keys()))
        for k, v in data.items():
            if k != "annotations":
                print(f"  {k}: {describe(v)}")
        if isinstance(data.get("split"), dict):
            for k, v in data["split"].items():
                print(f"  split[{k}]: {len(v)} mục, ví dụ {list(v)[:3]}")
        ann = data.get("annotations", [])
    print(f"\nSố annotation: {len(ann)}")
    for i in range(min(3, len(ann))):
        print(f"\nannotation[{i}]:")
        for k, v in ann[i].items():
            print(f"  {k}: {describe(v)}")

    if ann and isinstance(ann[0], dict):
        print("\nTên mẫu (frame_dir) đầu tiên:", [x.get("frame_dir") for x in ann[:8]])
        labels = [x.get("label") for x in ann if "label" in x]
        if labels:
            u, c = np.unique(labels, return_counts=True)
            print(f"Nhãn mỗi mẫu: {len(u)} giá trị khác nhau, ví dụ", dict(zip(u[:10].tolist(), c[:10].tolist())))
        lens = [x.get("total_frames") for x in ann if "total_frames" in x]
        if lens:
            print(f"total_frames: min={min(lens)} median={int(np.median(lens))} max={max(lens)}")


if __name__ == "__main__":
    main()

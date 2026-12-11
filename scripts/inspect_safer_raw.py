"""In cấu trúc file nhãn, split và pose của SAFER để viết adapter. Gửi toàn bộ output cho người viết adapter.

python scripts/inspect_safer_raw.py --root data/raw_safer > safer_inspect.txt
"""

import argparse
import glob
import os
import pickle
import zipfile

import numpy as np
import pandas as pd


def show_csvs(pattern, title):
    files = sorted(glob.glob(pattern, recursive=True))
    print(f"\n===== {title}: {len(files)} file =====")
    for f in files[:3]:
        print(" ", os.path.relpath(f))
    if not files:
        return
    df = pd.read_csv(files[0])
    print(f"\nCột: {df.columns.tolist()}  | số dòng: {len(df)}")
    print(df.head(15).to_string())
    for col in df.columns:
        if df[col].dtype == object and df[col].nunique() <= 60:
            print(f"\nGiá trị của cột '{col}' trong file đầu:", sorted(df[col].dropna().unique().tolist()))


def describe(v):
    if isinstance(v, np.ndarray):
        return f"ndarray shape={v.shape} dtype={v.dtype}"
    if isinstance(v, (list, tuple)):
        return f"{type(v).__name__} len={len(v)}"
    return repr(v)[:80]


def show_pickles(zpath):
    print(f"\n===== Pose: {zpath} =====")
    if not os.path.exists(zpath):
        print("  (không thấy file)")
        return
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        print(f"  {len(names)} file trong zip, ví dụ:", names[:10])
        pkls = [n for n in names if n.endswith((".pkl", ".pickle"))]
        for n in pkls[:3]:
            # Lưu ý: pickle có thể chạy code khi nạp; chỉ nạp file tải từ nguồn chính thức của dataset.
            with z.open(n) as fh:
                data = pickle.load(fh)
            print(f"\n  -- {n}: {type(data).__name__}")
            ann = data
            if isinstance(data, dict):
                print("     keys:", list(data.keys()))
                if "split" in data:
                    print("     split:", {k: len(v) for k, v in data["split"].items()})
                    for k, v in data["split"].items():
                        print(f"       {k} ví dụ: {list(v)[:3]}")
                ann = data.get("annotations", [])
            if isinstance(ann, list) and ann:
                print(f"     số annotation: {len(ann)}")
                for i in range(min(2, len(ann))):
                    print(f"     annotation[{i}]:")
                    for k, v in ann[i].items():
                        print(f"        {k}: {describe(v)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw_safer")
    a = ap.parse_args()
    r = a.root
    readme = os.path.join(r, "README.md")
    if os.path.exists(readme):
        print("===== README.md =====")
        print(open(readme, encoding="utf-8").read())
    print("\n===== splits =====")
    for f in sorted(glob.glob(os.path.join(r, "splits", "*.txt"))):
        lines = open(f, encoding="utf-8").read().splitlines()
        print(f"  {os.path.basename(f)}: {len(lines)} dòng, ví dụ {lines[:3]}")
    show_csvs(os.path.join(r, "raw/Safer-Activities-Full-Dataset/normal/CSVs/**/*.csv"), "CSV nhãn (normal)")
    show_csvs(os.path.join(r, "raw/SAFER-Activites-Test-Dataset/CSVs/**/*.csv"), "CSV nhãn (non-lab test)")
    show_pickles(os.path.join(r, "pose_bboxes/3d_keypoints_pickle_ntu_format.zip"))


if __name__ == "__main__":
    main()

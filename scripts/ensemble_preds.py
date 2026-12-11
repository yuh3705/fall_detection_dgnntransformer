"""Ensemble = trung bình xác suất của nhiều run đã predict; lưu thành một run mới để evaluate.py dùng như thường.

python scripts/ensemble_preds.py --name distill_teacher --runs runs/e1_tcn_s0 runs/e1_gcn_s0 --splits safer:val safer:test
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from falldet.evaluation import load_preds, preds_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", required=True, help="dataset:split")
    a = ap.parse_args()
    out_run = Path("runs") / a.name
    out_run.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(a.runs[0]) / "config.yaml", out_run / "config.yaml")  # chỉ dùng cho đường dẫn + hậu xử lý
    (out_run / "members.txt").write_text("\n".join(a.runs) + "\n", encoding="utf-8")
    for spec in a.splits:
        ds, split = spec.split(":")
        members = [load_preds(r, ds, split) for r in a.runs]
        out = preds_dir(out_run, ds, split)
        out.mkdir(parents=True, exist_ok=True)
        for vid, base in members[0].items():
            for m in members[1:]:
                assert np.array_equal(m[vid]["t"], base["t"]), vid
            prob = np.mean([m[vid]["prob"] for m in members], axis=0).astype(np.float32)
            np.savez_compressed(out / f"{vid}.npz", **{**base, "prob": prob})
        print(f"{a.name} {spec}: {len(members[0])} video, {len(members)} thành viên")


if __name__ == "__main__":
    main()

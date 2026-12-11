"""Gom mọi runs/*/metrics_*.json thành một bảng (in ra và lưu results/summary.{csv,md}).

python scripts/summarize.py
python scripts/summarize.py --group-seeds   # gộp các run tên *_s0, *_s1, ... thành trung bình ± độ lệch chuẩn
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

COLS = ["event_recall", "fa_per_hour", "event_precision", "event_f1", "latency_median_s", "latency_p95_s",
        "window_pr_auc", "n_events", "tp", "fa", "adl_hours"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--group-seeds", action="store_true")
    a = ap.parse_args()

    rows = [json.loads(p.read_text(encoding="utf-8")) for p in Path(a.runs_dir).glob("*/metrics_*.json")]
    if not rows:
        raise SystemExit("Chưa có file metrics nào.")
    df = pd.DataFrame(rows)
    df["tag"] = df["tag"].fillna("")
    df["camera"] = df["camera"].fillna("all") if "camera" in df else "all"
    keys = ["run", "dataset", "split", "camera", "tag"]
    df = df[keys + COLS].sort_values(["dataset", "split", "camera", "tag", "run"])
    if a.group_seeds:
        df["run"] = df["run"].map(lambda r: re.sub(r"_s\d+$", "", r))
        g = df.groupby(keys)
        mean, std, n = g[COLS].mean(), g[COLS].std(), g.size().rename("n_seeds")
        df = mean.join(std, rsuffix="_std").join(n).reset_index()

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(df.round(3).to_markdown(index=False), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

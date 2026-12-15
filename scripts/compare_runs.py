"""So sánh cặp hai họ run (B so với A) trên cùng các tập, ở ngưỡng đã khóa trên val của từng run.

- Bảng từng seed + trung bình ± độ lệch chuẩn qua seed.
- Khoảng tin cậy 95% của chênh lệch B − A bằng bootstrap theo cụm: lấy mẫu lại NGƯỜI (SAFER, SAFER tại nhà)
  hoặc VIDEO (Le2i, URFD: không có mã người) có hoàn lại; với mỗi mẫu, tính chênh lệch của từng seed (cùng seed,
  cùng mẫu) rồi lấy trung bình qua seed. Khoảng không chứa 0 = chênh lệch vượt mức dao động do chọn người/video.
  Bootstrap không đo được dao động do seed; độ lệch chuẩn qua seed báo riêng.

python scripts/compare_runs.py --a e7_dgnn_lstm --b e7_dgnn_tf --seeds 0 1 2 --out results/e7_compare
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from falldet.config import load_config
from falldet.data import io
from falldet.data.labels import IGNORE
from falldet.evaluation import load_preds, video_ground_truth
from falldet.events import evaluate_video
from falldet.postprocess import alerts_from_probs
from falldet.utils import read_json

EVALS = [  # (dataset, split, camera, nhãn hiển thị)
    ("safer", "val", None, "Val (mọi góc)"),
    ("safer", "test", ["d04"], "Test d04"),
    ("safer", "test", None, "Test mọi góc"),
    ("safer_home", "test", None, "Tại nhà (ngoài miền)"),
    ("le2i", "test", None, "Le2i"),
    ("urfd", "test", None, "URFD"),
]


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Giống sklearn.metrics.average_precision_score (tổng (R_k − R_{k−1})·P_k trên các ngưỡng phân biệt)."""
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(y)[last]
    if tps[-1] == 0:
        return float("nan")
    prec = tps / (last + 1)
    rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def per_video(run_dir: Path, ds: str, split: str, cams) -> tuple[dict, dict]:
    cfg = load_config(run_dir / "config.yaml")
    pp, tol = cfg["postprocess"], cfg["eval"]["tolerance_s"]
    th = read_json(run_dir / "threshold.json")
    preds = load_preds(run_dir, ds, split)
    keep = io.filter_cameras(list(preds), cfg["paths"]["processed_dir"], ds, cams)
    preds = {v: preds[v] for v in keep}
    gt = video_ground_truth(cfg, ds, {v: float(p["duration"]) for v, p in preds.items()})
    out = {}
    for vid, p in preds.items():
        al = alerts_from_probs(p["t"], p["prob"], th["threshold"], pp["k"], pp["n"], pp["cooldown_s"])
        r = evaluate_video(al, gt[vid]["events"], gt[vid]["ignore"], float(p["duration"]), tol)
        m = p["label"] != IGNORE
        out[vid] = {"n": r.n_events, "tp": r.tp, "fa": r.fa, "adl": r.adl_seconds, "lat": r.latencies,
                    "y": (p["label"][m] == 1).astype(np.int8), "s": p["prob"][m].astype(np.float64)}
    return out, th


def metrics(vids: list[str], pv: dict) -> dict:
    n = sum(pv[v]["n"] for v in vids)
    tp = sum(pv[v]["tp"] for v in vids)
    fa = sum(pv[v]["fa"] for v in vids)
    h = sum(pv[v]["adl"] for v in vids) / 3600
    y = np.concatenate([pv[v]["y"] for v in vids])
    s = np.concatenate([pv[v]["s"] for v in vids])
    lat = [x for v in vids for x in pv[v]["lat"]]
    return {"recall": tp / n if n else np.nan, "fa": fa, "fa_per_hour": fa / h if h else np.nan,
            "pr_auc": average_precision(y, s), "n_events": n, "tp": tp, "adl_hours": h,
            "latency_median_s": float(np.median(lat)) if lat else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="Tiền tố run A (mốc), vd e7_dgnn_lstm")
    ap.add_argument("--b", required=True, help="Tiền tố run B, vd e7_dgnn_tf")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="results/compare")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    runs = Path(a.runs_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = ["recall", "fa_per_hour", "pr_auc"]
    report, rows = [], []
    for ds, split, cams, label in EVALS:
        try:
            pv = {(m, s): per_video(runs / f"{pre}_s{s}", ds, split, cams)
                  for m, pre in (("A", a.a), ("B", a.b)) for s in a.seeds}
        except FileNotFoundError as e:
            print(f"bỏ qua {label}: {e}")
            continue
        ths = {k: v[1] for k, v in pv.items()}
        pv = {k: v[0] for k, v in pv.items()}
        vids = sorted(pv[("A", a.seeds[0])])
        vmeta = io.load_videos("data/processed", ds).set_index("video_id")
        cluster = {v: str(vmeta.loc[v, "subject_id"]) for v in vids}
        groups: dict[str, list[str]] = {}
        for v in vids:
            groups.setdefault(cluster[v], []).append(v)
        names = sorted(groups)
        point = {k: metrics(vids, pv[k]) for k in pv}
        for (m, s), r in point.items():
            rows.append({"set": label, "model": a.a if m == "A" else a.b, "seed": s,
                         "threshold": ths[(m, s)]["threshold"], "criterion": ths[(m, s)].get("criterion", ""), **r})
        boot = {k: [] for k in keys}
        for _ in range(a.n_boot):
            pick = rng.choice(len(names), len(names), replace=True)
            bv = [v for i in pick for v in groups[names[i]]]
            d = {k: [] for k in keys}
            for s in a.seeds:
                ma, mb = metrics(bv, pv[("A", s)]), metrics(bv, pv[("B", s)])
                for k in keys:
                    d[k].append(mb[k] - ma[k])
            for k in keys:
                boot[k].append(np.nanmean(d[k]))
        entry = {"set": label, "dataset": ds, "split": split, "camera": cams or "all",
                 "n_clusters": len(names), "n_videos": len(vids)}
        for k in keys:
            va = np.array([point[("A", s)][k] for s in a.seeds])
            vb = np.array([point[("B", s)][k] for s in a.seeds])
            lo, hi = np.nanpercentile(boot[k], [2.5, 97.5])
            entry[k] = {"A_mean": float(np.nanmean(va)), "A_std": float(np.nanstd(va, ddof=1)),
                        "B_mean": float(np.nanmean(vb)), "B_std": float(np.nanstd(vb, ddof=1)),
                        "delta": float(np.nanmean(vb - va)), "ci_lo": float(lo), "ci_hi": float(hi),
                        "A_seeds": va.tolist(), "B_seeds": vb.tolist()}
        entry["n_events"] = point[("A", a.seeds[0])]["n_events"]
        entry["adl_hours"] = point[("A", a.seeds[0])]["adl_hours"]
        entry["fa_A"] = [point[("A", s)]["fa"] for s in a.seeds]
        entry["fa_B"] = [point[("B", s)]["fa"] for s in a.seeds]
        report.append(entry)
        print(f"{label}: " + "  ".join(f"{k} Δ={entry[k]['delta']:+.3f} [{entry[k]['ci_lo']:+.3f}, {entry[k]['ci_hi']:+.3f}]"
                                       for k in keys), flush=True)

    (out / "compare.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "per_seed.csv", index=False)
    lines = [f"# {a.b} so với {a.a} (seed {', '.join(map(str, a.seeds))}; bootstrap {a.n_boot} lần theo cụm)", "",
             "| Tập | Chỉ số | " + a.a + " | " + a.b + " | Δ (B − A) | KTC 95% |", "| --- | --- | --- | --- | --- | --- |"]
    for e in report:
        for k in keys:
            r = e[k]
            lines.append(f"| {e['set']} | {k} | {r['A_mean']:.3f} ± {r['A_std']:.3f} | {r['B_mean']:.3f} ± {r['B_std']:.3f} "
                         f"| {r['delta']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] |")
    (out / "compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out}/compare.md, compare.json, per_seed.csv")


if __name__ == "__main__":
    main()

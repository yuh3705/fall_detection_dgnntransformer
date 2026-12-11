"""Tái hiện Wang & Deng, "Enhancing elderly care: efficient and reliable real-time fall detection algorithm",
Digital Health 10, 2024, doi:10.1177/20552076241233690. Chi tiết và các điểm phải tự quyết: docs/paper_wang2024.md.

5 đặc trưng mỗi frame (rộng, cao, tỷ lệ khung bao khớp; độ cao trọng tâm; vận tốc dọc) -> random forest 2 tầng
(tầng 1: đứng / không đứng; tầng 2: ngã / không ngã, chỉ train trên frame không đứng).

Hai chế độ:
  protocol  cùng giao thức dự án: train SAFER train, ghi dự đoán cho mọi tập test như predict.py
            (sau đó dùng evaluate.py: ngưỡng chọn trên val, hậu xử lý 3-of-5 + cooldown).
  paper     giao thức của bài báo: gộp frame Le2i + URFD, cân bằng lớp, chia 70/30 theo FRAME (và thêm bản chia theo VIDEO).

python scripts/paper_wang2024.py protocol --seeds 0 1 2
python scripts/paper_wang2024.py paper --seeds 0 1 2
"""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

import _bootstrap  # noqa: F401
from falldet.config import load_config, save_config
from falldet.data import io
from falldet.data.labels import IGNORE, frame_labels, load_label_map
from falldet.evaluation import preds_dir
from falldet.features import L_HIP, R_HIP, forward_fill
from falldet.utils import write_json

L_ANK, R_ANK = 15, 16
FRAME_H = 480.0  # bài báo dùng khung 640x480; giữ đúng tỷ lệ khung gốc của từng dataset
ASPECT = {"safer": 3072 / 2048, "safer_home": 1920 / 1080, "le2i": 4 / 3, "urfd": 4 / 3}
EVAL_SPLITS = [("safer", "val"), ("safer", "test"), ("safer_home", "test"), ("le2i", "test"), ("urfd", "test")]
STANDING_PREFIX = ("walk", "stand", "run", "jump", "reach", "unstable")  # SAFER: lớp coi là "đứng"


def features(pose: dict, dataset: str, n: int) -> np.ndarray:
    """(T, 5) = [w, h, w/h, h_centroid, v_y]; chỉ dùng quá khứ (forward-fill, sai phân lùi n frame)."""
    k, _ = forward_fill(pose["kpts"], pose["bbox"], pose["valid"])
    aspect = ASPECT[dataset]
    aspect = float(pose.get("aspect", aspect))  # một số cảnh Le2i là 320x180, xem load_video
    x, y = k[..., 0] * FRAME_H * aspect, k[..., 1] * FRAME_H
    w = x.max(1) - x.min(1)
    h = y.max(1) - y.min(1)
    hc = (y[:, [L_ANK, R_ANK]].mean(1) - y[:, [L_HIP, R_HIP]].mean(1))  # công thức (4): chân - hông
    vy = np.zeros_like(hc)
    vy[n:] = (hc[n:] - hc[:-n]) / n * float(pose["fps"])  # công thức (5)
    return np.stack([w, h, w / np.maximum(h, 1.0), hc, vy], axis=1).astype(np.float32)


class Cascade:
    """Tầng 1: P(không đứng). Tầng 2: P(ngã | không đứng). Điểm = p2 nếu p1 >= 0,5, ngược lại 0."""

    def __init__(self, seed: int, trees: int = 100):
        kw = dict(n_estimators=trees, random_state=seed, n_jobs=-1)
        self.rf1, self.rf2 = RandomForestClassifier(**kw), RandomForestClassifier(**kw)

    def fit(self, X, nonstand, fall, seed: int):
        i1 = balance(nonstand, seed)
        self.rf1.fit(X[i1], nonstand[i1])
        sub = np.flatnonzero(nonstand == 1)
        i2 = sub[balance(fall[sub], seed + 1)]
        self.rf2.fit(X[i2], fall[i2])
        return len(i1), len(i2)

    def score(self, X, valid):
        p = np.zeros(len(X), np.float32)
        m = np.flatnonzero(valid)  # không thấy người -> bỏ qua phân loại (như bài báo)
        if len(m):
            m = m[self.rf1.predict_proba(X[m])[:, 1] >= 0.5]
        if len(m):
            p[m] = self.rf2.predict_proba(X[m])[:, 1]
        return p


def balance(y: np.ndarray, seed: int) -> np.ndarray:
    """Chỉ số cân bằng 1:1 bằng cách bỏ bớt lớp đông."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    k = min(len(pos), len(neg))
    return np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])


@lru_cache(maxsize=None)
def le2i_aspects(processed_dir):
    """video_id -> rộng/cao, đọc từ header video."""
    v = pd.read_csv(Path(processed_dir) / "le2i" / "videos.csv")
    out = {}
    for vid, path in zip(v["video_id"], v["video_path"]):
        cap = cv2.VideoCapture(str(path))
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        assert w and h, f"không đọc được {path}"
        out[vid] = w / h
    return out


def load_video(cfg, dataset, vid, n):
    pose = io.load_pose(cfg["paths"]["pose_dir"], dataset, vid)
    if dataset == "le2i":
        pose["aspect"] = le2i_aspects(cfg["paths"]["processed_dir"])[vid]
    return features(pose, dataset, n), pose


def safer_train_set(cfg, split, n):
    """Mọi frame (có người, không thuộc vùng bỏ qua) của SAFER: X, nhãn không-đứng, nhãn ngã."""
    p, lm = cfg["paths"], load_label_map(cfg["data"]["label_map"])
    segments = io.load_segments(p["processed_dir"], "safer")
    X, ns, fall = [], [], []
    for vid in io.videos_in_split(p["processed_dir"], "safer", split):
        f, pose = load_video(cfg, "safer", vid, n)
        seg = segments[segments["video_id"] == vid]
        y = frame_labels(seg, pose["t"], lm)
        standing = np.zeros(len(y), bool)
        for s, e, c in zip(seg["start_s"], seg["end_s"], seg["label"]):
            if str(c).lower().startswith(STANDING_PREFIX) and not str(c).lower().startswith("unstable_pre"):
                standing[(pose["t"] >= s) & (pose["t"] < e)] = True
        keep = (y != IGNORE) & pose["valid"].astype(bool)
        X.append(f[keep])
        fall.append((y[keep] == 1).astype(np.int8))
        ns.append((~standing[keep] | (y[keep] == 1)).astype(np.int8))  # frame đang ngã luôn là "không đứng"
    return np.concatenate(X), np.concatenate(ns), np.concatenate(fall)


def predict_split(cfg, model, dataset, split, n, run_dir):
    p, lm = cfg["paths"], load_label_map(cfg["data"]["label_map"])
    segments = io.load_segments(p["processed_dir"], dataset)
    out = preds_dir(run_dir, dataset, split)
    out.mkdir(parents=True, exist_ok=True)
    vids = io.videos_in_split(p["processed_dir"], dataset, split)
    data = [(v, *load_video(cfg, dataset, v, n)) for v in vids]
    stride, fps = cfg["inference"]["stride"], cfg["data"]["fps"]
    ends = [np.arange(0, len(f), stride) for _, f, _ in data]
    # gộp mọi video thành một lần gọi RF cho nhanh
    X = np.concatenate([f[e] for (_, f, _), e in zip(data, ends)])
    V = np.concatenate([pose["valid"][e].astype(bool) for (_, _, pose), e in zip(data, ends)])
    prob = np.split(model.score(X, V), np.cumsum([len(e) for e in ends])[:-1])
    for (vid, _, pose), e, pr in zip(data, ends, prob):
        labels = frame_labels(segments[segments["video_id"] == vid], pose["t"], lm)
        np.savez_compressed(out / f"{vid}.npz", t=pose["t"][e], prob=pr, label=labels[e],
                            conf=pose["kpts"][e, :, 2].mean(1), valid=pose["valid"][e],
                            duration=np.float64(pose["t"][-1] + 1.0 / fps))
    return prob, [frame_labels(segments[segments["video_id"] == v], pose["t"], lm)[e]
                  for (v, _, pose), e in zip(data, ends)]


def run_protocol(a):
    cfg = load_config("configs/tcn.yaml")
    # Bài báo không cho biết n của công thức (5): chọn trên VAL (PR-AUC cửa sổ, seed 0)
    scores = {}
    for n in a.n_grid:
        model = Cascade(0, a.trees)
        model.fit(*safer_train_set(cfg, "train", n), seed=0)
        prob, lab = predict_split(cfg, model, "safer", "val", n, Path("runs/_wang_nsearch"))
        p, y = np.concatenate(prob), np.concatenate(lab)
        scores[n] = float(average_precision_score(y[y != IGNORE], p[y != IGNORE]))
        print(f"n={n:2d}  val PR-AUC {scores[n]:.4f}", flush=True)
    n = max(scores, key=scores.get)
    print(f"chọn n={n}")
    train = safer_train_set(cfg, "train", n)
    for seed in a.seeds:
        run = Path(f"runs/p1_wang_s{seed}")
        run.mkdir(parents=True, exist_ok=True)
        c = load_config("configs/tcn.yaml")
        c["model"] = {"name": "wang2024", "trees": a.trees, "vy_n": n}
        c["train"]["seed"] = seed
        save_config(c, run / "config.yaml")
        model = Cascade(seed, a.trees)
        n1, n2 = model.fit(*train, seed=seed)
        write_json({"vy_n": n, "val_pr_auc_by_n_seed0": scores, "stage1_samples": n1, "stage2_samples": n2,
                    "frames_train": int(len(train[0])), "fall_frames_train": int(train[2].sum())}, run / "train_info.json")
        for ds, split in EVAL_SPLITS:
            predict_split(cfg, model, ds, split, n, run)
        print(f"seed {seed}: train {n1} / {n2} frame (tầng 1 / tầng 2) -> {run}", flush=True)


def clip_frames(cfg, dataset, n):
    """Giao thức bài báo (Le2i/URFD): frame có người; ngã = 1; không đứng = ngã hoặc nằm (theo nhãn đoạn)."""
    p, lm = cfg["paths"], load_label_map(cfg["data"]["label_map"])
    segments = io.load_segments(p["processed_dir"], dataset)
    X, ns, fall, grp = [], [], [], []
    for vid in io.videos_in_split(p["processed_dir"], dataset, "test"):
        f, pose = load_video(cfg, dataset, vid, n)
        seg = segments[segments["video_id"] == vid]
        y = frame_labels(seg, pose["t"], lm) == 1
        lying = np.zeros(len(y), bool)
        for s, e, c in zip(seg["start_s"], seg["end_s"], seg["label"]):
            if "lie" in str(c).lower() or "lying" in str(c).lower():
                lying[(pose["t"] >= s) & (pose["t"] < e)] = True
        keep = pose["valid"].astype(bool)
        X.append(f[keep])
        fall.append(y[keep].astype(np.int8))
        ns.append((y | lying)[keep].astype(np.int8))
        grp.extend([f"{dataset}/{vid}"] * int(keep.sum()))
    return np.concatenate(X), np.concatenate(ns), np.concatenate(fall), np.array(grp)


def frame_report(y, pred):
    tp, tn = int(((y == 1) & pred).sum()), int(((y == 0) & ~pred).sum())
    fp, fn = int(((y == 0) & pred).sum()), int(((y == 1) & ~pred).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return {"accuracy": (tp + tn) / len(y), "sensitivity": sens, "specificity": spec, "precision": prec,
            "f1": 2 * prec * sens / max(prec + sens, 1e-9), "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def run_paper(a):
    cfg = load_config("configs/tcn.yaml")
    n = a.paper_n
    parts = [clip_frames(cfg, d, n) for d in ("le2i", "urfd")]
    X, ns, fall, grp = (np.concatenate([p[i] for p in parts]) for i in range(4))
    out = {"vy_n": n, "frames_total": int(len(X)), "fall_frames": int(fall.sum()), "runs": []}
    for seed in a.seeds:
        idx = balance(fall, seed)  # bài báo: giảm frame không ngã cho cân bằng, rồi chia 70/30
        splits = {"frame": train_test_split(idx, test_size=0.3, random_state=seed, stratify=fall[idx])}
        tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(idx, groups=grp[idx]))
        splits["video"] = (idx[tr], idx[te])
        for name, (tr, te) in splits.items():
            model = Cascade(seed, a.trees)
            model.fit(X[tr], ns[tr], fall[tr], seed)
            pred = model.score(X[te], np.ones(len(te), bool)) >= 0.5
            m = frame_report(fall[te], pred)
            out["runs"].append({"split": name, "seed": seed, "n_train": len(tr), "n_test": len(te), **m})
            print(f"chia theo {name:5s} seed {seed}: " + "  ".join(f"{k} {m[k]:.4f}" for k in
                  ("accuracy", "sensitivity", "specificity", "precision", "f1")), flush=True)
    Path("results").mkdir(exist_ok=True)
    write_json(out, Path("results/paper_wang_framelevel.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["protocol", "paper"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--trees", type=int, default=100)
    ap.add_argument("--n-grid", type=int, nargs="+", default=[1, 3, 5, 15])
    ap.add_argument("--paper-n", type=int, default=5)
    a = ap.parse_args()
    run_protocol(a) if a.mode == "protocol" else run_paper(a)


if __name__ == "__main__":
    main()

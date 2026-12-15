"""Adapter: nhãn gốc của từng dataset -> videos / segments (/ splits) theo định dạng chuẩn (docs/data.md).

Mỗi hàm build_<tên>(root, dataset, **kw) trả về (videos, segments) hoặc (videos, segments, splits).

Lưu ý tái lập: dữ liệu trong data/processed/ do bản gốc của adapter tạo ra là nguồn chuẩn của mọi số liệu. Bản này
viết lại theo kiểm thử (tests/test_*_adapter.py) và docs/data.md; cách bốc ngẫu nhiên người cho val của SAFER có thể
khác bản gốc (bản gốc: p010, p011, p019, p024, p031 làm val).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

VIDEO_COLS = ["video_id", "dataset", "subject_id", "session_id", "camera_id", "video_path", "fps"]
SEG_COLS = ["video_id", "start_s", "end_s", "label"]

# ----------------------------------------------------------------------------------------------- SAFER
SAFER_LAB = "raw/Safer-Activities-Full-Dataset/normal"
SAFER_HOME = "raw/SAFER-Activites-Test-Dataset"  # tên thư mục gốc viết thiếu chữ i
POST_FALL = {"lie_down", "lying_down", "sit_floor", "bend"}


def relabel_safer_context(acts: list[str]) -> list[str]:
    """unstable ngay trước fall -> unstable_pre_fall; chuỗi nằm/ngồi sàn/cúi liền sau fall -> post_fall_<nhãn>."""
    out = list(acts)
    for i, a in enumerate(acts):
        if a == "unstable" and i + 1 < len(acts) and acts[i + 1] == "fall":
            out[i] = "unstable_pre_fall"
    after_fall = False
    for i, a in enumerate(acts):
        if a == "fall":
            after_fall = True
        elif after_fall and a in POST_FALL:
            out[i] = f"post_fall_{a}"
        else:
            after_fall = False
    return out


def _hms(s: str) -> float:
    h, m, sec = str(s).strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def read_safer_csv(path: str | Path) -> pd.DataFrame:
    """CSV SAFER (cột Action, Start Time, End Time) -> start_s, end_s, label đã gán lại theo ngữ cảnh.
    Dòng trống (CSV thật có giữa file và phần đệm cuối) được coi là chỗ ngắt ngữ cảnh rồi bỏ đi."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    act_col = next(c for c in df.columns if c.strip().lower() == "action")
    st_col = next(c for c in df.columns if c.strip().lower().startswith("start"))
    en_col = next(c for c in df.columns if c.strip().lower().startswith("end"))
    blocks, cur = [], []
    for _, r in df.iterrows():
        a = str(r[act_col]).strip()
        if not a or not str(r[st_col]).strip():
            if cur:
                blocks.append(cur)
            cur = []
            continue
        cur.append((_hms(r[st_col]), _hms(r[en_col]), a))
    if cur:
        blocks.append(cur)
    rows = []
    for b in blocks:
        labels = relabel_safer_context([a for _, _, a in b])
        rows += [(s, e, lab) for (s, e, _), lab in zip(b, labels)]
    return pd.DataFrame(rows, columns=["start_s", "end_s", "label"])


def _subject_split(subjects_train: list[str], val_frac: float, seed: int = 0) -> set[str]:
    subs = sorted(set(subjects_train))
    n_val = max(1, int(round(val_frac * len(subs))))
    rng = np.random.default_rng(seed)
    return set(rng.choice(subs, n_val, replace=False).tolist())


def build_safer(root, dataset: str, camera: str | None = None, val_frac: float = 0.15):
    """SAFER lab, phần không xe lăn: danh sách video lấy từ split chính thức theo người; val = val_frac số người train."""
    root = Path(root)
    csv_dir = root / SAFER_LAB / "CSVs"
    split_of = {}
    for sp in ("train", "test"):
        for name in (root / "splits" / f"non_wheelchair_subject_{sp}.txt").read_text().split():
            split_of[name.strip()] = sp
    videos, segs, cache = [], [], {}
    for name, sp in sorted(split_of.items()):
        m = re.match(r"(.+)_(d\d+)\.mp4$", name)
        if not m:
            continue
        session, cam = m.groups()
        if camera and cam != camera:
            continue
        csv = csv_dir / f"{session}.csv"
        if not csv.exists():
            continue
        subj = re.search(r"(p\d+)", session).group(1)
        vid = Path(name).stem
        if session not in cache:
            cache[session] = read_safer_csv(csv)
        s = cache[session].copy()
        s.insert(0, "video_id", vid)
        segs.append(s)
        videos.append({"video_id": vid, "dataset": dataset, "subject_id": subj, "session_id": session, "camera_id": cam,
                       "video_path": str(root / SAFER_LAB / "Videos" / name), "fps": 0, "_split": sp})
    v = pd.DataFrame(videos)
    val_subj = _subject_split(v.loc[v["_split"] == "train", "subject_id"].tolist(), val_frac)
    v.loc[v["subject_id"].isin(val_subj), "_split"] = "val"
    splits = v[["video_id", "_split"]].rename(columns={"_split": "split"})
    return v[VIDEO_COLS], pd.concat(segs, ignore_index=True)[SEG_COLS], splits


def build_safer_home(root, dataset: str, camera: str | None = None, val_frac: float = 0.0,
                     pickle_name: str = "aic_normal_test_set_with_split_3d.pkl"):
    """30 video quay tại nhà: tên video lấy từ pickle pose (không cần tải video); toàn bộ là test.
    Day_02_P01_Camera_02 -> CSV Day_02_P01.csv; day_normal_p05_cam2 -> day_normal_p05.csv; người home_pXX, góc cXX."""
    from falldet.data.safer_pose import load_pickle

    root = Path(root)
    data = load_pickle(root, pickle_name)
    ann = data["annotations"] if isinstance(data, dict) else data
    names = sorted({Path(a["frame_dir"]).stem for a in ann})
    csv_dir = root / SAFER_HOME / "CSVs"
    csvs = {p.stem.lower(): p for p in csv_dir.glob("*.csv")}
    videos, segs = [], []
    for name in names:
        m = re.match(r"(.+?)_(?:camera_?|cam)(\d+)$", name, flags=re.I)
        if not m:
            continue
        session, cam = m.group(1), f"c{int(m.group(2)):02d}"
        if camera and cam != camera:
            continue
        csv = csvs.get(session.lower())
        if csv is None:
            continue
        subj = "home_p" + re.search(r"p(\d+)", session, flags=re.I).group(1).zfill(2)
        s = read_safer_csv(csv)
        s.insert(0, "video_id", name)
        segs.append(s)
        videos.append({"video_id": name, "dataset": dataset, "subject_id": subj, "session_id": session, "camera_id": cam,
                       "video_path": str(root / SAFER_HOME / "Videos" / f"{name}.mp4"), "fps": 0})
    v = pd.DataFrame(videos, columns=VIDEO_COLS)
    return v, pd.concat(segs, ignore_index=True)[SEG_COLS], pd.DataFrame({"video_id": v["video_id"], "split": "test"})


# ----------------------------------------------------------------------------------------------- URFD
URFD_FPS = 30.0


def _runs(frames: np.ndarray, labels: list[str], fps: float):
    """Gộp các frame liên tiếp (1-based) cùng nhãn thành đoạn [(f_đầu − 1)/fps, f_cuối/fps]; khoảng trống = không nhãn."""
    out = []
    for f, lab in zip(frames, labels):
        s, e = (f - 1) / fps, f / fps
        if out and out[-1][2] == lab and abs(out[-1][1] - s) < 1e-9:
            out[-1] = (out[-1][0], e, lab)
        else:
            out.append((s, e, lab))
    return out


def urfd_segments(seq: str, frames: np.ndarray, labels: np.ndarray, fps: float = URFD_FPS):
    """Nhãn theo frame của URFD (-1 không nằm, 0 đang ngã / đang nằm xuống, 1 nằm) -> [(start_s, end_s, label)].
    Chuỗi ngã: -1 adl, 0 fall, 1 post_fall_lying_down (bỏ qua). Chuỗi ADL: -1 adl, 0 lie_down, 1 lying_down."""
    fall = seq.startswith("fall")
    names = {-1: "adl", 0: "fall" if fall else "lie_down", 1: "post_fall_lying_down" if fall else "lying_down"}
    o = np.argsort(frames)
    return _runs(np.asarray(frames)[o], [names[int(x)] for x in np.asarray(labels)[o]], fps)


def _crop_rgb(src: Path, dst: Path) -> tuple[float, int]:
    """*-cam0.mp4 của URFD ghép depth (trái) | RGB (phải): cắt nửa phải, ghi FFV1 (không nén thêm)."""
    import cv2

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or URFD_FPS
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"FFV1"), fps, (w // 2, h))
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.write(f[:, w // 2:])
        n += 1
    out.release()
    cap.release()
    return fps, n


def build_urfd(root, dataset: str, **_):
    root = Path(root)
    lab = pd.concat([pd.read_csv(root / f, header=None) for f in ("urfall-cam0-falls.csv", "urfall-cam0-adls.csv")
                     if (root / f).exists()], ignore_index=True)
    videos, segs = [], []
    for seq, g in lab.groupby(0):
        src = root / f"{seq}-cam0.mp4"
        if not src.exists():
            continue
        dst = root / "rgb" / f"{seq}.avi"
        if not dst.exists():
            _crop_rgb(src, dst)
        vid = f"urfd_{seq}"
        for s, e, l in urfd_segments(seq, g[1].to_numpy(), g[2].to_numpy()):
            segs.append((vid, s, e, l))
        videos.append({"video_id": vid, "dataset": dataset, "subject_id": vid, "session_id": vid, "camera_id": "cam0",
                       "video_path": str(dst), "fps": URFD_FPS})
    v = pd.DataFrame(videos, columns=VIDEO_COLS)
    return v, pd.DataFrame(segs, columns=SEG_COLS), pd.DataFrame({"video_id": v["video_id"], "split": "test"})


# ----------------------------------------------------------------------------------------------- Le2i
LE2I_SCENES = ("Coffee_room_01", "Coffee_room_02", "Home_01", "Home_02")  # Office, Lecture room không có nhãn


def le2i_segments(start: int, end: int, n_frames: int, fps: float):
    """Frame bắt đầu/kết thúc ngã (1-based; 0,0 = không ngã) -> trước ngã adl, ngã fall, sau ngã tới hết video
    post_fall_lying_down (bỏ qua: nằm / đứng dậy chưa gán nhãn)."""
    dur = n_frames / fps
    if start <= 0 or end <= 0:
        return [(0.0, dur, "adl")]
    s, e = (start - 1) / fps, end / fps
    out = [(0.0, s, "adl")] if s > 0 else []
    out.append((s, e, "fall"))
    if e < dur:
        out.append((e, dur, "post_fall_lying_down"))
    return out


def build_le2i(root, dataset: str, **_):
    import cv2

    root = Path(root)
    videos, segs = [], []
    for scene in LE2I_SCENES:
        sdir = next((d for d in sorted(root.rglob(scene)) if d.is_dir() and any(d.rglob("*.avi"))), None)
        if sdir is None:
            continue
        anns = {p.stem.lower(): p for p in sdir.rglob("*.txt")}
        for avi in sorted(sdir.rglob("*.avi")):
            ann = anns.get(avi.stem.lower())
            if ann is None:
                continue
            lines = [l.strip() for l in ann.read_text(errors="ignore").splitlines() if l.strip()]
            start, end = int(float(lines[0].split(",")[0])), int(float(lines[1].split(",")[0]))
            cap = cv2.VideoCapture(str(avi))
            fps, n = cap.get(cv2.CAP_PROP_FPS) or 25.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            num = re.search(r"\((\d+)\)", avi.stem)
            vid = f"le2i_{scene}_{num.group(1) if num else avi.stem}"
            for s, e, l in le2i_segments(start, end, n, fps):
                segs.append((vid, s, e, l))
            videos.append({"video_id": vid, "dataset": dataset, "subject_id": vid, "session_id": vid, "camera_id": scene,
                           "video_path": str(avi), "fps": fps})
    v = pd.DataFrame(videos, columns=VIDEO_COLS)
    return v, pd.DataFrame(segs, columns=SEG_COLS), pd.DataFrame({"video_id": v["video_id"], "split": "test"})


# ----------------------------------------------------------------------------------------------- CSV tổng quát
def build_csv(root, dataset: str, **_):
    """<root>/annotations.csv: video_path, subject_id, start_s, end_s, label (tùy chọn session_id, camera_id, fps)."""
    root = Path(root)
    a = pd.read_csv(root / "annotations.csv")
    a["video_id"] = a["video_path"].map(lambda p: Path(str(p)).stem)
    v = a.groupby("video_id").first().reset_index()
    v["dataset"] = dataset
    v["session_id"] = v["session_id"] if "session_id" in v else v["video_id"]
    v["camera_id"] = v["camera_id"] if "camera_id" in v else "cam0"
    v["fps"] = v["fps"] if "fps" in v else 0
    v["video_path"] = v["video_path"].map(lambda p: str(root / p) if not Path(str(p)).is_absolute() else str(p))
    return v[VIDEO_COLS], a[SEG_COLS]


ADAPTERS = {"safer": build_safer, "safer_home": build_safer_home, "urfd": build_urfd, "le2i": build_le2i, "csv": build_csv}

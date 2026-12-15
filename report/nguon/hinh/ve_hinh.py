# -*- coding: utf-8 -*-
"""Sinh MỌI số liệu, bảng và hình của báo cáo + slide từ runs/ và results/ (không gõ số tay).

Ra:
  report/nguon/bao_cao/generated/so_lieu.tex   macro \\so{khoa} và các macro tên riêng
  report/nguon/bao_cao/generated/bang_*.tex    bảng LaTeX
  report/nguon/bao_cao/images/*.pdf            hình cho báo cáo
  report/nguon/slide/img/*.png                 hình cho slide (vẽ đúng kích thước hiển thị)
  report/nguon/hinh/out/so_lieu.json           số liệu cho script slide

python report/nguon/hinh/ve_hinh.py          (chạy từ gốc dự án; cần numpy, pandas, matplotlib)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
RUNS, RES = ROOT / "runs", ROOT / "results"
BC = ROOT / "report/nguon/bao_cao"
GEN, IMG = BC / "generated", BC / "images"
SIMG = ROOT / "report/nguon/slide/img"
OUT = ROOT / "report/nguon/hinh/out"
for d in (GEN, IMG, SIMG, OUT):
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ màu (đã kiểm bằng validate_palette.js: PASS)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#1b2433", "#52514e", "#d9d9d6"
GRAYS = {"rule": "#b9b8b3", "tcn": "#6f6e69", "gcn": "#9a9993"}
FAMS = [  # (tiền tố run, tên hiển thị, khóa ngắn, màu)
    ("e1_rule", "Luật thủ công", "rule", GRAYS["rule"]),
    ("e1_tcn", "TCN", "tcn", GRAYS["tcn"]),
    ("e1_gcn", "ST-GCN", "gcn", GRAYS["gcn"]),
    ("e7_dgnn_lstm", "DGNN + LSTM", "lstm", BLUE),
    ("e7_dgnn_tf", "DGNN + Transformer", "tf", ORANGE),
]
FAM = {k: (p, n, c) for p, n, k, c in FAMS}
SETS = [  # (đuôi file metrics, tên hiển thị, khóa ngắn, dataset, split, camera)
    ("safer_val", "Val (mọi góc)", "val", "safer", "val", None),
    ("safer_test_d04", "Test d04", "d04", "safer", "test", ["d04"]),
    ("safer_test", "Test mọi góc", "all", "safer", "test", None),
    ("safer_home_test", "Tại nhà", "home", "safer_home", "test", None),
    ("le2i_test", "Le2i", "le2i", "le2i", "test", None),
    ("urfd_test", "URFD", "urfd", "urfd", "test", None),
]
SET = {k: (stem, name, ds, sp, cam) for stem, name, k, ds, sp, cam in SETS}
CLIP_SETS = ("le2i", "urfd")  # clip ngắn: FA/h không có nghĩa, báo số FA

# Kết quả lần chạy E7 trước đó (máy RTX 4060 Laptop, 07/12/2026), chép từ docs/improvement_dgnn_transformer.md mục 6.2
# (PR-AUC, recall); chỉ dùng để đối chiếu khả năng tái lập.
GOC_E7 = {
    "lstm": {"val": (0.905, 0.769), "d04": (0.964, 0.898), "all": (0.937, 0.873), "home": (0.568, 0.484),
             "le2i": (0.839, 0.774), "urfd": (0.362, 0.344)},
    "tf": {"val": (0.907, 0.789), "d04": (0.968, 0.891), "all": (0.945, 0.872), "home": (0.588, 0.500),
           "le2i": (0.876, 0.825), "urfd": (0.320, 0.433)},
}
# E1 lần trước (PROGRESS.md mục 3), PR-AUC và recall; None = không ghi lại
GOC_E1 = {
    "rule": {"d04": (0.453, 0.201), "home": (0.205, 0.141), "le2i": (0.748, 0.141), "urfd": (0.250, 0.067)},
    "tcn": {"val": (0.899, 0.734), "d04": (0.972, 0.896), "all": (0.938, 0.860), "home": (0.551, 0.415),
            "le2i": (0.858, 0.717), "urfd": (0.321, 0.289)},
    "gcn": {"val": (0.909, 0.765), "d04": (0.975, 0.893), "all": (None, 0.885), "home": (0.542, 0.468),
            "le2i": (0.878, 0.734), "urfd": (0.579, 0.589)},
}


# ------------------------------------------------------------------ đọc kết quả
def runs_of(key: str) -> list[Path]:
    pre = FAM[key][0]
    if key == "rule":
        return [RUNS / pre] if (RUNS / pre / "threshold.json").exists() else []
    out = [d for d in sorted(RUNS.glob(f"{pre}_s*")) if re.fullmatch(rf"{pre}_s\d+", d.name) and (d / "threshold.json").exists()]
    return sorted(out, key=lambda d: int(d.name.rsplit("_s", 1)[1]))


def seed_of(run: Path) -> int:
    return int(run.name.rsplit("_s", 1)[1]) if "_s" in run.name else 0


def mjson(run: Path, set_key: str) -> dict | None:
    p = run / f"metrics_{SET[set_key][0]}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def values(key: str, set_key: str, field: str, seeds=None) -> np.ndarray:
    v = []
    for r in runs_of(key):
        if seeds is not None and seed_of(r) not in seeds:
            continue
        m = mjson(r, set_key)
        if m is not None and m.get(field) is not None:
            v.append(float(m[field]))
    return np.array(v, float)


# ------------------------------------------------------------------ định dạng số kiểu Việt
def vn(x, nd=3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:.{nd}f}"
    if "." in s:
        a, b = s.split(".")
    else:
        a, b = s, ""
    neg = a.startswith("-")
    a = a.lstrip("-")
    if len(a) > 3:
        a = f"{int(a):,}".replace(",", ".")
    return ("-" if neg else "") + a + ("," + b if b else "")


def vint(n) -> str:
    return f"{int(round(n)):,}".replace(",", ".")


def ms(v: np.ndarray, nd=3) -> str:
    if len(v) == 0:
        return "--"
    if len(v) == 1:
        return vn(v[0], nd)
    return f"{vn(v.mean(), nd)} $\\pm$ {vn(v.std(ddof=1), nd)}"


vn_axis = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

MACROS: dict[str, str] = {}
NAMED: dict[str, str] = {}
J: dict = {}


def so(key: str, val: str) -> None:
    MACROS[key] = val


# ------------------------------------------------------------------ kiểu hình
def style(mode: str):
    base = {"font.family": "DejaVu Sans", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
            "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984", "axes.labelcolor": INK,
            "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "pdf.fonttype": 42, "legend.frameon": False,
            "axes.axisbelow": True, "lines.linewidth": 2.0}
    if mode == "slide":
        base.update({"font.size": 17, "axes.labelsize": 17, "axes.titlesize": 17, "xtick.labelsize": 16,
                     "ytick.labelsize": 16, "legend.fontsize": 16, "figure.dpi": 100, "savefig.dpi": 100})
    else:
        base.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8.5})
    plt.rcParams.update(base)


def save(fig, name: str, mode: str, rect=None):
    if mode == "slide":
        fig.tight_layout(pad=0.5, rect=rect)
        fig.savefig(SIMG / f"{name}.png", bbox_inches=None)
    else:
        fig.tight_layout(pad=0.4, rect=rect)
        fig.savefig(IMG / f"{name}.pdf")
    plt.close(fig)


def figsize(mode: str, report=(6.3, 2.6), slide=(10.4, 3.9)):
    return slide if mode == "slide" else report


# ------------------------------------------------------------------ 1. đường học
def fig_hoc(mode: str):
    style(mode)
    fig, ax = plt.subplots(figsize=figsize(mode, (6.3, 2.5), (10.4, 3.9)))
    for key in ("lstm", "tf"):
        logs = [pd.read_csv(r / "train_log.csv") for r in runs_of(key) if (r / "train_log.csv").exists()]
        if not logs:
            continue
        n = max(len(l) for l in logs)
        arr = np.full((len(logs), n), np.nan)
        for i, l in enumerate(logs):
            arr[i, : len(l)] = l["val_pr_auc"].values
        ep = np.arange(1, n + 1)
        for row in arr:
            ax.plot(ep, row, color=FAM[key][2], alpha=0.25, lw=1)
        mean = np.nanmean(arr, 0)
        ok = np.sum(~np.isnan(arr), 0) >= max(2, len(logs) // 2 + 1)
        ax.plot(ep[ok], mean[ok], color=FAM[key][2], lw=2.2, label=f"{FAM[key][1]} (TB {len(logs)} seed)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("PR-AUC cửa sổ (val)")
    ax.yaxis.set_major_formatter(vn_axis)
    ax.legend(loc="lower right")
    save(fig, "hoc_e7", mode)


# ------------------------------------------------------------------ 2. PR-AUC theo tập (dot plot)
def fig_prauc(mode: str, keys=("rule", "tcn", "gcn", "lstm", "tf"), name="prauc_tap"):
    style(mode)
    fig, ax = plt.subplots(figsize=figsize(mode, (6.3, 2.8), (10.4, 4.1)))
    sets = [s for s in ("val", "d04", "all", "home", "le2i", "urfd")]
    keys = [k for k in keys if runs_of(k)]
    if not keys:
        plt.close(fig)
        return
    width = 0.8 / len(keys)
    for i, k in enumerate(keys):
        for j, s in enumerate(sets):
            v = values(k, s, "window_pr_auc")
            if len(v) == 0:
                continue
            x = j - 0.4 + width * (i + 0.5)
            ax.scatter(np.full(len(v), x), v, s=14 if mode != "slide" else 30, color=FAM[k][2], alpha=0.45, lw=0, zorder=2)
            ax.plot([x - width * 0.38, x + width * 0.38], [v.mean()] * 2, color=FAM[k][2], lw=2.6, zorder=3,
                    label=FAM[k][1] if j == 0 else None, solid_capstyle="round")
    ax.set_xticks(range(len(sets)), [SET[s][1] for s in sets])
    ax.set_ylabel("PR-AUC cửa sổ")
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(vn_axis)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(keys), loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.2)
    save(fig, name, mode)


# ------------------------------------------------------------------ 3. đường recall – FA/h
def mean_curve(key: str, stem: str):
    cs = []
    for r in runs_of(key):
        p = r / f"curve_{stem}.csv"
        if p.exists():
            cs.append(pd.read_csv(p).set_index("threshold")[["fa_per_hour", "event_recall"]])
    if not cs:
        return None, []
    m = sum(cs) / len(cs)
    return m, cs


def fig_recall_fa(mode: str, seeds=None):
    style(mode)
    fig, axes = plt.subplots(1, 2, figsize=figsize(mode, (6.3, 2.6), (10.8, 3.9)))
    for ax, (s, xmax) in zip(axes, (("d04", 12), ("home", 40))):
        budgets = np.linspace(0, xmax, 121)
        for key in ("tcn", "lstm", "tf"):
            runs = [r for r in runs_of(key) if seeds is None or key not in ("lstm", "tf") or seed_of(r) in seeds]
            curves = [fine_curve(r, s) for r in runs]
            curves = [c for c in curves if c is not None]
            if not curves:
                continue
            R = np.array([[c.loc[c["fa_per_hour"] <= b + 1e-9, "event_recall"].max() if (c["fa_per_hour"] <= b + 1e-9).any()
                           else np.nan for b in budgets] for c in curves])
            ok = ~np.isnan(R).any(0)
            ax.plot(budgets[ok], R[:, ok].mean(0), color=FAM[key][2], lw=2 if key != "tcn" else 1.6,
                    ls="-" if key != "tcn" else "--", label=FAM[key][1], drawstyle="steps-post")
            if key != "tcn":
                ax.fill_between(budgets[ok], R[:, ok].min(0), R[:, ok].max(0), color=FAM[key][2], alpha=0.12, lw=0, step="post")
                fa = values(key, s, "fa_per_hour", seeds)
                rc = values(key, s, "event_recall", seeds)
                ax.scatter(fa.mean(), rc.mean(), s=40 if mode != "slide" else 80, color=FAM[key][2], edgecolor="white",
                           lw=1.5, zorder=4)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 1)
        ax.set_title(SET[s][1] + (" (134 lần ngã)" if s == "d04" else " (270 đoạn ngã)"), loc="left")
        ax.set_xlabel("Giới hạn cảnh báo giả / giờ ADL")
        ax.xaxis.set_major_formatter(vn_axis)
        ax.yaxis.set_major_formatter(vn_axis)
    axes[0].set_ylabel("Recall sự kiện tốt nhất")
    axes[0].legend(loc="lower right")
    save(fig, "recall_fa", mode)


# ------------------------------------------------------------------ 4. bootstrap (forest)
def fig_forest(mode: str, comp: list[dict]):
    style(mode)
    fig, axes = plt.subplots(1, 2, figsize=figsize(mode, (6.3, 2.5), (10.8, 3.9)), sharey=True)
    labels = [e["set"] for e in comp]
    y = np.arange(len(comp))[::-1]
    for ax, (k, title) in zip(axes, (("pr_auc", "Δ PR-AUC (Transformer − LSTM)"), ("recall", "Δ recall (Transformer − LSTM)"))):
        for yi, e in zip(y, comp):
            d, lo, hi = e[k]["delta"], e[k]["ci_lo"], e[k]["ci_hi"]
            col = ORANGE if lo > 0 else (BLUE if hi < 0 else INK2)
            ax.plot([lo, hi], [yi, yi], color=col, lw=2.4, solid_capstyle="round")
            ax.scatter([d], [yi], color=col, s=30 if mode != "slide" else 70, zorder=3, edgecolor="white", lw=1)
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(title, loc="left")
        ax.xaxis.set_major_formatter(vn_axis)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, labels)
    save(fig, "bootstrap_e7", mode)


# ------------------------------------------------------------------ 5. attention
def fig_attention(mode: str, att: dict):
    style(mode)
    W = int(att["window"])
    lag = (np.arange(W) - (W - 1)) / float(att["fps"])  # giây so với khung hiện tại (âm = quá khứ)
    L = att["fall"].shape[1]
    fig, axes = plt.subplots(1, L + 1, figsize=figsize(mode, (6.3, 2.3), (10.8, 3.9)))
    for l in range(L):
        ax = axes[l]
        for name, col, lab in (("adl", BLUE, "Cửa sổ ADL"), ("fall", ORANGE, "Cửa sổ ngã")):
            a = att[name][:, l, :]  # (seed, W)
            ax.plot(lag, a.mean(0), color=col, lw=2, label=lab)
            ax.fill_between(lag, a.min(0), a.max(0), color=col, alpha=0.18, lw=0)
        ax.axhline(1 / W, color=INK2, lw=0.8, ls=":")
        ax.set_title(f"Lớp {l + 1}", loc="left")
        ax.set_xlabel("Khung (s, 0 = hiện tại)")
        ax.xaxis.set_major_formatter(vn_axis)
        ax.yaxis.set_major_formatter(vn_axis)
    axes[0].set_ylabel("Trọng số attention")
    axes[0].legend(loc="upper center")
    # nhìn lùi trung bình (giây) theo thời điểm hiện tại so với lúc bắt đầu ngã
    ax = axes[-1]
    rel_t = att["rel_bins_s"]
    back = -(att["rel"] * lag[None, None, None, :]).sum(-1)  # (seed, bin, L)
    for l, ls in zip(range(L), ("--", "-")):
        b = back[:, :, l]
        ax.plot(rel_t, b.mean(0), color=ORANGE, lw=2, ls=ls, label=f"Lớp {l + 1}")
        ax.fill_between(rel_t, b.min(0), b.max(0), color=ORANGE, alpha=0.15, lw=0)
        adl = -(att["adl"][:, l, :] * lag).sum(-1).mean()
        ax.axhline(adl, color=BLUE, lw=1, ls=ls)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_title("Nhìn lùi trung bình (s)", loc="left")
    ax.set_xlabel("So với lúc bắt đầu ngã (s)")
    ax.xaxis.set_major_formatter(vn_axis)
    ax.yaxis.set_major_formatter(vn_axis)
    ax.legend(loc="upper left")
    save(fig, "attention_e7", mode)


# ------------------------------------------------------------------ 6. ví dụ chuỗi xác suất
def fig_timeline(mode: str, vid: str, t0: float, t1: float, seed: int = 0):
    from falldet.config import load_config
    from falldet.data import io
    from falldet.data.labels import fall_events, ignore_intervals, load_label_map
    from falldet.evaluation import load_preds
    from falldet.postprocess import alerts_from_probs

    style(mode)
    cfg = load_config(ROOT / "configs/base.yaml")
    lm = load_label_map(ROOT / cfg["data"]["label_map"])
    seg = io.load_segments(ROOT / cfg["paths"]["processed_dir"], "safer")
    seg = seg[seg["video_id"] == vid]
    ev = fall_events(seg, lm)
    fig, axes = plt.subplots(2, 1, figsize=figsize(mode, (6.3, 2.9), (10.8, 4.3)), sharex=True)
    for ax, key in zip(axes, ("lstm", "tf")):
        run = RUNS / f"{FAM[key][0]}_s{seed}"
        p = load_preds(run, "safer", "test")[vid]
        th = json.loads((run / "threshold.json").read_text())["threshold"]
        dur = float(p["duration"])
        for a, b in ignore_intervals(seg, lm, dur):
            if b > t0 and a < t1:
                ax.axvspan(max(a, t0), min(b, t1), color="#ecebe7", lw=0)
        for a, b in ev:
            if b > t0 and a < t1:
                ax.axvspan(a, b, color=AQUA, alpha=0.35, lw=0)
        k = (p["t"] >= t0) & (p["t"] <= t1)
        ax.plot(p["t"][k], p["prob"][k], color=FAM[key][2], lw=1.6)
        ax.axhline(th, color=INK2, lw=0.9, ls="--")
        al = [x for x in alerts_from_probs(p["t"], p["prob"], th, 3, 5, 10) if t0 <= x <= t1]
        ax.scatter(al, [1.04] * len(al), marker="v", s=40 if mode != "slide" else 90, color=INK, zorder=4, clip_on=False)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("p(ngã)")
        ax.set_title(f"{FAM[key][1]} (seed {seed}, ngưỡng {vn(th, 3)})", loc="left")
        ax.yaxis.set_major_formatter(vn_axis)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(color=AQUA, alpha=0.35, label="đoạn ngã"), Patch(color="#ecebe7", label="vùng bỏ qua"),
                        Line2D([], [], color=INK2, ls="--", label="ngưỡng"),
                        Line2D([], [], color=INK, marker="v", ls="", label="cảnh báo")],
               loc="upper right", ncol=4, handlelength=1.4, columnspacing=1.0)
    axes[-1].set_xlabel("Thời gian trong video (s)")
    axes[-1].set_xlim(t0, t1)
    save(fig, "timeline_e7", mode, rect=(0, 0, 1, 0.9))


# ------------------------------------------------------------------ 7. cảnh báo giả theo hoạt động
VN_ACT = {"sitting_down": "ngồi xuống", "sit_down": "ngồi xuống", "bend": "cúi", "walk": "đi", "lie_down": "nằm xuống",
          "lying_down": "nằm xuống", "sit_floor": "ngồi sàn", "getting_up": "đứng dậy", "stand": "đứng", "sit": "ngồi",
          "unstable": "loạng choạng", "walk_abnormal": "đi bất thường", "stand_up": "đứng dậy", "standing_up": "đứng dậy",
          "adl": "ADL", "lying": "nằm", "run": "chạy", "jump": "nhảy", "reach": "với tay",
          "stand_exercise": "tập thể dục (đứng)", "": "không nhãn"}


def fa_by_activity(key: str, set_key: str) -> dict:
    from falldet.config import load_config
    from falldet.data import io
    from falldet.evaluation import load_preds, video_ground_truth
    from falldet.events import evaluate_video  # noqa: F401
    from falldet.postprocess import alerts_from_probs

    stem, _, ds, sp, cam = SET[set_key]
    counts: dict[str, int] = {}
    for run in runs_of(key):
        cfg = load_config(run / "config.yaml")
        th = json.loads((run / "threshold.json").read_text())["threshold"]
        preds = load_preds(run, ds, sp)
        keep = io.filter_cameras(list(preds), ROOT / cfg["paths"]["processed_dir"], ds, cam)
        preds = {v: preds[v] for v in keep}
        cfg["paths"]["processed_dir"] = str(ROOT / cfg["paths"]["processed_dir"])
        cfg["data"]["label_map"] = str(ROOT / cfg["data"]["label_map"])
        gt = video_ground_truth(cfg, ds, {v: float(p["duration"]) for v, p in preds.items()})
        seg = io.load_segments(cfg["paths"]["processed_dir"], ds)
        pp, tol = cfg["postprocess"], cfg["eval"]["tolerance_s"]
        for vid, p in preds.items():
            alerts = alerts_from_probs(p["t"], p["prob"], th, pp["k"], pp["n"], pp["cooldown_s"])
            wins = [(s, e + tol) for s, e in gt[vid]["events"]]
            s_v = seg[seg["video_id"] == vid]
            for a in alerts:
                if any(ws <= a <= we for ws, we in wins) or any(s <= a <= e for s, e in gt[vid]["ignore"]):
                    continue
                hit = s_v[(s_v["start_s"] <= a) & (s_v["end_s"] > a)]
                lab = str(hit["label"].iloc[0]) if len(hit) else ""
                counts[lab] = counts.get(lab, 0) + 1
    return counts


def fig_fa_types(mode: str, data: dict):
    style(mode)
    tot = {}
    for k in data:
        for lab, n in data[k].items():
            name = VN_ACT.get(lab, lab.replace("_", " "))
            tot.setdefault(name, {}).setdefault(k, 0)
            tot[name][k] += n
    names = sorted(tot, key=lambda n: -sum(tot[n].values()))[:7]
    fig, ax = plt.subplots(figsize=figsize(mode, (6.3, 2.4), (10.4, 3.9)))
    y = np.arange(len(names))[::-1]
    h = 0.38
    nseeds = {k: max(1, len(runs_of(k))) for k in data}
    for i, (k, col) in enumerate((("lstm", BLUE), ("tf", ORANGE))):
        if k not in data:
            continue
        v = np.array([tot[n].get(k, 0) / nseeds[k] for n in names])
        ax.barh(y + (h / 2 if i == 0 else -h / 2), v, height=h - 0.04, color=col, label=FAM[k][1])
        for yi, vi in zip(y, v):
            ax.text(vi + 0.15, yi + (h / 2 if i == 0 else -h / 2), vn(vi, 1), va="center",
                    fontsize=plt.rcParams["font.size"] - 1, color=INK2)
    ax.set_yticks(y, names)
    ax.set_xlabel("Số cảnh báo giả trung bình mỗi seed (tập tại nhà)")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(vn_axis)
    ax.legend(loc="lower right")
    save(fig, "fa_hoat_dong", mode)


# ------------------------------------------------------------------ bảng
def en_dash(text: str) -> str:
    """XeLaTeX ở máy này thiếu tex-text.tec nên "--" không thành gạch nối ngắn: ghi thẳng U+2013."""
    return text.replace("--", "\u2013")


def tex_table(path: str, body: str):
    (GEN / path).write_text(en_dash(body), encoding="utf-8")


def bang_e7(seeds):
    rows = []
    for s in ("val", "d04", "all", "home", "le2i", "urfd"):
        cells = [SET[s][1]]
        for f, nd in (("window_pr_auc", 3), ("event_recall", 3)):
            for k in ("lstm", "tf"):
                cells.append(ms(values(k, s, f, seeds), nd))
        for k in ("lstm", "tf"):
            fa = values(k, s, "fa", seeds)
            if s in CLIP_SETS:
                cells.append(f"{vn(fa.mean(), 1)} FA" if len(fa) else "--")
            else:
                cells.append(f"{vn(values(k, s, 'fa_per_hour', seeds).mean(), 2)} ({vn(fa.mean(), 1)})" if len(fa) else "--")
        rows.append(" & ".join(cells) + r" \\")
    body = (r"\begin{tabular}{@{}lcccccc@{}}\toprule" "\n"
            r" & \multicolumn{2}{c}{PR-AUC cửa sổ} & \multicolumn{2}{c}{Recall sự kiện} & \multicolumn{2}{c}{FA/h (số FA)} \\"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
            r"Tập & LSTM & Transformer & LSTM & Transformer & LSTM & Transformer \\\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n")
    tex_table("bang_e7.tex", body)


def bang_tieuchi(seeds):
    """Tiêu chí chốt trước (docs/improvement_dgnn_transformer.md mục 5). Quy tắc: |Δ| < độ lệch chuẩn seed (lớn hơn của
    hai biến thể) -> "không kết luận được", bất kể dấu."""
    g = lambda k, s, f: values(k, s, f, seeds)  # noqa: E731
    r_l, r_t = g("lstm", "d04", "event_recall"), g("tf", "d04", "event_recall")
    p_l, p_t = g("lstm", "d04", "window_pr_auc"), g("tf", "d04", "window_pr_auc")
    h_l, h_t = g("lstm", "home", "window_pr_auc"), g("tf", "home", "window_pr_auc")
    hr_l, hr_t = g("lstm", "home", "event_recall"), g("tf", "home", "event_recall")
    hf_l, hf_t = g("lstm", "home", "fa_per_hour"), g("tf", "home", "fa_per_hour")
    sd = lambda a, b: max(a.std(ddof=1), b.std(ddof=1))  # noqa: E731

    def judge(ok: bool, d: float, s_: float) -> str:
        if abs(d) < s_:
            return "nkl"  # không kết luận được
        return "dat" if ok else "khong"

    crit = {
        "T1a": (r_t.mean() - r_l.mean(), r_t.mean() - r_l.mean() >= -0.01, sd(r_l, r_t)),
        "T1b": (p_t.mean() - p_l.mean(), p_t.mean() - p_l.mean() >= 0, sd(p_l, p_t)),
        "T2a": (h_t.mean() - h_l.mean(), h_t.mean() - h_l.mean() >= 0.02, sd(h_l, h_t)),
        "T2b": (hr_t.mean() - hr_l.mean(), (hr_t.mean() - hr_l.mean() >= 0.03) and (hf_t.mean() <= hf_l.mean()), sd(hr_l, hr_t)),
    }
    v = {k: judge(ok, d, s_) for k, (d, ok, s_) in crit.items()}
    TXT = {"dat": "đạt", "khong": r"\textcolor{hustred}{không đạt}", "nkl": "không kết luận được"}
    mu = lambda x: vn(x.mean(), 3)  # noqa: E731  (độ lệch chuẩn đã có ở cột "SD seed")
    labels = {
        "T1a": ("(T1a) Test d04: recall giảm không quá 0,01", mu(r_l), mu(r_t)),
        "T1b": ("(T1b) Test d04: PR-AUC không giảm", mu(p_l), mu(p_t)),
        "T2a": ("(T2a) Tại nhà: PR-AUC tăng $\\ge$ 0,02", mu(h_l), mu(h_t)),
        "T2b": ("(T2b) Tại nhà: recall tăng $\\ge$ 0,03 và FA/h không tăng", f"{mu(hr_l)}; {vn(hf_l.mean(), 1)}/h",
                f"{mu(hr_t)}; {vn(hf_t.mean(), 1)}/h"),
    }
    rows = []
    for k in ("T1a", "T1b", "T2a", "T2b"):
        a, b, c = labels[k]
        d, _, s_ = crit[k]
        rows.append(f"{a} & {b} & {c} & {'+' if d >= 0 else ''}{vn(d, 3)} & {vn(s_, 3)} & {TXT[v[k]]} \\\\")
    body = (r"\small\begin{tabularx}{\linewidth}{@{}L{5.0cm}ccccY@{}}\toprule" "\n"
            r"Tiêu chí (chốt trước) & LSTM & Transformer & $\Delta$ & SD seed & Kết quả \\\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule\end{tabularx}" "\n")
    tex_table("bang_tieuchi.tex", body)

    def combine(keys, mode):
        vals = [v[k] for k in keys]
        if mode == "and":
            if "khong" in vals:
                return "khong"
            return "dat" if all(x == "dat" for x in vals) else "nkl"
        if "dat" in vals:
            return "dat"
        return "khong" if all(x == "khong" for x in vals) else "nkl"

    t1, t2 = combine(("T1a", "T1b"), "and"), combine(("T2a", "T2b"), "or")
    J["tieuchi"] = {**v, "T1": t1, "T2": t2}
    plain = {"dat": "đạt", "khong": "không đạt", "nkl": "không kết luận được"}
    for k, x in {**v, "T1": t1, "T2": t2}.items():
        so(f"tieuchi-{k.lower()}", plain[x])
    return t1, t2


def bang_bootstrap(comp: list[dict]):
    rows = []
    for e in comp:
        cells = [e["set"], str(e["n_clusters"])]
        for k, nd in (("pr_auc", 3), ("recall", 3), ("fa_per_hour", 2)):
            r = e[k]
            sig = r["ci_lo"] > 0 or r["ci_hi"] < 0
            txt = f"{'+' if r['delta'] >= 0 else ''}{vn(r['delta'], nd)} [{vn(r['ci_lo'], nd)}; {vn(r['ci_hi'], nd)}]"
            cells.append(r"\textbf{" + txt + "}" if sig else txt)
        rows.append(" & ".join(cells) + r" \\")
    body = (r"\begin{tabular}{@{}lcccc@{}}\toprule" "\n"
            r"Tập & Số cụm & $\Delta$ PR-AUC [KTC 95\%] & $\Delta$ recall [KTC 95\%] & $\Delta$ FA/h [KTC 95\%] \\\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n")
    tex_table("bang_bootstrap.tex", body)


def bang_thamchieu(seeds_e7):
    keys = [k for k in ("rule", "tcn", "gcn", "lstm", "tf") if runs_of(k)]
    rows = []
    for k in keys:
        sd = seeds_e7 if k in ("lstm", "tf") else None
        n = len(values(k, "d04", "window_pr_auc", sd))
        cells = [FAM[k][1], str(n) if k != "rule" else "--"]
        for s in ("val", "d04", "home", "le2i", "urfd"):
            cells.append(vn(values(k, s, "window_pr_auc", sd).mean(), 3) if len(values(k, s, "window_pr_auc", sd)) else "--")
        d_r, d_f = values(k, "d04", "event_recall", sd), values(k, "d04", "fa", sd)
        h_r, h_f = values(k, "home", "event_recall", sd), values(k, "home", "fa_per_hour", sd)
        cells.append(f"{vn(d_r.mean(), 3)} / {vn(d_f.mean(), 1)}" if len(d_r) else "--")
        cells.append(f"{vn(h_r.mean(), 3)} / {vn(h_f.mean(), 1)}" if len(h_r) else "--")
        rows.append(" & ".join(cells) + r" \\")
    body = (r"\begin{tabular}{@{}lcccccccc@{}}\toprule" "\n"
            r" & & \multicolumn{5}{c}{PR-AUC cửa sổ} & d04 & Tại nhà \\\cmidrule(lr){3-7}" "\n"
            r"Mô hình & Seed & Val & d04 & Tại nhà & Le2i & URFD & recall / số FA & recall / FA/h \\\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n")
    tex_table("bang_thamchieu.tex", body)


def bang_seed():
    rows = []
    for k in ("lstm", "tf", "tcn", "gcn"):
        for r in runs_of(k):
            th = json.loads((r / "threshold.json").read_text())
            cells = [FAM[k][1] if r == runs_of(k)[0] else "", str(seed_of(r)), vn(th["threshold"], 3) +
                     ("$^\\dagger$" if "F1" in th.get("criterion", "") or "f1" in th.get("criterion", "") else "")]
            for s in ("val", "d04", "home"):
                m = mjson(r, s)
                cells.append("--" if m is None else f"{vn(m['window_pr_auc'], 3)} · {vn(m['event_recall'], 3)} · {m['fa']}")
            for s in ("le2i", "urfd"):
                m = mjson(r, s)
                cells.append("--" if m is None else f"{vn(m['window_pr_auc'], 3)} · {vn(m['event_recall'], 3)}")
            rows.append(" & ".join(cells) + r" \\")
        if runs_of(k):
            rows.append(r"\midrule")
    if rows and rows[-1] == r"\midrule":
        rows.pop()
    body = (r"\begin{tabular}{@{}llcccccc@{}}\toprule" "\n"
            r"Mô hình & Seed & Ngưỡng & Val & Test d04 & Tại nhà & Le2i & URFD \\\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n")
    tex_table("bang_seed.tex", body)


def bang_goc(seeds):
    rows, dmain, durfd = [], [], []
    for s in ("val", "d04", "all", "home", "le2i", "urfd"):
        for k in ("lstm", "tf"):
            dp = abs(values(k, s, "window_pr_auc", seeds).mean() - GOC_E7[k][s][0])
            (durfd if s == "urfd" else dmain).append(dp)
        cells = [SET[s][1]]
        for k in ("lstm", "tf"):
            g = GOC_E7[k][s]
            p, r = values(k, s, "window_pr_auc", seeds), values(k, s, "event_recall", seeds)
            cells += [f"{vn(g[0], 3)} $\\to$ {vn(p.mean(), 3)}", f"{vn(g[1], 3)} $\\to$ {vn(r.mean(), 3)}"]
        rows.append(" & ".join(cells) + r" \\")
    body = (r"\begin{tabular}{@{}lcccc@{}}\toprule" "\n"
            r" & \multicolumn{2}{c}{DGNN + LSTM} & \multicolumn{2}{c}{DGNN + Transformer} \\\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
            r"Tập & PR-AUC & Recall & PR-AUC & Recall \\\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n")
    tex_table("bang_goc.tex", body)
    so("goc-maxd-main", vn(max(dmain), 3))
    so("goc-maxd-urfd", vn(max(durfd), 3))
    # recall ở ngưỡng khóa lệch bao nhiêu so với lần chạy gốc (ngoài URFD)
    drec = [abs(values(k, s, "event_recall", seeds).mean() - GOC_E7[k][s][1])
            for s in ("val", "d04", "all", "home", "le2i") for k in ("lstm", "tf")]
    so("goc-maxd-recall", vn(max(drec), 3))


MATCH_BUDGETS = (("d04", 2.64, "3 FA"), ("all", 2.0, "2/h"), ("home", 10.0, "10/h"))
# Lưới ngưỡng MỊN tới 0,99999: lưới của evaluate.py dừng ở 0,995, chưa đủ để một số run chạm mức ít cảnh báo giả
FINE_TH = np.unique(np.round(np.r_[np.arange(0.05, 0.951, 0.05), 1 - np.logspace(-1.3, -5, 45)], 7))
FINE_CACHE = RES / "fine_curves.json"
_FINE: dict = {}


def fine_curve(run: Path, set_key: str) -> pd.DataFrame | None:
    """(threshold, fa_per_hour, event_recall) trên lưới mịn; lưu đệm theo thời điểm sửa dự đoán."""
    from falldet.config import load_config
    from falldet.data import io
    from falldet.evaluation import event_metrics, load_preds, video_ground_truth

    stem, _, ds, sp, cam = SET[set_key]
    pdir = run / "preds" / f"{ds}_{sp}"
    if not pdir.exists():
        return None
    if not _FINE and FINE_CACHE.exists():
        _FINE.update(json.loads(FINE_CACHE.read_text()))
    key = f"v2|{run.name}|{set_key}"
    mt = max(f.stat().st_mtime for f in pdir.glob("*.npz"))
    if key in _FINE and _FINE[key]["mtime"] == mt:
        return pd.DataFrame(_FINE[key]["rows"])
    cfg = load_config(run / "config.yaml")
    preds = load_preds(run, ds, sp)
    keep = io.filter_cameras(list(preds), cfg["paths"]["processed_dir"], ds, cam)
    preds = {v: preds[v] for v in keep}
    gt = video_ground_truth(cfg, ds, {v: float(p["duration"]) for v, p in preds.items()})
    rows = []
    for th in FINE_TH:
        mm = event_metrics(preds, gt, float(th), cfg["postprocess"], cfg["eval"]["tolerance_s"])
        rows.append({"threshold": float(th), "fa_per_hour": mm["fa_per_hour"], "event_recall": mm["event_recall"], "fa": mm["fa"],
                     "event_f1": mm["event_f1"]})
    _FINE[key] = {"mtime": mt, "rows": rows}
    FINE_CACHE.write_text(json.dumps(_FINE))
    return pd.DataFrame(rows)


def recall_at_budget(run: Path, set_key: str, budget: float) -> float | None:
    c = fine_curve(run, set_key)
    if c is None:
        return None
    ok = c[c["fa_per_hour"] <= budget + 1e-9]
    return float(ok["event_recall"].max()) if len(ok) else 0.0


def bang_luoi_min(seeds):
    """Giao thức phụ: chọn ngưỡng trên val bằng LƯỚI MỊN (tới 0,99999) thay vì lưới của evaluate.py (tới 0,995), rồi áp lên
    test. Kiểm tra giả thuyết: chênh lệch recall ở ngưỡng khóa là do lưới ngưỡng bị chặn ở 0,995."""
    from falldet.events import select_threshold

    out = {}
    for k in ("tcn", "lstm", "tf"):
        for r in runs_of(k):
            if k in ("lstm", "tf") and seed_of(r) not in seeds:
                continue
            cv = fine_curve(r, "val")
            if cv is None:
                continue
            th, why = select_threshold(cv.to_dict("records"), 1.0)
            res = {"th": th, "ok": "max recall" in why}
            for s_ in ("d04", "home"):
                c = fine_curve(r, s_)
                if c is not None:
                    row = c.loc[(c["threshold"] - th).abs().idxmin()]
                    res[s_] = (float(row["event_recall"]), float(row["fa"]), float(row["fa_per_hour"]))
            out.setdefault(k, []).append(res)
    J["luoi_min"] = out
    rows = []
    for k in ("tcn", "lstm", "tf"):
        if k not in out:
            continue
        L = out[k]
        n_ok = sum(x["ok"] for x in L)
        cells = [FAM[k][1], f"{n_ok}/{len(L)}", ", ".join(f"{x['th']:.4f}".replace(".", ",") for x in L)]
        for s_ in ("d04", "home"):
            rc = np.array([x[s_][0] for x in L if s_ in x])
            fa = np.array([x[s_][1] for x in L if s_ in x]) if s_ == "d04" else np.array([x[s_][2] for x in L if s_ in x])
            cells.append(f"{ms(rc, 3)} / {vn(fa.mean(), 1)}")
            so(f"luoimin-{k}-{s_}-recall", ms(rc, 3))
            so(f"luoimin-{k}-{s_}-fa", vn(fa.mean(), 1))
        so(f"luoimin-{k}-ok", f"{n_ok}/{len(L)}")
        rows.append(" & ".join(cells) + r" \\")
    body = (r"\begin{tabular}{@{}lcL{3.6cm}cc@{}}\toprule" "\n"
            r"Mô hình & Đạt FA/h $\le 1$ trên val & Ngưỡng chọn (từng seed) & d04: recall / số FA & Tại nhà: recall / FA/h \\\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n")
    tex_table("bang_luoi_min.tex", body)


def overconfidence(seeds):
    """Tỉ lệ cửa sổ ADL có p(ngã) >= 0,995 (val, tại nhà): đo mức 'quá tự tin' khiến ngưỡng không chạm được FA/h thấp."""
    from falldet.evaluation import load_preds

    for k in ("tcn", "lstm", "tf"):
        for s_, ds, sp in (("val", "safer", "val"), ("home", "safer_home", "test")):
            v = []
            for r in runs_of(k):
                if k in ("lstm", "tf") and seed_of(r) not in seeds:
                    continue
                try:
                    preds = load_preds(r, ds, sp)
                except FileNotFoundError:
                    continue
                y = np.concatenate([p["label"] for p in preds.values()])
                pr = np.concatenate([p["prob"] for p in preds.values()])
                v.append(float((pr[y == 0] >= 0.995).mean() * 100))
            if v:
                so(f"{k}-{s_}-adl995", ms(np.array(v), 2) + r"\%")
                J.setdefault("adl995", {}).setdefault(k, {})[s_] = v


def bang_matched(seeds):
    """Recall ở CÙNG mức cảnh báo giả trên tập test (ngưỡng tối ưu sau khi biết kết quả test: chỉ để so khả năng phân
    biệt ở cùng điểm làm việc, không phải con số triển khai)."""
    rows = []
    for s, b, lab in MATCH_BUDGETS:
        cells = [f"{SET[s][1]} (FA/h $\\le$ {vn(b, 2 if b % 1 else 0)}, $\\approx$ {lab})"]
        for k in ("tcn", "lstm", "tf"):
            v = np.array([x for r in runs_of(k) if (k not in ("lstm", "tf") or seed_of(r) in seeds)
                          for x in [recall_at_budget(r, s, b)] if x is not None])
            cells.append(ms(v, 3))
            if len(v):
                so(f"match-{k}-{s}", ms(v, 3))
                J.setdefault("matched", {}).setdefault(k, {})[s] = [float(x) for x in v]
        rows.append(" & ".join(cells) + r" \\")
    body = (r"\begin{tabular}{@{}lccc@{}}\toprule" "\n"
            r"Tập (mức cảnh báo giả) & TCN & DGNN + LSTM & DGNN + Transformer \\\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n")
    tex_table("bang_matched.tex", body)


def bang_tocdo(speed: dict | None):
    rows = []
    for k in ("rule", "tcn", "gcn", "lstm", "tf"):
        name = {"lstm": "dgnn_lstm", "tf": "dgnn_tf"}.get(k, k)
        sp = (speed or {}).get(name, {})
        logs = [pd.read_csv(r / "train_log.csv") for r in runs_of(k) if (r / "train_log.csv").exists()]
        ep = np.array([int(l.loc[l["val_pr_auc"].idxmax(), "epoch"]) for l in logs]) if logs else np.array([])
        n_ep = np.array([len(l) for l in logs]) if logs else np.array([])
        sec = np.array([l["seconds"].median() for l in logs]) if logs else np.array([])
        cells = [FAM[k][1], vint(sp["params"]) if sp.get("params") else ("0" if k == "rule" else "--"),
                 vn(sp.get("cpu1_ms"), 2) if sp else "--", vn(sp.get("gpu_ms"), 2) if sp.get("gpu_ms") else "--",
                 vint(sp["gpu_windows_per_s_b1024"]) if sp.get("gpu_windows_per_s_b1024") else "--",
                 f"{vn(ep.mean(), 1)} / {vn(n_ep.mean(), 1)}" if len(ep) else "--",
                 vn(sec.mean(), 0) if len(sec) else "--"]
        rows.append(" & ".join(cells) + r" \\")
    body = (r"\begin{tabular}{@{}lrrrrcc@{}}\toprule" "\n"
            r"Mô hình & Tham số & CPU 1 luồng (ms) & GPU (ms) & GPU cửa sổ/s & Epoch tốt nhất / đã chạy & Giây/epoch$^{*}$ \\\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n")
    tex_table("bang_tocdo.tex", body)


# ------------------------------------------------------------------ main
def main():
    from falldet.config import load_config
    from falldet.models import build_model

    seeds_all = sorted({seed_of(r) for r in runs_of("tf")} & {seed_of(r) for r in runs_of("lstm")})
    seeds3 = [s for s in seeds_all if s in (0, 1, 2)]
    J["seeds_all"], J["seeds3"] = seeds_all, seeds3
    so("n-seeds", str(len(seeds_all)))
    NAMED["NumSeedsEseven"] = str(len(seeds_all))
    for k, cfgp in (("lstm", "dgnn_lstm"), ("tf", "dgnn_tf"), ("tcn", "tcn"), ("gcn", "gcn")):
        m = build_model(load_config(ROOT / f"configs/{cfgp}.yaml"))
        n = sum(p.numel() for p in m.parameters())
        so(f"{k}-params", vint(n))
    NAMED["NumParamsLSTM"], NAMED["NumParamsTF"] = MACROS["lstm-params"], MACROS["tf-params"]

    # số cửa sổ train (đọc từ log train của một run E7)
    for log in sorted(RUNS.glob("e7_s*.log")):
        m = re.search(r"train: (\d+) cửa sổ ngã / (\d+) ADL", log.read_text(encoding="utf-8", errors="ignore"))
        if m:
            NAMED["NumTrainPos"], NAMED["NumTrainNeg"] = vint(int(m.group(1))), vint(int(m.group(2)))
            break
    secs = []
    for k in ("lstm", "tf"):
        for r in runs_of(k):
            if (r / "train_log.csv").exists():
                secs.append(pd.read_csv(r / "train_log.csv")["seconds"].median())
    NAMED["EpochSec"] = vn(np.mean(secs), 0) if secs else "--"

    # macro số liệu từng họ / tập
    for k in ("rule", "tcn", "gcn", "lstm", "tf"):
        sd = seeds_all if k in ("lstm", "tf") else None
        for s in SET:
            for f, short, nd in (("window_pr_auc", "prauc", 3), ("event_recall", "recall", 3), ("fa_per_hour", "fah", 2),
                                 ("fa", "fa", 1), ("latency_median_s", "lat", 2), ("threshold", "th", 3)):
                v = values(k, s, f, sd)
                if len(v):
                    so(f"{k}-{s}-{short}", ms(v, nd))
                    so(f"{k}-{s}-{short}-m", vn(v.mean(), nd))
                    J.setdefault(k, {}).setdefault(s, {})[short] = [float(x) for x in v]
            if k in ("lstm", "tf", "tcn", "gcn"):
                v = values(k, s, "fa", sd)
                if len(v):
                    so(f"{k}-{s}-fa-seeds", "/".join(str(int(x)) for x in v))
        if k == "rule":
            for s in SET:
                m = mjson(RUNS / "e1_rule", s) if runs_of("rule") else None
                if m:
                    so(f"rule-{s}-tp", str(m["tp"]))
    ev = mjson(runs_of("tf")[0], "d04") if runs_of("tf") else None
    if ev:
        so("d04-events", str(ev["n_events"]))

    # số run fallback F1
    fb = []
    for k in ("lstm", "tf"):
        for r in runs_of(k):
            c = json.loads((r / "threshold.json").read_text()).get("criterion", "")
            if "F1" in c or "f1" in c:
                fb.append(f"{FAM[k][1]} seed {seed_of(r)}")
    so("e7-fallback", ", ".join(fb) if fb else "không có")
    so("e7-fallback-n", str(len(fb)))
    J["fallback"] = fb

    # bảng
    bang_e7(seeds_all)
    bang_tieuchi(seeds_all)
    bang_seed()
    bang_thamchieu(seeds_all)
    if all(len(values(k, "d04", "window_pr_auc", seeds3)) for k in ("lstm", "tf")):
        bang_goc(seeds3)
    speed = json.loads((RES / "speed.json").read_text()) if (RES / "speed.json").exists() else None
    bang_tocdo(speed)
    if speed:
        for k, name in (("lstm", "dgnn_lstm"), ("tf", "dgnn_tf"), ("tcn", "tcn"), ("gcn", "gcn")):
            so(f"{k}-cpu-ms", vn(speed[name]["cpu1_ms"], 2))
            if speed[name].get("gpu_ms"):
                so(f"{k}-gpu-ms", vn(speed[name]["gpu_ms"], 2))
        J["speed"] = speed
    ps = json.loads((RES / "pose_speed.json").read_text()) if (RES / "pose_speed.json").exists() else {}
    if "cpu" in ps:
        so("pose-cpu-ms", vn(ps["cpu"]["median_ms"], 0))
    if "0" in ps:
        so("pose-gpu-ms", vn(ps["0"]["median_ms"], 1))
    J["pose_speed"] = ps

    bang_matched(seeds_all)
    overconfidence(seeds_all)
    bang_luoi_min(seeds_all)

    # chỉ 3 seed đầu (0, 1, 2): để cho thấy kết luận ở ngưỡng khóa thay đổi thế nào khi thêm seed
    if len(seeds_all) > len(seeds3) and seeds3:
        for f, short in (("event_recall", "recall"), ("fa_per_hour", "fah")):
            a, b = values("lstm", "d04", f, seeds3), values("tf", "d04", f, seeds3)
            nd = 3 if short == "recall" else 2
            so(f"s3-lstm-d04-{short}", vn(a.mean(), nd))
            so(f"s3-tf-d04-{short}", vn(b.mean(), nd))
            d = b.mean() - a.mean()
            so(f"s3-d04-{short}-delta", f"{'+' if d >= 0 else ''}{vn(d, nd)}")
            so(f"s3-d04-{short}-sd", vn(max(a.std(ddof=1), b.std(ddof=1)), nd))
        p3 = RES / "e7_compare_s012" / "compare.json"
        if p3.exists():
            for e in json.loads(p3.read_text(encoding="utf-8")):
                if e["set"] == "Test d04":
                    r = e["recall"]
                    so("s3-boot-d04-recall", f"{'+' if r['delta'] >= 0 else ''}{vn(r['delta'], 3)} "
                                             f"[{vn(r['ci_lo'], 3)}; {vn(r['ci_hi'], 3)}]")
        fb3 = [x for x in J["fallback"] if int(x.rsplit(" ", 1)[1]) in seeds3]
        so("s3-fallback-n", str(len(fb3)))

    # bộ kết quả đầy đủ nhất đang có: e7_compare (mọi seed) nếu đã chạy, không thì e7_compare_s012
    comp_p = next((p for p in (RES / "e7_compare" / "compare.json", RES / "e7_compare_s012" / "compare.json") if p.exists()), None)
    comp = json.loads(comp_p.read_text(encoding="utf-8")) if comp_p else None
    if comp_p:
        J["bootstrap_file"] = str(comp_p.relative_to(ROOT))
    if comp:
        bang_bootstrap(comp)
        label_to_key = {"Val (mọi góc)": "val", "Test d04": "d04", "Test mọi góc": "all", "Tại nhà (ngoài miền)": "home",
                        "Le2i": "le2i", "URFD": "urfd"}  # nhãn EVALS của scripts/compare_runs.py
        for e in comp:
            sk = label_to_key[e["set"]]
            for f, short, nd in (("pr_auc", "prauc", 3), ("recall", "recall", 3), ("fa_per_hour", "fah", 2)):
                r = e[f]
                so(f"boot-{sk}-{short}", f"{'+' if r['delta'] >= 0 else ''}{vn(r['delta'], nd)} "
                                         f"[{vn(r['ci_lo'], nd)}; {vn(r['ci_hi'], nd)}]")
        J["bootstrap"] = comp
        J["bootstrap_seeds"] = seeds_all

    att_p = next((p for p in (RES / "e7_attention.npz", RES / "e7_attention_s012.npz") if p.exists()), None)
    att = dict(np.load(att_p)) if att_p else None
    if att is not None:
        J["attention_file"] = str(att_p.relative_to(ROOT))
        J["attention_n_seeds"] = int(att["fall"].shape[0])
    if att is not None:
        W = int(att["window"])
        for l in range(att["fall"].shape[1]):
            for name in ("fall", "adl"):
                a = att[name][:, l, :].mean(0)
                so(f"att-{name}-l{l + 1}-last5", vn(a[-5:].sum() * 100, 0) + r"\%")  # 5 khung gần nhất (0,33 s)
                so(f"att-{name}-l{l + 1}-last15", vn(a[-15:].sum() * 100, 0) + r"\%")
        lag = (np.arange(W) - (W - 1)) / float(att["fps"])
        for l in range(att["fall"].shape[1]):
            for name in ("fall", "adl"):
                so(f"att-back-{name}-l{l + 1}", vn(float(-(att[name][:, l, :] * lag).sum(-1).mean()), 2))
        so("att-nseeds", str(att["fall"].shape[0]))
        so("att-pfall", vn(float(np.median(att["p_fall"])), 3))
        so("att-padl", vn(float(np.median(att["p_adl"])), 4))
        J["attention_last5"] = {n: [float(att[n][:, l, -5:].sum(-1).mean()) for l in range(att[n].shape[1])] for n in ("fall", "adl")}

    fa_types = {}
    for k in ("lstm", "tf"):
        if runs_of(k) and all((r / "preds" / "safer_home_test").exists() for r in runs_of(k)):
            fa_types[k] = fa_by_activity(k, "home")
    J["fa_types_home"] = fa_types
    for k, tot in fa_types.items():  # trung bình mỗi seed cho vài nhóm hoạt động được nhắc trong văn bản
        n = max(1, len(runs_of(k)))
        by_vn: dict[str, int] = {}  # gộp theo tên tiếng Việt giống hình (lie_down + lying_down = "nằm xuống")
        for act, c in tot.items():
            by_vn[VN_ACT.get(act, act)] = by_vn.get(VN_ACT.get(act, act), 0) + c
        for act, key in (("đi", "walk"), ("ngồi xuống", "sitdown"), ("cúi", "bend"), ("nằm xuống", "lyingdown")):
            so(f"fatype-{k}-{key}", vn(by_vn.get(act, 0) / n, 1))

    # hình
    for mode in ("report", "slide"):
        fig_hoc(mode)
        fig_prauc(mode)
        fig_prauc(mode, keys=("lstm", "tf"), name="prauc_e7")
        fig_recall_fa(mode, seeds_all)
        if comp:
            fig_forest(mode, comp)
        if att is not None:
            fig_attention(mode, att)
        if fa_types:
            fig_fa_types(mode, fa_types)
        tl = J.get("timeline")
        if tl is None:
            tl = pick_timeline()
            J["timeline"] = tl
        if tl:
            fig_timeline(mode, tl["vid"], tl["t0"], tl["t1"])

    # ghi macro
    lines = [r"% Sinh tự động bởi report/nguon/hinh/ve_hinh.py; đừng sửa tay.",
             r"\providecommand{\so}[1]{\ifcsname SO:#1\endcsname\csname SO:#1\endcsname\else\textbf{\textcolor{red}{??#1}}\fi}"]
    for k, v in sorted(MACROS.items()):
        lines.append(rf"\expandafter\def\csname SO:{k}\endcsname{{{v}}}")
    for k, v in sorted(NAMED.items()):
        lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    (GEN / "so_lieu.tex").write_text(en_dash("\n".join(lines)) + "\n", encoding="utf-8")
    J["macros"] = MACROS
    J["named"] = NAMED
    (OUT / "so_lieu.json").write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(MACROS)} macro, bảng -> {GEN}, hình -> {IMG}, {SIMG}")


def pick_timeline():
    """Chọn đoạn 60 s của một video test d04 có nhiều lần ngã nhất (seed 0 của cả hai biến thể đã có dự đoán)."""
    from falldet.config import load_config
    from falldet.data import io
    from falldet.data.labels import fall_events, load_label_map

    run = RUNS / "e7_dgnn_tf_s0"
    if not (run / "preds" / "safer_test").exists() or not (RUNS / "e7_dgnn_lstm_s0" / "preds" / "safer_test").exists():
        return None
    cfg = load_config(ROOT / "configs/base.yaml")
    lm = load_label_map(ROOT / cfg["data"]["label_map"])
    pdir = ROOT / cfg["paths"]["processed_dir"]
    seg = io.load_segments(pdir, "safer")
    vids = io.filter_cameras(io.videos_in_split(pdir, "safer", "test"), pdir, "safer", ["d04"])
    best = None
    for v in vids:
        ev = fall_events(seg[seg["video_id"] == v], lm)
        for a, _ in ev:
            n = sum(1 for s, _ in ev if a - 5 <= s <= a + 55)
            if best is None or n > best[0]:
                best = (n, v, a - 5)
    if best is None:
        return None
    return {"vid": best[1], "t0": float(max(0, best[2])), "t1": float(max(0, best[2]) + 60)}


if __name__ == "__main__":
    main()

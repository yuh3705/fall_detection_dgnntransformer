# -*- coding: utf-8 -*-
"""Biểu đồ matplotlib cho slide: vẽ ĐÚNG kích thước hiển thị (dpi 100, figsize = px/100), chữ 16-17 pt tức khoảng 22 px.
Không dùng bbox_inches="tight" (làm đổi kích thước); dùng fig.tight_layout(pad=.5).
Kích thước gợi ý (px): toàn slide có callout bên dưới 1040 x 390; hai ô cạnh nhau 1080 x 390; hình có chú thích nhiều 980 x 360.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

RED, NAVY, GREEN, ORANGE, GRAY = "#ce1628", "#003366", "#1f9d55", "#e08a00", "#7a8499"
SIZES = {"full": (10.4, 3.9), "two": (10.8, 3.9), "tall": (9.8, 3.6)}
vn_axis = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))     # dấu phẩy thập phân kiểu Việt cho trục tuyến tính

def apply_slide_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17, "axes.labelsize": 17, "axes.titlesize": 17,
                         "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 16, "axes.grid": True, "grid.alpha": .3,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 100, "pdf.fonttype": 42})

def new_fig(kind="full", **kw):
    apply_slide_style()
    return plt.subplots(figsize=SIZES.get(kind, kind), **kw)

def save(fig, path):
    fig.tight_layout(pad=.5)
    fig.savefig(path, bbox_inches=None)       # đúng px đã định
    plt.close(fig)
    print("đã vẽ", path)

def log_floor(values, floor):
    """Trục log không vẽ được giá trị 0: đặt sàn và GHI RÕ ở chú thích ("giá trị 0 vẽ ở 10^-5")."""
    return [max(v, floor) for v in values]

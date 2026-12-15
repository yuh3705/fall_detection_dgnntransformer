# -*- coding: utf-8 -*-
"""Dựng slide bảo vệ BTL IT4653 "Phát hiện té ngã từ chuỗi khung xương 2D" (HTML 1280x720 theme HUST).

Số liệu đọc từ report/nguon/hinh/out/so_lieu.json (sinh bởi report/nguon/hinh/ve_hinh.py), hình đọc từ img/.

    python report/nguon/slide/bao_ve.py                  # -> report/nguon/slide/out/deck.html + Kich_ban_bao_ve.md
    cd report/nguon/slide && python fit_up.py out/deck.html && python check_deck.py out/deck.html
    python render.py out/deck.html out/png ../../Slide_bao_ve.pdf
    python xuat_pptx.py out/deck.html ../../Slide_bao_ve.pptx ../../Kich_ban_bao_ve.md

Bộ công cụ deck_kit / theme HUST / render / fit_up / check_deck / xuat_pptx lấy từ bộ nộp của nhóm Đề tài 9 (IT4653),
chỉ đổi đường dẫn Chrome.
"""
import json
from pathlib import Path

from deck_kit import GRAY, GREEN, NAVY, ORANGE, RED, Deck, arrow, box, callout, cols, img, src, svg, tbl, txt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
J = json.loads((ROOT / "report/nguon/hinh/out/so_lieu.json").read_text(encoding="utf-8"))
M = J["macros"]

TV = {"huy": "Nguyễn Mai Huy", "dat": "Đoàn Xuân Công Đạt (20235030)", "nhan": "Nguyễn Đức Nhẫn"}
CHUONG = {1: "Giới thiệu đề tài", 2: "Phân tích bài toán", 3: "Cơ sở lý thuyết và thuật toán",
          4: "Thiết kế và cài đặt hệ thống", 5: "Kết quả, đánh giá", 6: "Kết luận và hướng phát triển"}


def m(key: str) -> str:
    """Macro số liệu (định dạng LaTeX) -> HTML."""
    v = M.get(key, "??" + key)
    return v.replace(r"$\pm$", "±").replace(r"\%", "%").replace("$", "").replace(r"\to", "→")


def m0(key: str) -> str:
    """Chỉ lấy giá trị trung bình của macro dạng 'x ± sd'."""
    return m(key).split(" ")[0]


def lead(text: str) -> str:
    return f'<p class="lead">{text}</p>'


def kpis(items, ncol=None):
    ncol = ncol or len(items)
    return (f'<div class="kpis" style="grid-template-columns:repeat({ncol},1fr)">'
            + "".join(f'<div class="kpi"><b>{a}</b><span>{b}</span></div>' for a, b in items) + "</div>")


def ul(items) -> str:
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


CH_START: dict[int, int] = {}  # chương -> số thứ tự slide đầu tiên của chương (1-based)
NOTES: list[tuple[int, str]] = []  # (số slide, lời nói) -> kịch bản


def chuong(d: Deck, k: int):
    CH_START[k] = len(d.items) + 1


def say(d: Deck, text: str):
    NOTES.append((len(d.items), text))


# ----------------------------------------------------------------------------------------------- sơ đồ SVG
def svg_pipeline():
    w, h = 1160, 300
    b = [
        (10, 30, 190, 90, ["Video RGB", "camera cố định"]),
        (250, 30, 200, 90, ["YOLO26n-Pose", "17 khớp COCO"]),
        (500, 30, 200, 90, ["15 khung/s", "điền khớp thiếu"]),
        (750, 30, 190, 90, ["Đặc trưng", "17×3 + 6"]),
        (990, 30, 160, 90, ["Cửa sổ", "2 s / 0,2 s"]),
        (690, 180, 260, 100, ["Mô hình học sâu", "p(ngã)"]),
        (380, 180, 240, 100, ["3-trong-5", "+ khóa 10 s"]),
        (60, 180, 250, 100, ["Cảnh báo ngã", "(trực tuyến)"]),
    ]
    inner = ""
    for i, (x, y, bw, bh, lines) in enumerate(b):
        fill, stroke = ("#fbe9eb", RED) if i == 5 else (("#e6f5ec", GREEN) if i == 7 else ("#e8f0fb", NAVY))
        inner += box(x, y, bw, bh, lines, fill=fill, stroke=stroke, fs=25)
    for x1, y1, x2, y2 in ((200, 75, 248, 75), (450, 75, 498, 75), (700, 75, 748, 75), (940, 75, 988, 75),
                           (1070, 120, 900, 178), (690, 230, 622, 230), (380, 230, 312, 230)):
        inner += arrow(x1, y1, x2, y2, color=GRAY, w=3)
    return svg(w, h, inner)


def svg_arch():
    w, h = 1160, 330
    inner = ""
    inner += box(10, 20, 220, 80, ["khớp", "(30, 17, 3)"], fs=24)
    inner += box(280, 10, 330, 100, ["DGNN từng khung", "3 khối 16→32→64", "cạnh rồi đỉnh, A + B"], fs=23)
    inner += box(660, 20, 230, 80, ["[TB đỉnh, TB cạnh]", "128 / khung"], fs=23)
    inner += box(940, 20, 210, 80, ["⊕ toàn thân (6)", "Linear → d = 64"], fs=23)
    inner += box(150, 190, 380, 110, ["LSTM", "2 lớp, ẩn 64, một chiều"], fill="#e3eefb", stroke="#2a78d6", fs=24)
    inner += box(600, 190, 420, 110, ["Transformer encoder", "2 lớp, 4 head, mặt nạ nhân quả"],
                 fill="#fdeee6", stroke="#eb6834", fs=24)
    inner += txt(565, 250, "hoặc", fs=24, color=RED, bold=True)
    for x1, y1, x2, y2 in ((230, 60, 278, 60), (610, 60, 658, 60), (890, 60, 938, 60)):
        inner += arrow(x1, y1, x2, y2, color=GRAY, w=3)
    inner += arrow(1045, 100, 900, 186, color=GRAY, w=3) + arrow(1000, 100, 420, 186, color=GRAY, w=3)
    inner += txt(1090, 270, "bước cuối", fs=21, color=GRAY) + txt(1090, 298, "→ p(ngã)", fs=21, color=GRAY)
    return svg(w, h, inner)


def svg_skeleton():
    """Cây xương có hướng COCO-17, gốc hông trái (mũi tên cha -> con)."""
    P = {0: (200, 40), 1: (185, 28), 2: (215, 28), 3: (165, 38), 4: (235, 38), 5: (150, 95), 6: (250, 95),
         7: (120, 160), 8: (280, 160), 9: (105, 220), 10: (295, 220), 11: (170, 215), 12: (230, 215),
         13: (165, 290), 14: (235, 290), 15: (160, 360), 16: (240, 360)}
    E = [(11, 12), (11, 5), (12, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 0), (0, 1), (0, 2), (1, 3), (2, 4),
         (11, 13), (13, 15), (12, 14), (14, 16)]
    inner = ""
    for p, c in E:
        (x1, y1), (x2, y2) = P[p], P[c]
        k = 0.82
        inner += arrow(x1, y1, x1 + (x2 - x1) * k, y1 + (y2 - y1) * k, color=NAVY, w=3)
    for j, (x, y) in P.items():
        col = RED if j == 11 else ORANGE
        inner += f'<circle cx="{x}" cy="{y}" r="{9 if j == 11 else 6}" fill="{col}"/>'
    inner += txt(95, 250, "gốc: hông trái", fs=20, color=RED, bold=True, bg=False)
    return svg(400, 390, inner)


# ----------------------------------------------------------------------------------------------- slide
def build():
    d = Deck("Phát hiện té ngã từ chuỗi khung xương 2D",
             authors=[TV["huy"], TV["dat"], TV["nhan"]],
             course="Học sâu và ứng dụng (IT4653), GVHD: PGS.TS. Phạm Văn Hải", minutes=15)
    d.cover("Phát hiện té ngã từ chuỗi khung xương 2D", "", kicker="Báo cáo bài tập lớn IT4653")
    say(d, "(Huy) Em chào thầy. Nhóm em gồm ba thành viên: Nguyễn Mai Huy, Đoàn Xuân Công Đạt và Nguyễn Đức Nhẫn. "
           "Đề tài của nhóm là phát hiện té ngã từ chuỗi khung xương 2D.")

    agenda = "".join(f'<li><b>{k}.</b> {v}<div class="sub">{s}</div></li>' for k, v, s in (
        (1, CHUONG[1], "Bối cảnh · bài toán · mục tiêu"),
        (2, CHUONG[2], "Dữ liệu · gán nhãn, chia dữ liệu · đánh giá theo sự kiện"),
        (3, CHUONG[3], "Mạng đồ thị DGNN · LSTM và Transformer nhân quả"),
        (4, CHUONG[4], "Pipeline nhân quả · kiến trúc, huấn luyện · web app"),
        (5, CHUONG[5], "So sánh mô hình · đánh đổi cảnh báo giả · phân tích lỗi"),
        (6, CHUONG[6], "Kết luận · hạn chế · hướng phát triển")))
    d.slide("Nội dung trình bày", '<style>.agenda.cmp>li{font-size:25px;margin:0 0 7px;padding:4px 14px}'
            '.agenda.cmp .sub{font-size:21px}</style>' + f'<ol class="agenda cmp">{agenda}</ol>', "Nội dung")
    say(d, "Bài trình bày đi theo sáu chương của báo cáo.")

    # ------------------------------------------------------------------- chương 1
    chuong(d, 1)
    d.slide("1.1 Bối cảnh: phát hiện ngã từ khung xương",
            lead("Phát hiện ngã sớm giảm thời gian nằm chờ; chỉ dùng khung xương để giữ riêng tư")
            + kpis([("684 nghìn", "ca tử vong do ngã mỗi năm (WHO)"), ("17 khớp", "mỗi khung: tọa độ (x, y) và độ tin cậy"),
                    ("2 giây", "cửa sổ quá khứ, cập nhật mỗi 0,2 s")])
            + ul(["Camera không cần người dùng đeo hay sạc thiết bị như cảm biến đeo.",
                  "Chỉ giữ <b>khung xương 2D</b>: mô hình không thấy mặt, căn phòng; dữ liệu gọn, ít phụ thuộc ánh sáng.",
                  "Cú ngã có dạng đặc trưng: hông hạ nhanh, thân chuyển từ đứng sang nằm trong khoảng 1 giây."]),
            "Chương 1")
    say(d, "Té ngã là nguyên nhân hàng đầu gây chấn thương và tử vong do tai nạn ở người cao tuổi, khoảng 684 nghìn ca tử vong mỗi năm theo WHO. "
           "Người sống một mình có thể nằm hàng giờ trước khi được phát hiện. Nhóm dùng camera nhưng chỉ giữ khung xương 17 khớp, "
           "nên mô hình không nhìn thấy khuôn mặt hay căn phòng. Khi đó phát hiện ngã là bài toán phân loại chuỗi khung xương.")
    d.slide("1.2 Bài toán và mục tiêu",
            cols(ul(["<b>Vào:</b> video từ một camera cố định trong nhà.",
                     "<b>Ra:</b> các thời điểm cảnh báo ngã.",
                     "<b>Ràng buộc:</b> trực tuyến, <b>nhân quả</b>: tại thời điểm t chỉ dùng các khung đến t.",
                     "<b>Yêu cầu:</b> recall theo sự kiện cao, ≤ 1 cảnh báo giả mỗi giờ trên val, cảnh báo trong 1–2 giây."]),
                 callout("info", "Mục tiêu", "(1) Pipeline hoàn chỉnh từ video tới cảnh báo, kèm web app.<br>"
                         "(2) Mô hình DGNN từng khung + mô-đun thời gian LSTM hoặc Transformer.<br>"
                         "(3) Đánh giá theo sự kiện, trong và ngoài miền, so với luật thủ công, TCN, ST-GCN."), "1fr 1fr"),
            "Chương 1")
    say(d, "Đầu vào là video từ một camera cố định, đầu ra là các cảnh báo ngã. Hệ thống phải chạy trực tuyến và nhân quả, "
           "tức chỉ dùng quá khứ. Yêu cầu là phát hiện được nhiều lần ngã, ít cảnh báo giả và cảnh báo nhanh. "
           "Mục tiêu của nhóm gồm ba phần: xây dựng pipeline hoàn chỉnh, cài đặt mô hình DGNN với mô-đun thời gian LSTM hoặc Transformer, "
           "và đánh giá nghiêm túc theo sự kiện, so với các mô hình tham chiếu.")

    # ------------------------------------------------------------------- chương 2
    chuong(d, 2)
    d.slide("2.1 Dữ liệu: một tập trong miền, ba ngoài miền",
            lead("Test chính trên góc d04 để mỗi lần ngã chỉ đếm một lần")
            + tbl(["Tập", "Vai trò", "Lần ngã", "Giờ ADL"],
                  [["SAFER train, val", "Huấn luyện, chọn ngưỡng", "2237, 656 đoạn", "–, 4,88"],
                   ["SAFER test d04", "<b>Test chính (cùng miền)</b>", "134", "1,14"],
                   ["SAFER tại nhà", "Ngoài miền: người, phòng mới", "45", "3,04"],
                   ["Le2i, URFD", "Ngoài miền: tác giả khác", "99, 30", "0,36, 0,09"]], "dense")
            + callout("info", "Nhãn theo ngữ cảnh", "Ngã = 1, sinh hoạt (ADL) = 0. Đoạn ngay trước và ngay sau cú ngã: bỏ qua. "
                      "Tự nằm xuống, ngồi sàn, vấp rồi đứng vững: ADL khó, mô hình phải phân biệt với ngã.")
            + src("SAFER-Activities: 8 camera trong lab, nhãn từng khung 36 lớp; Le2i, URFD: khung xương tự trích bằng YOLO26n-Pose."),
            "Chương 2")
    say(d, "Dữ liệu chính là SAFER-Activities: video quay trong lab bằng 8 camera, có nhãn từng khung, gồm ngã mô phỏng và nhiều hoạt động dễ nhầm. "
           "Test chính là góc d04 với 134 lần ngã. Để kiểm tra khả năng tổng quát, nhóm dùng ba tập ngoài miền: SAFER quay tại nhà, Le2i và URFD. "
           "Nhãn được gán theo ngữ cảnh: đoạn ngay trước và sau cú ngã được bỏ qua, còn các động tác chủ động như tự nằm xuống là mẫu khó mà mô hình phải phân biệt.")
    d.slide("2.2 Đánh giá theo sự kiện, không theo khung",
            lead("Đo đúng trải nghiệm: bao nhiêu lần ngã được báo, bao nhiêu báo nhầm mỗi giờ")
            + ul(["Lần ngã [s, e] được phát hiện nếu có cảnh báo trong <b>[s, e + 2 s]</b>; cảnh báo khác là <b>cảnh báo giả</b>.",
                  "Recall = TP / số lần ngã; FA/h = số cảnh báo giả / giờ ADL; độ trễ tính từ lúc bắt đầu ngã.",
                  "<b>PR-AUC</b> theo cửa sổ: không phụ thuộc ngưỡng, dùng để so sánh mô hình."])
            + callout("warn", "Chống rò rỉ dữ liệu", "Chia theo người; đoạn ngay trước, sau cú ngã được bỏ qua; ngưỡng chọn trên val "
                      "(recall cao nhất với FA/h ≤ 1) rồi khóa cho mọi tập test."),
            "Chương 2")
    say(d, "Video dài và chưa cắt, phần lớn thời gian là sinh hoạt bình thường, nên đo độ chính xác theo khung không có ý nghĩa: "
           "một mô hình đúng 99 phần trăm số cửa sổ vẫn có thể báo nhầm hàng chục lần mỗi giờ. Nhóm đánh giá theo sự kiện: "
           "tỉ lệ lần ngã được báo, số cảnh báo giả mỗi giờ và độ trễ. PR-AUC không phụ thuộc ngưỡng nên dùng để so mô hình. "
           "Dữ liệu chia theo người, và ngưỡng được chọn trên val rồi khóa.")

    # ------------------------------------------------------------------- chương 3
    chuong(d, 3)
    d.slide("3.1 DGNN: cả khớp và xương đều mang đặc trưng",
            lead("Khung xương là cây có hướng; mỗi khối cập nhật cạnh rồi cập nhật đỉnh")
            + cols(svg_skeleton(),
                   ul(["Cạnh (xương): <b>e′ = h<sub>e</sub>([e, v<sub>cha</sub>, v<sub>con</sub>])</b>",
                       "Đỉnh (khớp): <b>v′ = h<sub>v</sub>([v, Σ e′<sub>vào</sub>, Σ e′<sub>ra</sub>])</b>",
                       "Ma trận vào/ra cố định + phần <b>học được B</b>.",
                       "Khác GCN: độ dài, hướng xương được biểu diễn trực tiếp."])
                   + src("Shi và cộng sự, CVPR 2019; hướng DGNN + LSTM cho phát hiện ngã: Cho và cộng sự, RO-MAN 2025."), "400px 1fr"),
            "Chương 3")
    say(d, "(Đạt) Em xin trình bày cơ sở lý thuyết. Mạng nơ-ron đồ thị có hướng, DGNN, biểu diễn khung xương thành một cây: "
           "mỗi xương là một cạnh đi từ khớp cha tới khớp con. Khác với GCN, cả khớp và xương đều mang đặc trưng. "
           "Mỗi khối cập nhật xương từ hai khớp đầu mút, rồi cập nhật khớp từ các xương đi vào và đi ra.")
    d.slide("3.2 Mô hình chuỗi: LSTM và Transformer",
            lead("Mô-đun thời gian đọc 30 vector khung, dự đoán ở bước cuối")
            + tbl(["", "LSTM", "Transformer (mặt nạ nhân quả)"],
                  [["Thông tin cách Δ bước", "Δ lần cập nhật tuần tự", "1 phép attention"],
                   ["Thiên kiến quy nạp", "thứ tự, tính gần", "yếu (nhờ mã hóa vị trí)"],
                   ["Diễn giải", "khó", "xem được trọng số attention"]], "dense")
            + callout("info", "Attention nhân quả", "softmax(QKᵀ/√d<sub>k</sub> + M)V với M<sub>ij</sub> = −∞ khi j > i: "
                      "bước i chỉ nhìn các bước ≤ i, nên chạy trực tuyến được.")
            + src("Mô hình tham chiếu: luật thủ công (hông hạ nhanh và thân nghiêng), TCN nhân quả, ST-GCN nhân quả."),
            "Chương 3")
    say(d, "Sau DGNN, mỗi khung thành một vector; mô-đun thời gian đọc chuỗi 30 vector. LSTM truyền thông tin tuần tự qua trạng thái ẩn, "
           "còn Transformer cho mỗi bước nhìn trực tiếp các bước trước nó. Mặt nạ nhân quả bảo đảm không nhìn tương lai. "
           "Với cửa sổ chỉ 30 khung, chưa rõ cách nào tốt hơn, nên nhóm thử cả hai. Ngoài ra nhóm so với luật thủ công, TCN và ST-GCN.")

    # ------------------------------------------------------------------- chương 4
    chuong(d, 4)
    d.slide("4.1 Pipeline nhân quả từ video tới cảnh báo", lead("Cùng một bộ hàm cho đánh giá offline và chạy trực tuyến")
            + svg_pipeline()
            + callout("good", "Nhân quả ở mọi bước", "Đồng bộ tần số không nội suy; điền khớp thiếu bằng quá khứ; vận tốc sai phân lùi. "
                      "Kiểm thử tự động: thay dữ liệu tương lai bằng nhiễu, dự đoán quá khứ không đổi."),
            "Chương 4")
    say(d, "Pipeline: YOLO-Pose lấy 17 khớp, đưa về 15 khung mỗi giây, điền khớp thiếu bằng giá trị quá khứ và tính đặc trưng. "
           "Cứ 0,2 giây mô hình xem 2 giây gần nhất và cho xác suất ngã. Cảnh báo chỉ phát khi 3 trong 5 lần cập nhật vượt ngưỡng, "
           "kèm thời gian khóa 10 giây. Mọi bước đều nhân quả và có kiểm thử tự động.")
    d.slide("4.2 Kiến trúc và huấn luyện",
            lead(f"DGNN từng khung + LSTM hoặc Transformer: {m('lstm-params')} và {m('tf-params')} tham số")
            + svg_arch()
            + kpis([("10 : 1", "cửa sổ ADL : ngã mỗi epoch"), ("BCE", "có trọng số lớp ngã; AdamW, lr 10⁻³"),
                    ("~30", "epoch, dừng sớm theo PR-AUC val")])
            + src(f"Tăng cường: lật ngang, nhiễu tọa độ, xóa 5% khớp (không xoay). RTX 3060, ~{J['named'].get('EpochSec', '?')} giây/epoch."),
            "Chương 4")
    say(d, "DGNN ba khối xử lý từng khung độc lập; vector khung được ghép với đặc trưng toàn thân rồi đưa vào LSTM hoặc Transformer hai lớp. "
           "Hai biến thể có số tham số gần bằng nhau. Cửa sổ ngã chỉ khoảng 2 phần trăm dữ liệu, nên mỗi epoch lấy 10 cửa sổ sinh hoạt "
           "cho một cửa sổ ngã và tăng trọng số lớp ngã trong hàm mất mát.")
    d.slide("4.3 Web app chạy thời gian thực",
            lead("Khung xương, xác suất ngã theo thời gian, cảnh báo và nhãn thật")
            + img("webapp.png", 860, folder="../img")
            + src(f"Nút thắt là ước lượng tư thế: ~{m('pose-cpu-ms')} ms/khung trên CPU ({m('pose-gpu-ms')} ms trên GPU); "
                  "mô hình ngã chỉ 1–2 ms mỗi cửa sổ."),
            "Chương 4")
    say(d, f"Web app chạy toàn bộ pipeline trên video có nhãn, video tải lên hoặc camera. Ước lượng tư thế mất khoảng {m('pose-cpu-ms')} mili-giây mỗi khung trên CPU, "
           "còn mô hình ngã chỉ một đến hai mili-giây, nên hệ thống chạy được thời gian thực ngay trên CPU.")

    ket_qua(d)
    ket_luan(d)
    return d


# ----------------------------------------------------------------------------------------------- kết quả
def ket_qua(d):
    chuong(d, 5)
    d.slide("5.1 So sánh các mô hình theo PR-AUC",
            lead("Trong miền ~0,97 với mọi mô hình học sâu; ngoài miền giảm mạnh")
            + img("prauc_tap.png", 1040, folder="../img")
            + src(f"Vạch: trung bình; chấm: từng seed (DGNN: {m('n-seeds')} seed, TCN và ST-GCN: 3 seed). Cùng dữ liệu, cùng giao thức."),
            "Chương 5")
    say(d, f"(Nhẫn) Em xin trình bày kết quả. Hình này so PR-AUC của năm mô hình trên các tập. Luật thủ công kém xa, PR-AUC trên d04 chỉ {m('rule-d04-prauc-m')}. "
           f"Trong miền, bốn mô hình học sâu gần như ngang nhau, quanh 0,97. Ngoài miền, mọi mô hình đều giảm mạnh, "
           f"tại nhà chỉ còn khoảng 0,53 đến 0,6, và không mô hình nào tốt nhất ở mọi tập.")
    rows = []
    for k, name in (("rule", "Luật thủ công"), ("tcn", "TCN"), ("gcn", "ST-GCN"), ("lstm", "DGNN + LSTM"), ("tf", "DGNN + Transformer")):
        rows.append([name, m(f"{k}-d04-recall-m"), m(f"{k}-d04-fa-m"), m(f"{k}-d04-lat-m") + " s",
                     m(f"{k}-home-recall-m"), m(f"{k}-home-fah-m")])
    d.slide("5.2 Kết quả theo sự kiện ở ngưỡng khóa",
            lead("Học sâu phát hiện 89–90% lần ngã trong miền, trễ dưới 0,5 giây")
            + tbl(["Mô hình", "Recall d04", "FA d04", "Trễ d04", "Recall nhà", "FA/h nhà"], rows, "dense")
            + callout("warn", "Ngoài miền", f"Tại nhà recall chỉ còn ~0,5 và {m('gcn-home-fah-m')}–{m('lstm-home-fah-m')} cảnh báo giả mỗi giờ: "
                      "ngưỡng chọn trong miền không giữ được khi đổi môi trường.")
            + src("d04: 134 lần ngã, 1,14 giờ ADL; tại nhà: 45 lần ngã, 3,04 giờ ADL. Trung bình qua seed, ngưỡng chọn trên val rồi khóa."),
            "Chương 5")
    say(d, f"Ở ngưỡng chọn trên val, các mô hình học sâu phát hiện khoảng 89 đến 90 phần trăm số lần ngã trên d04, với độ trễ dưới nửa giây, "
           f"và vài cảnh báo giả trong 1,14 giờ. Luật thủ công chỉ phát hiện {m('rule-d04-recall-m')}. Tại nhà, recall chỉ còn khoảng 0,5 "
           f"và số cảnh báo giả tăng lên {m('gcn-home-fah-m')} đến {m('lstm-home-fah-m')} mỗi giờ: ngưỡng chọn trong miền không giữ được khi đổi môi trường.")
    d.slide("5.3 Đánh đổi phát hiện và cảnh báo giả",
            lead("Cùng mức cảnh báo giả: trong miền 88–92%, tại nhà chỉ 42–47%")
            + img("recall_fa.png", 1080, folder="../img")
            + src(f"Recall tốt nhất khi giới hạn cảnh báo giả. d04 ≈ 3 FA: TCN {m0('match-tcn-d04')}, LSTM {m0('match-lstm-d04')}, "
                  f"Transformer {m0('match-tf-d04')}; tại nhà ≤ 10/h: {m0('match-tcn-home')}, {m0('match-lstm-home')}, {m0('match-tf-home')}. "
                  "Chấm tròn: ngưỡng khóa."),
            "Chương 5")
    say(d, "Hình này so các mô hình ở cùng số cảnh báo giả, để loại ảnh hưởng của việc chọn ngưỡng. Trong miền, khi chấp nhận khoảng 3 cảnh báo giả, "
           "các mô hình phát hiện 88 đến 92 phần trăm số lần ngã. Tại nhà, ngay cả khi chấp nhận 10 cảnh báo giả mỗi giờ, recall cũng dưới một nửa. "
           "Xác suất của các mô hình rất tự tin nên ngưỡng phải đặt sát 1; hiệu chỉnh xác suất là một hướng cải thiện.")
    d.slide("5.4 LSTM và Transformer cho kết quả tương đương",
            lead("Đổi mô-đun thời gian ảnh hưởng ít hơn nhiều so với đổi môi trường")
            + tbl(["Chỉ số", "DGNN + LSTM", "DGNN + Transformer"],
                  [["PR-AUC d04", m("lstm-d04-prauc"), m("tf-d04-prauc")],
                   ["Recall d04 (≈ 3 FA)", m("match-lstm-d04"), m("match-tf-d04")],
                   ["PR-AUC tại nhà", m("lstm-home-prauc"), m("tf-home-prauc")],
                   ["FA/h tại nhà", m("lstm-home-fah-m"), m("tf-home-fah-m")]], "dense")
            + callout("warn", "Chưa đủ bằng chứng Transformer tốt hơn", "Chênh lệch nhỏ hơn dao động giữa các seed và đảo chiều trên URFD. "
                      f"Với 3 seed đầu, recall d04 tưởng chênh rõ ({m('s3-tf-d04-recall')} so với {m('s3-lstm-d04-recall')}) nhưng biến mất khi thêm seed."),
            "Chương 5")
    say(d, f"So riêng hai mô-đun thời gian, mỗi mô hình {m('n-seeds')} seed. Trong miền, PR-AUC và recall ở cùng mức cảnh báo giả gần như trùng nhau. "
           "Tại nhà, Transformer nhỉnh hơn và ít cảnh báo giả hơn, nhưng chênh lệch nhỏ hơn dao động giữa các seed và đảo chiều trên URFD. "
           "Khi mới có ba seed, nhóm từng thấy một chênh lệch recall tưởng rõ ràng, nhưng nó biến mất khi thêm seed, "
           "nên kết luận là chưa có bằng chứng Transformer tốt hơn LSTM.")
    d.slide("5.5 Transformer so với tư thế trước khi ngã",
            lead(f"Khi ngã, attention dồn về khung cũ: nhìn lùi {m('att-back-fall-l2')} s so với {m('att-back-adl-l2')} s ở ADL")
            + img("attention_e7.png", 1080, folder="../img")
            + src("Trọng số attention của bước cuối, trung bình các head và seed, test d04. Phải: khoảng nhìn lùi tăng dần khi cú ngã diễn ra."),
            "Chương 5")
    say(d, "Ưu điểm của Transformer là dễ diễn giải. Với cửa sổ sinh hoạt bình thường, bước cuối hơi nghiêng về các khung gần hiện tại. "
           "Với cửa sổ ngã, nó chú ý về các khung cũ hơn, tức tư thế đứng trước khi ngã. Mô hình học cách so tư thế hiện tại với tư thế trước đó, "
           "đúng với bản chất cú ngã là sự thay đổi nhanh từ đứng sang nằm.")
    d.slide("5.6 Ví dụ: báo đúng mọi lần ngã trong 1 giây",
            lead("Đỉnh xác suất lẻ bị luật 3-trong-5 chặn lại")
            + img("timeline_e7.png", 1080, folder="../img")
            + src("60 giây của một video test góc d04, seed 0; xanh ngọc: đoạn ngã, xám: vùng bỏ qua, tam giác: cảnh báo."), "Chương 5")
    say(d, "Ví dụ 60 giây của một video test. Cả hai mô hình báo đúng mọi lần ngã trong vòng chưa tới một giây. "
           "Một số đỉnh xác suất ngắn xuất hiện nhưng không đủ 3 trong 5 lần cập nhật vượt ngưỡng nên không thành cảnh báo.")
    d.slide("5.7 Báo nhầm ngoài miền chủ yếu do ngồi xuống",
            lead("Động tác có hông hạ nhanh là nguồn cảnh báo giả chính")
            + img("fa_hoat_dong.png", 1040, folder="../img")
            + src("Tập quay tại nhà (5 người, 3,04 giờ ADL); hoạt động tại thời điểm cảnh báo giả, trung bình mỗi seed."),
            "Chương 5")
    say(d, f"Phân tích lỗi trên tập tại nhà: nguồn cảnh báo giả lớn nhất là ngồi phịch xuống ghế hoặc sofa, khoảng {m('fatype-tf-sitdown')} đến "
           f"{m('fatype-lstm-sitdown')} lần mỗi seed, sau đó là đi lại. Đây là các động tác có hông hạ nhanh, rất giống pha đầu của cú ngã. "
           "Nhà thật có nhiều loại ghế và sofa hơn trong lab, nên đây là điểm cần bổ sung dữ liệu.")


def ket_luan(d):
    chuong(d, 6)
    d.slide("6.1 Kết luận", lead("Hệ thống hoạt động tốt trong miền; khoảng cách miền là thách thức chính")
            + ul([f"Trong miền: PR-AUC ~0,97, phát hiện 89–90% lần ngã, trễ dưới 0,5 s; chạy thời gian thực trên CPU.",
                  f"Học sâu vượt xa luật thủ công (PR-AUC {m('rule-d04-prauc-m')}); các kiến trúc học sâu khác nhau không nhiều, TCN đơn giản và nhanh nhất.",
                  "DGNN + LSTM và DGNN + Transformer tương đương; Transformer dễ diễn giải hơn.",
                  "Ngoài miền PR-AUC còn ~0,6; cảnh báo giả chủ yếu do ngồi phịch xuống ghế."]),
            "Chương 6")
    say(d, "Kết luận. Thứ nhất, hệ thống phát hiện ngã từ khung xương 2D hoạt động tốt trong miền và chạy được thời gian thực. "
           "Thứ hai, học sâu vượt xa luật thủ công, còn các kiến trúc học sâu khác nhau không nhiều. "
           "Thứ ba, LSTM và Transformer cho kết quả tương đương, Transformer dễ diễn giải hơn. "
           "Thứ tư, thách thức lớn nhất là khoảng cách miền khi chuyển sang môi trường gia đình.")
    d.slide("6.2 Hạn chế và hướng phát triển", cols(
        "<div><p><b>Hạn chế</b></p>" + ul(["Ngã mô phỏng, người trưởng thành.", "Xác suất quá tự tin, val nhỏ: ngưỡng dao động.",
                                         "Ít seed; siêu tham số không tinh chỉnh riêng.", "Mất pose khi người nằm ngang, bị che."]) + "</div>",
        "<div><p><b>Hướng phát triển</b></p>" + ul(["Thêm dữ liệu tại nhà, tăng cường góc nhìn, thêm ADL khó.",
                                                  "Hiệu chỉnh xác suất, chọn ngưỡng bền hơn.", "Cảnh báo phụ khi mất dấu người sau pha hạ nhanh.",
                                                  "Thử nghiệm với webcam và người thật."]) + "</div>"), "Chương 6")
    say(d, "Hạn chế: dữ liệu là ngã mô phỏng; xác suất quá tự tin và tập val nhỏ khiến ngưỡng dao động; số seed còn ít; và có thể mất pose lúc ngã. "
           "Hướng phát triển: bổ sung dữ liệu tại nhà và các động tác dễ nhầm, hiệu chỉnh xác suất, xử lý mất pose và thử nghiệm với người thật.")
    refs = ["L. Shi et al. Skeleton-Based Action Recognition with Directed Graph Neural Networks. CVPR 2019.",
            "Y. Cho et al. Anticipatory Fall Detection in Humans with Hybrid DGNN and LSTM. RO-MAN 2025, arXiv:2509.05337.",
            "D. Lamsal et al. SAFER-Activities: A Dataset for Smart Assessment of Fall Events and Routine Activities. ECCV 2026.",
            "A. Vaswani et al. Attention Is All You Need. NeurIPS 2017.",
            "S. Hochreiter, J. Schmidhuber. Long Short-Term Memory. Neural Computation 1997.",
            "S. Yan, Y. Xiong, D. Lin. ST-GCN for Skeleton-Based Action Recognition. AAAI 2018.",
            "S. Bai, J. Z. Kolter, V. Koltun. Generic Convolutional and Recurrent Networks for Sequence Modeling. 2018.",
            "B. Kwolek, M. Kepski. Human Fall Detection on Embedded Platform (URFD). CMPB 2014.",
            "I. Charfi et al. Optimized Spatio-Temporal Descriptors for Real-Time Fall Detection (Le2i). JEI 2013.",
            "D. Maji et al. YOLO-Pose. CVPRW 2022; Ultralytics YOLO, docs.ultralytics.com."]
    li = "".join(f'<li><span class="rn">[{i + 1}]</span> {r}</li>' for i, r in enumerate(refs))
    d.items.append(("slide", "Tài liệu tham khảo", f'<div class="mdeck-slide th0" data-smax="1"><h2>Tài liệu tham khảo</h2><ul class="reflist">{li}</ul></div>'))
    say(d, "Tài liệu tham khảo chính; danh sách đầy đủ trong báo cáo.")
    d.end("Phát hiện té ngã từ chuỗi khung xương 2D", "Nhóm xin cảm ơn thầy đã lắng nghe. Hỏi đáp.")
    say(d, "Nhóm em xin cảm ơn thầy đã lắng nghe, và mong nhận được câu hỏi.")


def write_script(d: Deck, path: Path):
    n = len(d.items)
    a, b = CH_START[3], CH_START[5]
    lines = ["# Kịch bản bảo vệ BTL IT4653: Phát hiện té ngã từ chuỗi khung xương 2D", "",
             f"*Bộ slide {n} trang (`Slide_bao_ve.pdf`, `Slide_bao_ve.pptx`: lời nói nằm ở phần ghi chú), khoảng 15 phút. "
             "Mọi con số đọc từ `report/nguon/hinh/out/so_lieu.json` (sinh tự động từ `runs/`). Phân công người nói dưới đây là "
             "**đề xuất theo chương**; nhóm chỉnh lại theo phần mỗi người thực sự làm.*", "",
             "| Người nói | Phần phụ trách | Slide |", "|---|---|---|",
             f"| **Nguyễn Mai Huy** | Mở đầu; chương 1 Giới thiệu; chương 2 Phân tích bài toán | 1 đến {a - 1} |",
             f"| **Đoàn Xuân Công Đạt** | Chương 3 Cơ sở lý thuyết; chương 4 Thiết kế và cài đặt | {a} đến {b - 1} |",
             f"| **Nguyễn Đức Nhẫn** | Chương 5 Kết quả; chương 6 Kết luận; tài liệu tham khảo; kết thúc | {b} đến {n} |", "",
             "**Câu hỏi dự kiến** (gợi ý trả lời có trong báo cáo):", "",
             "- Vì sao không dùng accuracy? Video dài, ngã hiếm; mô hình đúng 99% số cửa sổ vẫn báo nhầm hàng chục lần mỗi giờ (mục 2.1, 2.4).",
             "- Vì sao chia theo người và test trên một góc camera? Tránh rò rỉ dáng người; 8 góc quay một lần ngã không độc lập (mục 2.3).",
             "- Làm sao biết mô hình không nhìn tương lai? Kiểm thử thay dữ liệu sau thời điểm t bằng nhiễu, dự đoán tại mọi thời điểm ≤ t không đổi (mục 4.3).",
             "- Vì sao cảnh báo giả trên test cao hơn mục tiêu 1/giờ? Xác suất quá tự tin, ngưỡng phải sát 1, val chỉ 5 người (mục 5.3).",
             "- Vì sao Transformer không tốt hơn LSTM? Cú ngã ngắn, nằm gọn trong cửa sổ 2 giây; DGNN đã trích phần lớn thông tin; dữ liệu chưa lớn (mục 5.7).",
             "- TCN tốt ngang, vậy dùng DGNN làm gì? Nhóm theo hướng bài DGNN + LSTM gốc; kết quả cho thấy với dữ liệu này cấu trúc đồ thị chưa đem lại lợi thế rõ, TCN là lựa chọn thực dụng (mục 5.2, 5.7).",
             "- Làm sao giảm cảnh báo giả ở nhà? Bổ sung dữ liệu tại nhà và ADL khó (ngồi phịch xuống ghế), tăng cường góc nhìn, hiệu chỉnh xác suất (mục 5.7, 6.3).", "",
             "---", ""]
    for i, t in NOTES:
        lines.append(f"**[{i}]** {t}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    print("kịch bản ->", path)


if __name__ == "__main__":
    deck = build()
    out = HERE / "out" / "deck.html"
    deck.build(out)
    write_script(deck, ROOT / "report" / "Kich_ban_bao_ve.md")

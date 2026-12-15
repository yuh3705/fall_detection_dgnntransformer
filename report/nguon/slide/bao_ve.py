# -*- coding: utf-8 -*-
"""Dựng slide bảo vệ BTL IT4653 (HTML 1280x720 theme HUST) từ số liệu sinh tự động.

    python report/nguon/hinh/ve_hinh.py                  # số liệu + hình (chạy trước)
    python report/nguon/slide/bao_ve.py                  # -> report/nguon/slide/out/deck.html
    cd report/nguon/slide && python fit_up.py out/deck.html && python check_deck.py out/deck.html
    python render.py out/deck.html out/png ../../Slide_bao_ve.pdf
    python xuat_pptx.py out/deck.html ../../Slide_bao_ve.pptx ../../Kich_ban_bao_ve.md

Bộ công cụ deck_kit / theme HUST / render / fit_up / check_deck / xuat_pptx lấy từ bộ nộp của nhóm Đề tài 9 (IT4653),
chỉ đổi đường dẫn Chrome.
"""
import json
import re
import shutil
from pathlib import Path

from deck_kit import GRAY, GREEN, NAVY, ORANGE, RED, Deck, arrow, box, callout, cols, img, src, svg, tbl, txt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
J = json.loads((ROOT / "report/nguon/hinh/out/so_lieu.json").read_text(encoding="utf-8"))
M = J["macros"]

TV = {"huy": "Nguyễn Mai Huy", "dat": "Đoàn Xuân Công Đạt (20235030)", "nhan": "Nguyễn Đức Nhẫn"}
CHUONG = {1: "Giới thiệu đề tài", 2: "Phân tích bài toán", 3: "Cơ sở lý thuyết và thuật toán",
          4: "Thiết kế và cài đặt hệ thống", 5: "Kết quả, đánh giá", 6: "Kết luận và hướng phát triển"}
NGUOI = {1: "huy", 2: "huy", 3: "dat", 4: "dat", 5: "nhan", 6: "nhan"}  # đề xuất, nhóm chỉnh lại


def m(key: str) -> str:
    """Macro số liệu (định dạng LaTeX) -> HTML."""
    v = M.get(key, "??" + key)
    return (v.replace(r"$\pm$", "±").replace(r"\%", "%").replace("$", "").replace(r"\to", "→"))


def lead(text: str) -> str:
    return f'<p class="lead">{text}</p>'


def kpis(items, ncol=None):
    ncol = ncol or len(items)
    return (f'<div class="kpis" style="grid-template-columns:repeat({ncol},1fr)">'
            + "".join(f'<div class="kpi"><b>{a}</b><span>{b}</span></div>' for a, b in items) + "</div>")


CH_START: dict[int, int] = {}  # chương -> số thứ tự slide mở chương (1-based)


def divider(d: Deck, k: int, subs):
    CH_START[k] = len(d.items) + 1
    li = "".join(f"<li>{s}</li>" for s in subs)
    d.items.append(("divider", CHUONG[k], f'<div class="mdeck-slide divider"><div class="dv"><div class="kicker">Chương {k}</div>'
                                         f'<h2>{CHUONG[k]}</h2><ul>{li}</ul><p class="who">Trình bày: {TV[NGUOI[k]]}</p></div></div>'))


NOTES: list[tuple[int, str]] = []  # (số slide, lời nói) -> kịch bản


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
        (690, 180, 260, 100, ["DGNN + LSTM", "hoặc Transformer"]),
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
    inner += txt(655, 215, "p(ngã)", fs=22, color=RED, bold=True)
    return svg(w, h, inner)


def svg_arch():
    w, h = 1160, 330
    inner = ""
    inner += box(10, 20, 220, 80, ["joints", "(B, 30, 17, 3)"], fs=24)
    inner += box(280, 10, 330, 100, ["DGNN từng khung", "3 khối 16→32→64", "cạnh rồi đỉnh, A + B"], fs=23)
    inner += box(660, 20, 230, 80, ["[TB đỉnh, TB cạnh]", "128 / khung"], fs=23)
    inner += box(940, 20, 210, 80, ["⊕ glob (6)", "Linear → d = 64"], fs=23)
    inner += box(150, 190, 380, 110, ["LSTM", "2 lớp, ẩn 64, một chiều", "66.560 tham số"], fill="#e3eefb", stroke="#2a78d6", fs=24)
    inner += box(600, 190, 420, 110, ["Transformer encoder", "2 lớp, 4 head, mặt nạ nhân quả", "68.992 tham số"],
                 fill="#fdeee6", stroke="#eb6834", fs=24)
    inner += txt(565, 250, "hoặc", fs=24, color=RED, bold=True)
    for x1, y1, x2, y2 in ((230, 60, 278, 60), (610, 60, 658, 60), (890, 60, 938, 60)):
        inner += arrow(x1, y1, x2, y2, color=GRAY, w=3)
    inner += arrow(1045, 100, 900, 186, color=GRAY, w=3) + arrow(1000, 100, 420, 186, color=GRAY, w=3)
    inner += txt(1090, 270, "token cuối", fs=21, color=GRAY) + txt(1090, 298, "→ logit", fs=21, color=GRAY)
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
    d = Deck("Phát hiện té ngã từ khung xương 2D: DGNN + Transformer và DGNN + LSTM",
             authors=[TV["huy"], TV["dat"], TV["nhan"]],
             course="Học sâu và ứng dụng (IT4653), GVHD: PGS.TS. Phạm Văn Hải", minutes=20)
    d.cover("Phát hiện té ngã từ chuỗi khung xương 2D",
            "So sánh mô-đun thời gian Transformer và LSTM trên mạng nơ-ron đồ thị có hướng (DGNN)",
            kicker="Bảo vệ bài tập lớn IT4653")
    say(d, f"(Huy) Em chào thầy. Nhóm em gồm ba thành viên: Nguyễn Mai Huy, Đoàn Xuân Công Đạt và Nguyễn Đức Nhẫn. "
           "Đề tài của nhóm là phát hiện té ngã từ chuỗi khung xương 2D, trọng tâm là so sánh hai cách mô hình hóa thời gian: "
           "Transformer và LSTM, trên cùng một mạng nơ-ron đồ thị có hướng.")

    agenda = "".join(f'<li><b>{k}.</b> {v}<div class="sub">{s}</div></li>' for k, v, s in (
        (1, CHUONG[1], "Bối cảnh · bài toán · câu hỏi nghiên cứu và tiêu chí chốt trước"),
        (2, CHUONG[2], "Dữ liệu SAFER, Le2i, URFD · nhãn và chia theo người · đánh giá theo sự kiện"),
        (3, CHUONG[3], "DGNN trên đồ thị xương có hướng · LSTM · Transformer nhân quả"),
        (4, CHUONG[4], "Pipeline nhân quả · kiến trúc · huấn luyện · web app"),
        (5, CHUONG[5], "Kết quả E7 · bootstrap theo người · so với TCN, ST-GCN · attention"),
        (6, CHUONG[6], "Kết luận · hạn chế · hướng phát triển")))
    d.slide("Nội dung trình bày", '<style>.agenda.cmp>li{font-size:25px;margin:0 0 7px;padding:4px 14px}'
            '.agenda.cmp .sub{font-size:21px}</style>' + f'<ol class="agenda cmp">{agenda}</ol>', "Nội dung")
    say(d, "Bài trình bày đi đúng sáu chương của báo cáo.")

    # tổng quan (một slide trả lời cả bài) – nội dung lấy từ kết quả
    d.slide("Tổng quan: câu hỏi và câu trả lời", tong_quan(), "Tổng quan")
    say(d, tong_quan_loi())

    # ------------------------------------------------------------------- chương 1
    divider(d, 1, ["1.1 Bối cảnh và động lực", "1.2 Bài toán và câu hỏi nghiên cứu"])
    say(d, "(Huy) Chương 1: giới thiệu đề tài.")
    d.slide("1.1 Bối cảnh và động lực",
            lead("Phát hiện ngã sớm giảm thời gian nằm chờ; khung xương giữ riêng tư")
            + kpis([("684 nghìn", "ca tử vong do ngã mỗi năm (WHO 2021)"), ("17 × 3", "giá trị mỗi khung: khớp COCO (x, y, tin cậy)"),
                    ("2 giây", "cửa sổ quá khứ, cập nhật mỗi 0,2 s")])
            + "<ul><li>Cảm biến đeo cần người dùng nhớ đeo, nhớ sạc; camera thì không.</li>"
              "<li>Chỉ dùng <b>khung xương</b>: mô hình không thấy mặt, phòng; ít phụ thuộc trang phục, ánh sáng.</li>"
              "<li>Bài toán trở thành phân loại chuỗi thời gian có cấu trúc đồ thị: GNN cho không gian, mô hình chuỗi cho thời gian.</li></ul>",
            "Chương 1")
    say(d, "Té ngã là nguyên nhân hàng đầu gây tử vong do tai nạn ở người cao tuổi, khoảng 684 nghìn ca mỗi năm theo WHO. "
           "Nhóm dùng camera nhưng chỉ giữ khung xương 17 khớp, nên mô hình không nhìn thấy khuôn mặt hay căn phòng.")
    d.slide("1.2 Bài toán và câu hỏi nghiên cứu",
            lead("Giữ nguyên DGNN, chỉ thay LSTM bằng Transformer: có tốt hơn không")
            + cols("<ul><li><b>Vào:</b> video RGB, một camera cố định.</li><li><b>Ra:</b> cảnh báo ngã rời rạc, chạy "
                   "<b>trực tuyến, nhân quả</b>.</li><li><b>Đo:</b> recall sự kiện, cảnh báo giả/giờ, độ trễ, PR-AUC.</li></ul>",
                   callout("info", "Tiêu chí chốt trước khi train", "(T1) d04: recall giảm ≤ 0,01 và PR-AUC không giảm; "
                           "(T2) tại nhà: PR-AUC +0,02 hoặc recall +0,03 mà FA/h không tăng. Chênh < độ lệch chuẩn seed = "
                           "không kết luận được."), "1fr 1fr"),
            "Chương 1")
    say(d, "Đầu vào là video từ một camera cố định, đầu ra là cảnh báo ngã chạy trực tuyến, chỉ dùng quá khứ. "
           "Câu hỏi chính: giữ nguyên bộ trích đặc trưng DGNN, thay LSTM bằng Transformer thì có tốt hơn không. "
           "Để tránh diễn giải theo kết quả, tiêu chí thành công được ghi ra trước khi train.")

    # ------------------------------------------------------------------- chương 2
    divider(d, 2, ["2.1 Dữ liệu", "2.2 Nhãn và chia dữ liệu", "2.3 Đánh giá theo sự kiện"])
    say(d, "Chương 2: phân tích bài toán.")
    d.slide("2.1 Dữ liệu: một tập trong miền, ba ngoài miền",
            lead("Test chính trên góc d04 để mỗi lần ngã chỉ đếm một lần")
            + tbl(["Tập", "Vai trò", "Video", "Lần ngã", "Giờ ADL"],
                  [["SAFER train / val", "Huấn luyện / chọn ngưỡng", "315 / 56", "2237 / 656 đoạn", "– / 4,88"],
                   ["SAFER test d04", "<b>Test chính</b>", "12", "134", "1,14"],
                   ["SAFER tại nhà", "Ngoài miền (người, phòng mới)", "30", "45 lần (270 đoạn)", "3,04"],
                   ["Le2i / URFD", "Ngoài miền (nhóm tác giả khác)", "130 / 70", "99 / 30", "0,36 / 0,09"]], "dense")
            + src("SAFER-Activities (ECCV 2026): 8 camera lab, nhãn theo khung 36 lớp; Le2i, URFD: pose tự trích bằng YOLO26n-Pose."),
            "Chương 2")
    say(d, "Dữ liệu chính là SAFER-Activities: 467 video lab quay bằng 8 camera, nhãn theo từng khung. "
           "Test chính là góc d04 với 134 lần ngã và 1,14 giờ sinh hoạt bình thường. Ba tập ngoài miền: SAFER quay tại nhà, Le2i và URFD.")
    d.slide("2.2 Nhãn theo ngữ cảnh, chia theo người",
            lead("Mọi góc của một người cùng một tập; ngưỡng khóa trên val")
            + tbl(["Nhãn gốc", "Điều kiện", "Nhóm"],
                  [["fall", "–", "<b>Ngã</b>"], ["unstable", "ngay trước fall / không dẫn tới ngã", "Bỏ qua / ADL"],
                   ["nằm, ngồi sàn, cúi", "ngay sau fall / chủ động", "Bỏ qua / ADL"], ["không nhãn, quay hỏng", "–", "Bỏ qua"]], "dense")
            + callout("warn", "Chống rò rỉ", "Chia theo người trước khi cắt cửa sổ; train mọi góc; chọn ngưỡng trên val mọi góc "
                      "(4,88 giờ ADL) rồi khóa cho mọi tập test."),
            "Chương 2")
    say(d, "Nhãn được gán theo ngữ cảnh: ví dụ nằm sàn ngay sau ngã là vùng bỏ qua, còn chủ động nằm xuống là ADL khó. "
           "Dữ liệu chia theo người, và ngưỡng được chọn trên val rồi khóa.")
    d.slide("2.3 Đánh giá theo sự kiện, không theo khung",
            lead("Đo đúng trải nghiệm: bao nhiêu lần ngã được báo, bao nhiêu báo nhầm mỗi giờ")
            + "<ul><li>Lần ngã [s, e] được phát hiện nếu có cảnh báo trong <b>[s, e + 2 s]</b>; cảnh báo khác ngoài vùng bỏ qua là "
              "<b>cảnh báo giả</b>.</li><li>Recall = TP / số lần ngã; FA/h = số FA / giờ ADL; độ trễ = t<sub>cảnh báo</sub> − s.</li>"
              "<li><b>PR-AUC cửa sổ</b> không phụ thuộc ngưỡng: thước đo ổn định nhất để so hai mô-đun thời gian.</li>"
              "<li>Ngưỡng: recall cao nhất với FA/h ≤ 1 trên val; không đạt thì lấy F1 cao nhất.</li></ul>",
            "Chương 2")
    say(d, "Video dài, chưa cắt, nên nhóm đánh giá theo sự kiện. Một mô hình đúng 99 phần trăm theo khung vẫn có thể báo nhầm hàng chục lần mỗi giờ. "
           "PR-AUC cửa sổ không phụ thuộc ngưỡng nên là thước đo chính để so hai biến thể.")

    # ------------------------------------------------------------------- chương 3
    divider(d, 3, ["3.1 DGNN trên đồ thị xương có hướng", "3.2 LSTM và Transformer nhân quả"])
    say(d, "(Đạt) Em xin trình bày chương 3: cơ sở lý thuyết.")
    d.slide("3.1 DGNN: cả khớp và xương đều mang đặc trưng",
            lead("Cạnh có hướng cha → con; cập nhật cạnh rồi cập nhật đỉnh")
            + cols(svg_skeleton(),
                   "<ul><li>Cạnh (xương): <b>e′ = h<sub>e</sub>([e, v<sub>cha</sub>, v<sub>con</sub>])</b></li>"
                   "<li>Đỉnh (khớp): <b>v′ = h<sub>v</sub>([v, Σ e′<sub>vào</sub>, TB e′<sub>ra</sub>])</b></li>"
                   "<li>Ma trận vào/ra cố định + phần <b>học được B</b> (khởi tạo 0).</li>"
                   "<li>Đặc trưng cạnh ban đầu: vector xương và độ tin cậy nhỏ hơn của hai đầu.</li></ul>"
                   + src("Shi và cộng sự, CVPR 2019; ý tưởng DGNN + LSTM: Cho và cộng sự, RO-MAN 2025."), "400px 1fr"),
            "Chương 3")
    say(d, "DGNN biểu diễn khung xương thành đồ thị có hướng: mỗi xương là một cạnh từ khớp cha tới khớp con. "
           "Khác GCN, cả khớp và xương đều mang đặc trưng; mỗi khối cập nhật xương từ hai khớp đầu mút, rồi cập nhật khớp từ các xương vào và ra.")
    d.slide("3.2 LSTM và Transformer nhân quả",
            lead("Transformer nhìn thẳng mọi bước quá khứ; LSTM truyền tuần tự")
            + tbl(["", "LSTM", "Transformer (mặt nạ nhân quả)"],
                  [["Thông tin cách Δ bước", "Δ lần cập nhật tuần tự", "1 phép attention"],
                   ["Song song theo thời gian", "không", "có"],
                   ["Thiên kiến quy nạp", "thứ tự, tính gần", "yếu (nhờ mã hóa vị trí)"],
                   ["Diễn giải", "khó", "xem được trọng số attention"]], "dense")
            + callout("info", "Attention nhân quả", "softmax(QKᵀ/√d<sub>k</sub> + M)V với M<sub>ij</sub> = −∞ khi j > i: "
                      "bước i chỉ nhìn bước ≤ i, nên chạy trực tuyến được."),
            "Chương 3")
    say(d, "LSTM truyền thông tin tuần tự qua trạng thái ẩn; Transformer cho mỗi bước nhìn thẳng mọi bước trước nó nhờ attention. "
           "Mặt nạ nhân quả bảo đảm bước i không nhìn tương lai. Với cửa sổ chỉ 30 khung, lợi thế này chưa chắc thành lợi ích đo được, nên cần đo.")

    # ------------------------------------------------------------------- chương 4
    divider(d, 4, ["4.1 Pipeline nhân quả", "4.2 Kiến trúc", "4.3 Huấn luyện", "4.4 Web app demo"])
    say(d, "Chương 4: thiết kế và cài đặt.")
    d.slide("4.1 Pipeline nhân quả từ video tới cảnh báo", lead("Cùng một bộ hàm cho đánh giá offline và chạy trực tuyến")
            + svg_pipeline()
            + callout("good", "Nhân quả ở mọi bước", "Resample không nội suy; điền khớp thiếu bằng quá khứ; vận tốc sai phân lùi; mặt nạ nhân quả. "
                      "Kiểm thử thay toàn bộ dữ liệu tương lai: dự đoán quá khứ không đổi.")
            + src("Mỗi 0,2 s: cửa sổ 30 khung kết thúc ở hiện tại → p(ngã) → cảnh báo khi 3 trong 5 lần vượt ngưỡng."),
            "Chương 4")
    say(d, "Pipeline: YOLO-Pose lấy 17 khớp, đưa về 15 khung mỗi giây, điền khớp thiếu bằng giá trị quá khứ, tính đặc trưng, "
           "cứ 0,2 giây cho mô hình xem 2 giây gần nhất. Bộ hậu xử lý 3 trong 5 cộng khóa 10 giây biến xác suất thành cảnh báo.")
    d.slide("4.2 Hai biến thể chỉ khác mô-đun thời gian", lead(f"Cùng DGNN, cùng đầu ra; tổng {m('lstm-params')} và {m('tf-params')} tham số")
            + svg_arch()
            + kpis([(m("lstm-params"), "tham số DGNN + LSTM"), (m("tf-params"), "tham số DGNN + Transformer"),
                    ("28.928", "tham số DGNN dùng chung (3 khối)"), ("d = 64", "chiều token; 30 token mỗi cửa sổ")])
            + src("Nhân quả: DGNN xử lý từng khung riêng; LSTM một chiều; Transformer có mặt nạ. Kiểm thử tự động xác nhận."),
            "Chương 4")
    say(d, "Hai biến thể dùng chung DGNN từng khung và đầu ra; chỉ mô-đun thời gian khác nhau. Số tham số chênh khoảng 2 phần trăm, "
           "để so sánh công bằng. Một bộ kiểm thử thay toàn bộ dữ liệu tương lai và xác nhận dự đoán quá khứ không đổi.")
    d.slide("4.3 Huấn luyện: siêu tham số cố định trước",
            lead("Bù mất cân bằng lớp bằng lấy mẫu ADL và trọng số BCE")
            + tbl(["Thành phần", "Lựa chọn"],
                  [["Mẫu", f"cửa sổ 30 khung, bước 3; {J['named'].get('NumTrainPos', '?')} cửa sổ ngã; ADL : ngã = 10 : 1 mỗi epoch"],
                   ["Mất mát, tối ưu", "BCE trọng số lớp dương 10; AdamW lr 10⁻³, cosine, cắt gradient 5"],
                   ["Tăng cường", "lật ngang hoán đổi trái/phải; nhiễu 0,01; mất 5% khớp; không xoay"],
                   ["Dừng sớm", "PR-AUC val, kiên nhẫn 8 epoch, tối đa 50"]], "dense")
            + callout("info", "Chạy thí nghiệm", f"RTX 3060, PyTorch 2.14; 3 seed song song trên một GPU, khoảng {J['named'].get('EpochSec', '?')} giây/epoch; "
                      "mọi run lưu cấu hình, log, checkpoint, ngưỡng và dự đoán để tái lập."),
            "Chương 4")
    say(d, "Mọi siêu tham số cố định trước và giống nhau cho hai biến thể, không dò lưới, để không thiên vị bên nào. "
           "Cửa sổ ngã chỉ khoảng 2 phần trăm nên mỗi epoch lấy 10 cửa sổ ADL cho một cửa sổ ngã và tăng trọng số lớp dương.")
    if (HERE / "img" / "webapp.png").exists():
        d.slide("4.4 Web app demo: video hoặc camera", lead("Khung xương, xác suất theo thời gian, cảnh báo và nhãn thật")
                + img("webapp.png", 1000, folder="../img") + src("scripts/webapp.py: chỉ dùng thư viện chuẩn Python; chạy được trên CPU."),
                "Chương 4")
        say(d, "Nhóm có web app demo: chọn video có nhãn, tải video lên hoặc mở camera; giao diện vẽ khung xương, đồ thị xác suất, ngưỡng và các cảnh báo.")

    ket_qua(d)
    ket_luan(d)
    return d


# ----------------------------------------------------------------------------------------------- phần kết quả
def vn(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def stat(k, s, short, nd=3, sd=True):
    v = J.get(k, {}).get(s, {}).get(short)
    if not v:
        return "–"
    import statistics as st
    mean = sum(v) / len(v)
    if not sd or len(v) < 2:
        return vn(mean, nd)
    return f"{vn(mean, nd)} ± {vn(st.stdev(v), nd)}"


TC = {"đạt": "<b style='color:#1f9d55'>đạt</b>", "không đạt": "<b>không đạt</b>", "không kết luận được": "không kết luận được"}


def verdict(key):
    return TC.get(m(f"tieuchi-{key}"), m(f"tieuchi-{key}"))


def tong_quan():
    rows = [
        ["Trong miền, Transformer có tốt hơn LSTM", f"<b>Không.</b> PR-AUC d04 {stat('lstm', 'd04', 'prauc', sd=False)} và "
         f"{stat('tf', 'd04', 'prauc', sd=False)}; cùng mức cảnh báo giả, recall {m('match-lstm-d04').split(' ')[0]} và "
         f"{m('match-tf-d04').split(' ')[0]}"],
        ["Ngoài miền thì sao", f"Nhỉnh hơn tại nhà (PR-AUC {stat('tf', 'home', 'prauc', sd=False)} so với "
         f"{stat('lstm', 'home', 'prauc', sd=False)}, ít báo nhầm hơn) và Le2i; chưa vượt dao động seed, đảo chiều trên URFD"],
        ["Transformer học được gì", f"Khi ngã, token cuối nhìn lùi về tư thế trước ngã: {m('att-back-fall-l2')} s so với "
         f"{m('att-back-adl-l2')} s ở ADL"],
    ]
    return (lead(f"Theo tiêu chí chốt trước: trong miền {m('tieuchi-t1')}, ngoài miền {m('tieuchi-t2')}")
            + tbl(["Câu hỏi", "Câu trả lời (" + m("n-seeds") + " seed)"], rows, "dense")
            + callout("info", "Cách làm", "Cùng DGNN, cùng siêu tham số, chỉ đổi mô-đun thời gian; đánh giá theo sự kiện trên video "
                      "chưa cắt, ngưỡng khóa trên val; một tập trong miền, ba tập ngoài miền."))


def tong_quan_loi():
    return (f"Đây là toàn bộ bài trong một slide. Câu hỏi chính: thay LSTM bằng Transformer có làm phát hiện ngã tốt hơn không. "
            f"Trong miền thì không: PR-AUC trên test d04 gần như bằng nhau, và ở cùng mức cảnh báo giả thì recall như nhau. "
            f"Ngoài miền, Transformer nhỉnh hơn trên tập quay tại nhà và Le2i, nhưng chênh lệch nhỏ hơn dao động giữa các seed và đảo chiều trên URFD. "
            f"Theo tiêu chí chốt trước, trong miền {m('tieuchi-t1')}, ngoài miền {m('tieuchi-t2')}. "
            f"Bù lại, attention cho thấy Transformer học cách nhìn lùi về tư thế trước ngã.")


def ket_qua(d):
    mt = J.get("matched", {})

    def mstat(k, s):
        v = mt.get(k, {}).get(s)
        return vn(sum(v) / len(v)) if v else "–"

    divider(d, 5, ["5.1 Kết quả chính và tiêu chí chốt trước", "5.2 Cùng mức cảnh báo giả, bootstrap theo người",
                   "5.3 So với tham chiếu, attention", "5.4 Ví dụ, cảnh báo giả, tốc độ"])
    say(d, "(Nhẫn) Em xin trình bày chương 5: kết quả và đánh giá.")
    rows = []
    for s, name in (("d04", "Test d04"), ("all", "Test mọi góc"), ("home", "Tại nhà"), ("le2i", "Le2i"), ("urfd", "URFD")):
        fa = (lambda k: stat(k, s, "fa", 1, False) + " FA") if s in ("le2i", "urfd") else (lambda k: stat(k, s, "fah", 1, False) + "/h")
        rows.append([name, stat("lstm", s, "prauc", sd=False) + " / " + stat("tf", s, "prauc", sd=False),
                     stat("lstm", s, "recall", sd=False) + " / " + stat("tf", s, "recall", sd=False), fa("lstm") + " / " + fa("tf")])
    d.slide("5.1 Kết quả chính: LSTM / Transformer",
            lead("Trong miền như nhau; ngoài miền Transformer nhỉnh hơn tại nhà và Le2i")
            + tbl(["Tập", "PR-AUC", "Recall", "Cảnh báo giả"], rows, "dense")
            + callout("warn", "Lưu ý", f"Dao động giữa các seed lớn: PR-AUC tại nhà {stat('lstm', 'home', 'prauc')} và "
                      f"{stat('tf', 'home', 'prauc')}, nên chênh lệch ngoài miền chưa vượt dao động seed.")
            + src(f"Mỗi ô: LSTM / Transformer, trung bình {m('n-seeds')} seed, ngưỡng khóa trên val."), "Chương 5")
    say(d, f"Bảng kết quả chính, mỗi ô là LSTM gạch chéo Transformer, trung bình {m('n-seeds')} seed. Trong miền, hai biến thể gần như trùng nhau "
           f"ở cả PR-AUC, recall và cảnh báo giả. Ngoài miền, Transformer nhỉnh hơn trên tập quay tại nhà: PR-AUC cao hơn, recall cao hơn và ít cảnh báo giả hơn; "
           f"trên Le2i PR-AUC cũng cao hơn; còn trên URFD thì ngược lại. Tuy vậy dao động giữa các seed ngoài miền lớn ngang chênh lệch.")
    tc = J["tieuchi"]
    rows = [["(T1a) d04: recall giảm ≤ 0,01", stat("lstm", "d04", "recall"), stat("tf", "d04", "recall"), verdict("t1a")],
            ["(T1b) d04: PR-AUC không giảm", stat("lstm", "d04", "prauc"), stat("tf", "d04", "prauc"), verdict("t1b")],
            ["(T2a) Tại nhà: PR-AUC +0,02", stat("lstm", "home", "prauc"), stat("tf", "home", "prauc"), verdict("t2a")],
            ["(T2b) Tại nhà: recall +0,03, FA/h không tăng", stat("lstm", "home", "recall"), stat("tf", "home", "recall"), verdict("t2b")]]
    d.slide("5.2 Đối chiếu tiêu chí chốt trước",
            lead(f"Trong miền: {m('tieuchi-t1')}; ngoài miền: {m('tieuchi-t2')}")
            + tbl(["Tiêu chí", "LSTM", "Transformer", "Kết quả"], rows, "dense")
            + callout("warn", "Quy tắc", "Chênh lệch nhỏ hơn độ lệch chuẩn giữa các seed ghi là “không kết luận được”, bất kể dấu."),
            "Chương 5")
    say(d, f"Đối chiếu với tiêu chí đã chốt trước khi train. Trong miền: {m('tieuchi-t1')}. Về số, cả hai điều kiện đều thỏa, nhưng chênh lệch gần bằng không, "
           f"nên chỉ nói được là hai biến thể tương đương. Ngoài miền: {m('tieuchi-t2')}. Chênh lệch nghiêng về Transformer, PR-AUC tại nhà tăng "
           f"{m('boot-home-prauc').split(' ')[0]}, vượt mức 0,02 đặt ra, nhưng vẫn nhỏ hơn dao động giữa các seed.")
    d.slide("5.3 So ở cùng mức cảnh báo giả",
            lead("Trong miền hai đường trùng nhau; tại nhà Transformer nhỉnh hơn LSTM")
            + img("recall_fa.png", 1080, folder="../img")
            + src(f"Recall tốt nhất khi giới hạn cảnh báo giả (lưới ngưỡng mịn tới 0,99999). d04 ≤ 3 FA: LSTM {mstat('lstm', 'd04')}, "
                  f"Transformer {mstat('tf', 'd04')}, TCN {mstat('tcn', 'd04')}; tại nhà ≤ 10/h: {mstat('lstm', 'home')} và "
                  f"{mstat('tf', 'home')}. Chấm tròn: ngưỡng khóa trên val."), "Chương 5")
    say(d, "Để tách ảnh hưởng của ngưỡng, nhóm so các mô hình ở cùng một số cảnh báo giả. Trong miền, đường recall của hai biến thể gần như trùng nhau. "
           "Tại nhà, đường của Transformer nằm trên đường của LSTM ở hầu hết các mức, nhưng dải giữa các seed chồng lên nhau. "
           "Đường nét đứt là TCN: cao nhất trong miền, ngang Transformer tại nhà. Chấm tròn là điểm làm việc ở ngưỡng khóa trên val.")
    lm = J.get("luoi_min", {})
    def lmrow(k, name):
        L = lm.get(k, [])
        if not L:
            return [name, "–", "–", "–"]
        import statistics as st
        ok = sum(x["ok"] for x in L)
        d04 = [x["d04"] for x in L if "d04" in x]
        home = [x["home"] for x in L if "home" in x]
        f = lambda v, i, nd=3: vn(sum(x[i] for x in v) / len(v), nd) if v else "–"
        return [name, f"{ok}/{len(L)}", f"{f(d04, 0)} / {f(d04, 1, 1)} FA", f"{f(home, 0)} / {f(home, 2, 1)}/h"]
    d.slide("5.4 Ngưỡng: bài học từ ba seed đầu",
            lead("Chênh lệch ở ngưỡng khóa đến từ vị trí ngưỡng, không từ mô hình")
            + tbl(["Mô hình", "Đạt FA/h ≤ 1 trên val", "d04: recall / FA", "Tại nhà: recall / FA/h"],
                  [lmrow("tcn", "TCN"), lmrow("lstm", "DGNN + LSTM"), lmrow("tf", "DGNN + Transformer")], "dense")
            + callout("warn", "Ba seed đầu", f"Recall d04 ở ngưỡng khóa: LSTM {m('s3-lstm-d04-recall')}, Transformer {m('s3-tf-d04-recall')} "
                      f"(Δ {m('s3-d04-recall-delta')}, lớn hơn SD seed {m('s3-d04-recall-sd')}). Thêm seed 3, 4: Δ "
                      f"{m('boot-d04-recall').split(' ')[0]}. Lưới mịn: mọi run đạt FA/h ≤ 1 trên val, hai biến thể như nhau."),
            "Chương 5")
    say(d, f"Đây là bài học về đánh giá. Khi mới có ba seed, recall trên d04 của Transformer thấp hơn LSTM {m('s3-d04-recall-delta').lstrip('-')}, "
           f"lớn hơn độ lệch chuẩn giữa các seed, nên tiêu chí trong miền khi đó là không đạt. Thêm hai seed, chênh lệch chỉ còn "
           f"{m('boot-d04-recall').split(' ')[0].lstrip('-')}. Nguyên nhân: cả hai mô hình rất tự tin, vài cửa sổ ADL có xác suất ngã trên 0,995, "
           f"nên ngưỡng phải đẩy sát 1, mà lưới ngưỡng chỉ tới 0,995; {m('e7-fallback-n')} run không đạt yêu cầu và phải chọn theo F1. "
           f"Khi lặp lại giao thức với lưới mịn tới 0,99999, mọi run đều đạt và hai biến thể cho kết quả như nhau.")
    d.slide("5.5 Khoảng tin cậy bootstrap theo người",
            lead("Trong miền không khác; tại nhà, Le2i nghiêng về Transformer; URFD ngược lại")
            + img("bootstrap_e7.png", 1080, folder="../img")
            + src(f"Δ = Transformer − LSTM, KTC 95%, 2000 lần lấy mẫu lại người (SAFER) hoặc video. Cam: Transformer hơn; "
                  f"xanh: LSTM hơn; xám: chứa 0. Tại nhà, Transformer ít hơn {m('boot-home-fah').split(' ')[0].lstrip('+-')} cảnh báo giả/giờ."),
            "Chương 5")
    say(d, "Khoảng tin cậy bootstrap lấy mẫu lại theo người hoặc theo video. Trong miền, mọi khoảng đều chứa 0, tức không khác nhau. "
           "Tại nhà, Transformer có recall cao hơn và ít cảnh báo giả hơn có ý nghĩa; trên Le2i, PR-AUC và recall cao hơn có ý nghĩa nhưng nhiều cảnh báo giả hơn; "
           "trên URFD, LSTM có PR-AUC cao hơn. Bootstrap không tính dao động do seed, mà dao động này ngoài miền lớn ngang chênh lệch, "
           "nên lợi thế ngoài miền của Transformer chỉ là dấu hiệu.")
    d.slide("5.6 So với mô hình tham chiếu",
            lead("Học sâu vượt xa luật; trong miền TCN nhỉnh hơn DGNN; ngoài miền không ai trội")
            + img("prauc_tap.png", 1040, folder="../img")
            + src("Vạch: trung bình; chấm: từng seed. Cùng dữ liệu, cùng giao thức, chạy lại trên cùng máy."), "Chương 5")
    say(d, f"So với các mô hình tham chiếu chạy lại trong cùng điều kiện. Luật thủ công kém xa, PR-AUC trên d04 chỉ {m('rule-d04-prauc-m')}. "
           f"Trong miền, TCN và ST-GCN nhỉnh hơn hai biến thể DGNN: PR-AUC {m('tcn-d04-prauc-m')} và {m('gcn-d04-prauc-m')}. "
           f"Ngoài miền không mô hình nào trội ở mọi tập: tại nhà, Transformer và TCN cao nhất; trên Le2i, ST-GCN và Transformer; "
           f"trên URFD, ST-GCN cao vượt trội nhưng tập này chỉ có 30 lần ngã. TCN lại nhanh hơn các mô hình đồ thị hơn mười lần khi xử lý theo lô. "
           f"Vậy với dữ liệu này, DGNN không đem lại lợi thế rõ ràng so với TCN đơn giản hơn.")
    d.slide("5.7 Transformer nhìn lùi về tư thế trước ngã",
            lead(f"Khi ngã, attention dồn về khung cũ: {m('att-back-fall-l2')} s so với {m('att-back-adl-l2')} s ở ADL")
            + img("attention_e7.png", 1080, folder="../img")
            + src("Token cuối (dùng để dự đoán), trung bình các head và seed, test d04. Phải: khoảng nhìn lùi tăng dần khi cú ngã diễn ra."),
            "Chương 5")
    say(d, f"Attention của Transformer cho thấy nó học điều hợp lý. Với cửa sổ sinh hoạt bình thường, lớp 2 hơi nghiêng về các khung gần hiện tại. "
           f"Với cửa sổ ngã, nó chú ý về các khung cũ, tức tư thế đứng trước khi ngã; khoảng nhìn lùi trung bình {m('att-back-fall-l2')} giây so với "
           f"{m('att-back-adl-l2')} giây. Hình bên phải: khi cú ngã diễn ra, mô hình càng nhìn lùi xa hơn. Ngã chính là sự thay đổi nhanh từ đứng sang nằm.")
    d.slide("5.8 Một video test: hai biến thể giống nhau",
            lead("Báo đúng mọi lần ngã; đỉnh lẻ bị 3-trong-5 chặn")
            + img("timeline_e7.png", 1080, folder="../img")
            + src("60 giây của một video test góc d04, seed 0; xanh ngọc: đoạn ngã, xám: vùng bỏ qua, tam giác: cảnh báo."), "Chương 5")
    say(d, "Ví dụ 60 giây của một video test. Cả hai biến thể báo đúng mọi lần ngã trong vòng chưa tới một giây. Các đỉnh xác suất ngắn bị luật 3 trong 5 chặn lại.")
    d.slide("5.9 Báo nhầm ngoài miền: chủ yếu là ngồi xuống",
            lead("ADL có hông hạ nhanh là nguồn báo nhầm chính")
            + img("fa_hoat_dong.png", 1040, folder="../img")
            + src("Tập quay tại nhà (5 người, 6 góc, 3,04 giờ ADL); nhãn hoạt động tại thời điểm cảnh báo, trung bình mỗi seed."),
            "Chương 5")
    say(d, f"Ngoài miền, nguồn cảnh báo giả lớn nhất là ngồi phịch xuống ghế hoặc sofa, sau đó là đi lại. Transformer ít báo nhầm hơn chủ yếu khi đi lại, "
           f"{m('fatype-tf-walk')} so với {m('fatype-lstm-walk')} lần mỗi seed, và khi ngồi xuống; nhưng báo nhầm nhiều hơn một chút khi nằm xuống và cúi.")
    sp = J.get("speed", {})
    def spd(name, key, nd=2):
        v = sp.get(name, {}).get(key)
        return vn(v, nd) if v else "–"
    rows = [[n, f"{sp.get(k, {}).get('params', 0):,}".replace(",", "."), spd(k, "cpu1_ms"), spd(k, "gpu_ms")]
            for n, k in (("TCN", "tcn"), ("ST-GCN", "gcn"), ("DGNN + LSTM", "dgnn_lstm"), ("DGNN + Transformer", "dgnn_tf"))]
    d.slide("5.10 Tốc độ: vài mili-giây mỗi cửa sổ",
            lead(f"Nút thắt là ước lượng tư thế (~{m('pose-cpu-ms')} ms/khung trên CPU), không phải mô hình ngã")
            + tbl(["Mô hình", "Tham số", "CPU 1 luồng (ms)", "GPU (ms)"], rows, "dense")
            + callout("good", "Tái lập", f"Chạy lại trên máy khác: baseline luật trùng khớp tuyệt đối; PR-AUC của DGNN lệch tối đa {m('goc-maxd-main')} "
                      f"trên SAFER, Le2i ({m('goc-maxd-urfd')} trên URFD); với đủ {m('n-seeds')} seed, cùng kết luận với lần chạy trước."), "Chương 5")
    say(d, f"Mọi mô hình học sâu suy luận một cửa sổ trong một đến hai mili-giây trên một luồng CPU, rất nhỏ so với 200 mili-giây giữa hai lần cập nhật "
           f"và so với khoảng {m('pose-cpu-ms')} mili-giây mỗi khung của bước ước lượng tư thế. Transformer chậm hơn LSTM khoảng 13 phần trăm trên CPU. "
           f"Nhóm chạy lại toàn bộ trên một máy khác: baseline luật cho số trùng khớp, PR-AUC của các mô hình học sâu lệch rất ít.")


def ket_luan(d):
    divider(d, 6, ["6.1 Kết luận", "6.2 Hạn chế và hướng phát triển"])
    say(d, "Chương 6: kết luận.")
    d.slide("6.1 Kết luận", lead("Thay LSTM bằng Transformer không làm phát hiện ngã tốt hơn rõ rệt, nhưng dễ diễn giải hơn")
            + "<ul>" + "".join(f"<li>{x}</li>" for x in [
                f"Trong miền hai biến thể tương đương: PR-AUC d04 {stat('lstm', 'd04', 'prauc', sd=False)} và {stat('tf', 'd04', 'prauc', sd=False)}.",
                "Ngoài miền có dấu hiệu nghiêng về Transformer (tại nhà, Le2i), chưa vượt dao động seed, đảo chiều trên URFD.",
                "Attention: Transformer so tư thế hiện tại với tư thế trước khi ngã.",
                "Khoảng cách miền là vấn đề lớn nhất (PR-AUC ~0,97 xuống ~0,6 tại nhà); DGNN không tốt hơn rõ rệt so với TCN."]) + "</ul>"
            + callout("good", "Bài học về đánh giá", "Với ba seed, một chênh lệch recall tưởng rõ ràng đã biến mất khi thêm seed: cần đủ seed, "
                      "so ở cùng điểm làm việc, và hiệu chỉnh xác suất hoặc dùng lưới ngưỡng mịn."),
            "Chương 6")
    say(d, "Kết luận. Thứ nhất, thay LSTM bằng Transformer không làm phát hiện ngã trong miền tốt hơn: hai biến thể tương đương. "
           "Thứ hai, ngoài miền có dấu hiệu Transformer tổng quát hóa tốt hơn, nhưng chưa đủ chắc chắn. Thứ ba, Transformer dễ diễn giải hơn nhờ attention. "
           "Thứ tư, vấn đề lớn nhất là khoảng cách miền, lớn hơn nhiều so với khác biệt giữa hai mô-đun thời gian. "
           "Và bài học về phương pháp: so mô hình theo sự kiện cần đủ seed và cần kiểm tra ở cùng điểm làm việc.")
    d.slide("6.2 Hạn chế và hướng phát triển", cols(
        "<div><p><b>Hạn chế</b></p><ul><li>Ngã mô phỏng, người trưởng thành.</li><li>Siêu tham số cố định, không dò lưới.</li>"
        "<li>Ngưỡng nhạy với val chỉ 5 người; ít seed.</li><li>Mất pose lúc ngã (Le2i).</li></ul></div>",
        "<div><p><b>Hướng phát triển</b></p><ul><li>Hiệu chỉnh xác suất, chọn ngưỡng bền hơn.</li><li>Cửa sổ dài hơn, dự đoán ngã sớm.</li>"
        "<li>Thêm seed, thêm dữ liệu ngoài miền.</li><li>Thử webcam thật với ADL khó.</li></ul></div>"), "Chương 6")
    say(d, "Hạn chế: dữ liệu là ngã mô phỏng; siêu tham số cố định; ngưỡng phụ thuộc val chỉ có 5 người và số seed còn ít; và mất pose lúc ngã. "
           "Hướng phát triển: hiệu chỉnh xác suất, cửa sổ dài hơn để dự đoán sớm, thêm seed và dữ liệu ngoài miền để kiểm chứng dấu hiệu của Transformer, "
           "và thử với webcam thật.")
    refs = ["L. Shi et al. Skeleton-Based Action Recognition with Directed Graph Neural Networks. CVPR 2019.",
            "Y. Cho et al. Anticipatory Fall Detection in Humans with Hybrid DGNN and LSTM. RO-MAN 2025, arXiv:2509.05337.",
            "D. Lamsal et al. SAFER-Activities: A Dataset for Smart Assessment of Fall Events and Routine Activities. ECCV 2026.",
            "A. Vaswani et al. Attention Is All You Need. NeurIPS 2017.",
            "S. Hochreiter, J. Schmidhuber. Long Short-Term Memory. Neural Computation 1997.",
            "S. Yan, Y. Xiong, D. Lin. ST-GCN for Skeleton-Based Action Recognition. AAAI 2018.",
            "S. Bai, J. Z. Kolter, V. Koltun. Generic Convolutional and Recurrent Networks for Sequence Modeling. 2018.",
            "B. Kwolek, M. Kepski. Human Fall Detection on Embedded Platform (URFD). CMPB 2014.",
            "I. Charfi et al. Optimized Spatio-Temporal Descriptors for Real-Time Fall Detection (Le2i). JEI 2013.",
            "D. Maji et al. YOLO-Pose. CVPRW 2022; Ultralytics YOLO, docs.ultralytics.com.",
            "B. Efron, R. Tibshirani. An Introduction to the Bootstrap. 1993."]
    li = "".join(f'<li><span class="rn">[{i + 1}]</span> {r}</li>' for i, r in enumerate(refs))
    d.items.append(("slide", "Tài liệu tham khảo", f'<div class="mdeck-slide th0" data-smax="1"><h2>Tài liệu tham khảo</h2><ul class="reflist">{li}</ul></div>'))
    say(d, "Tài liệu tham khảo chính; danh sách đầy đủ trong báo cáo.")
    d.end("Phát hiện té ngã từ chuỗi khung xương 2D", "Nhóm xin cảm ơn thầy đã lắng nghe. Hỏi đáp.")
    say(d, "Nhóm em xin cảm ơn thầy đã lắng nghe, và mong nhận được câu hỏi.")
    # phụ lục
    d.slide("PL1. Đường học trên val", lead("Hai biến thể học nhanh như nhau, bão hòa quanh 0,88–0,91")
            + img("hoc_e7.png", 1040, folder="../img"), "Phụ lục")
    say(d, "(Phụ lục, mở khi được hỏi) Đường học trên val của hai biến thể.")
    if (HERE / "img" / "webapp.png").exists():
        pass


def write_script(d: Deck, path: Path):
    n = len(d.items)
    end_card = next(i for i, it in enumerate(d.items, 1) if it[0] == "end")
    a, b, c = CH_START[3], CH_START[5], end_card
    lines = ["# Kịch bản bảo vệ BTL IT4653: Phát hiện té ngã từ chuỗi khung xương 2D", "",
             f"*Bộ slide {n} trang (`Slide_bao_ve.pdf`, `Slide_bao_ve.pptx`: lời nói nằm ở phần ghi chú). Phần chính slide 1 đến {c} "
             f"(khoảng 20 phút nếu nói khoảng 140 từ/phút), từ slide {c + 1} là phụ lục, mở khi được hỏi. Mọi con số đọc từ "
             "`report/nguon/hinh/out/so_lieu.json` (sinh tự động từ `runs/`). Phân công người nói dưới đây là **đề xuất theo chương**; "
             "nhóm chỉnh lại theo phần mỗi người thực sự làm.*", "",
             "| Người nói | Phần phụ trách | Slide |", "|---|---|---|",
             f"| **Nguyễn Mai Huy** | Mở đầu, tổng quan; chương 1 Giới thiệu; chương 2 Phân tích bài toán | 1 đến {a - 1} |",
             f"| **Đoàn Xuân Công Đạt** | Chương 3 Cơ sở lý thuyết; chương 4 Thiết kế và cài đặt | {a} đến {b - 1} |",
             f"| **Nguyễn Đức Nhẫn** | Chương 5 Kết quả; chương 6 Kết luận; tài liệu tham khảo; kết thúc | {b} đến {c} |", "",
             "**Câu hỏi dự kiến** (gợi ý trả lời có trong báo cáo):", "",
             "- Vì sao không dùng accuracy? Video dài, ngã hiếm; một mô hình đúng 99% theo khung vẫn báo nhầm hàng chục lần mỗi giờ (mục 2.4).",
             "- Vì sao Transformer không tốt hơn? Cửa sổ chỉ 2 giây, tín hiệu ngã ngắn; DGNN đã trích phần lớn thông tin; dữ liệu chưa đủ lớn (mục 5.11).",
             "- Ngoài miền Transformer có tốt hơn không? Có dấu hiệu ở tập tại nhà và Le2i, nhưng nhỏ hơn dao động giữa các seed và đảo chiều trên URFD (mục 5.2, 5.5).",
             "- Vì sao chạy 5 seed? Với 3 seed, chênh lệch recall ở ngưỡng khóa tưởng như rõ ràng; thêm 2 seed thì biến mất (mục 5.4).",
             "- Làm sao biết mô hình không nhìn tương lai? Kiểm thử thay toàn bộ dữ liệu sau thời điểm t, dự đoán tại mọi thời điểm ≤ t không đổi (mục 4.3).",
             "- Vì sao chia theo người và test trên một góc camera? Tránh rò rỉ dáng người; 8 góc của một lần ngã không độc lập (mục 2.3).",
             "- Khác gì bài DGNN + LSTM gốc? Bài gốc dự đoán sớm trên URFD, accuracy theo khung; nhóm phát hiện trực tuyến, đánh giá theo sự kiện (mục 5.11).", "",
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

# Tài liệu nộp: BTL IT4653, Phát hiện té ngã từ chuỗi khung xương 2D

Nhóm: Nguyễn Mai Huy, Đoàn Xuân Công Đạt (20235030), Nguyễn Đức Nhẫn. GVHD: PGS.TS. Phạm Văn Hải.

| Tệp | Nội dung |
| --- | --- |
| `Bao_cao_BTL_IT4653.pdf` | Báo cáo theo khung `report_sample` (HUST), 22 trang: 6 chương và tài liệu tham khảo (không có phụ lục). Bản rút gọn ngày 15/12/2026: trọng tâm là hệ thống phát hiện ngã; so sánh LSTM/Transformer chỉ là một mục ở Chương 5 |
| `Slide_bao_ve.pdf` | Slide bảo vệ (16:9, theme HUST), 22 slide, khoảng 15 phút, đi theo đúng 6 chương của báo cáo |
| `Slide_bao_ve.pptx` | Cùng bộ slide ở dạng PowerPoint sửa được (chữ, bảng là đối tượng PowerPoint; biểu đồ là ảnh); lời nói nằm ở ghi chú |
| `Kich_ban_bao_ve.md` | Lời nói theo từng slide (phân công người nói là **đề xuất**) |

**Cần nhóm bổ sung** (đánh dấu đỏ trên trang bìa): MSSV của Nguyễn Mai Huy và Nguyễn Đức Nhẫn
(`nguon/bao_cao/sources/thong_tin_nhom.tex`).

## Kết quả chính

- Trong miền (SAFER, test góc d04): các mô hình học sâu đạt PR-AUC khoảng 0,97, phát hiện khoảng 89–90% số lần ngã,
  độ trễ dưới 0,5 giây; luật thủ công chỉ đạt PR-AUC 0,453.
- Các kiến trúc học sâu (TCN, ST-GCN, DGNN + LSTM, DGNN + Transformer) khác nhau không nhiều; TCN nhỉnh hơn và nhanh nhất.
- DGNN + LSTM và DGNN + Transformer tương đương (5 seed); Transformer nhỉnh hơn ở tập tại nhà nhưng chưa vượt dao động seed.
- Khoảng cách miền là vấn đề lớn nhất: tại nhà PR-AUC còn 0,53–0,60, cảnh báo giả chủ yếu do ngồi phịch xuống ghế.

## Số liệu

Mọi con số trong báo cáo và slide được sinh từ `runs/` và `results/` bằng `nguon/hinh/ve_hinh.py`
(macro `\so{...}` trong `nguon/bao_cao/generated/so_lieu.tex`, bảng `generated/bang_*.tex`, hình `nguon/bao_cao/images/`,
`nguon/slide/img/`). Không gõ số tay; muốn sửa số thì chạy lại thí nghiệm rồi dựng lại.

## Dựng lại (từ gốc dự án)

```bash
# 1) Thí nghiệm + phân tích
bash scripts/run_retrain_all.sh all
python scripts/compare_runs.py --a e7_dgnn_lstm --b e7_dgnn_tf --seeds 0 1 2 3 4 --out results/e7_compare
python scripts/attention_e7.py --runs runs/e7_dgnn_tf_s{0,1,2,3,4} --out results/e7_attention.npz
python scripts/benchmark_speed.py --out results/speed.json          # GPU phải rảnh
python scripts/benchmark_pose.py <video> yolo26n-pose.pt results/pose_speed.json cpu   # và "0" cho GPU

# 2) Báo cáo (XeLaTeX + BibTeX)
sh report/nguon/bao_cao/build.sh                 # -> report/Bao_cao_BTL_IT4653.pdf
# Chỉ sửa chữ (không cần Python/thư viện học sâu): sửa nguon/bao_cao/sources/*.tex rồi
SKIP_FIGS=1 sh report/nguon/bao_cao/build.sh     # gõ thẳng "–" cho khoảng số, máy này không đổi "--" thành gạch nối

# 3) Slide (cần playwright, img2pdf, python-pptx và Google Chrome)
python report/nguon/slide/bao_ve.py              # -> nguon/slide/out/deck.html + Kich_ban_bao_ve.md
cd report/nguon/slide
python fit_up.py out/deck.html && python check_deck.py out/deck.html
python render.py out/deck.html out/png ../../Slide_bao_ve.pdf
python xuat_pptx.py out/deck.html ../../Slide_bao_ve.pptx ../../Kich_ban_bao_ve.md
```

| Thư mục | Nội dung |
| --- | --- |
| `nguon/bao_cao/` | `main.tex` (khung report_sample, đổi sang XeLaTeX/Unicode), `sources/` (các chương), `document.bib`, `root/` (logo) |
| `nguon/hinh/` | `ve_hinh.py`: số liệu, bảng, hình cho cả báo cáo và slide |
| `nguon/slide/` | `bao_ve.py` (nội dung slide); bộ công cụ deck_kit, theme HUST, render, fit_up, check_deck, xuat_pptx lấy từ bộ nộp Đề tài 9 cùng môn (chỉ đổi đường dẫn Chrome) |

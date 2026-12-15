# Tài liệu nộp: BTL IT4653, Phát hiện té ngã từ chuỗi khung xương 2D

Nhóm: Nguyễn Mai Huy, Đoàn Xuân Công Đạt (20235030), Nguyễn Đức Nhẫn. GVHD: PGS.TS. Phạm Văn Hải.

| Tệp | Nội dung |
| --- | --- |
| `Bao_cao_BTL_IT4653.pdf` | Báo cáo theo khung `report_sample` (HUST): 6 chương, tài liệu tham khảo, phụ lục (tái lập, kết quả từng seed, đối chiếu lần chạy trước, phân công, khai báo dùng AI) |
| `Slide_bao_ve.pdf` | Slide bảo vệ (16:9, theme HUST), đi theo đúng 6 chương của báo cáo; phụ lục ở cuối |
| `Slide_bao_ve.pptx` | Cùng bộ slide ở dạng PowerPoint sửa được (chữ, bảng là đối tượng PowerPoint; biểu đồ là ảnh); lời nói nằm ở ghi chú |
| `Kich_ban_bao_ve.md` | Lời nói theo từng slide (phân công người nói là **đề xuất**) |

**Cần nhóm bổ sung** (đánh dấu đỏ trong báo cáo): MSSV của Nguyễn Mai Huy và Nguyễn Đức Nhẫn
(`nguon/bao_cao/sources/thong_tin_nhom.tex`), bảng phân công và tỉ lệ đóng góp (`nguon/bao_cao/sources/8_phuluc.tex`).

## Kết quả chính (E7, 5 seed mỗi biến thể)

- Theo tiêu chí chốt trước: trong miền **không kết luận được**, ngoài miền **không kết luận được**, tức không có bằng chứng
  DGNN + Transformer tốt hơn DGNN + LSTM.
- Trong miền hai biến thể tương đương (PR-AUC d04 0,965 và 0,966; recall ở cùng mức cảnh báo giả 0,881 và 0,894).
- Ngoài miền có dấu hiệu nghiêng về Transformer (tại nhà PR-AUC 0,595 so với 0,558, ít cảnh báo giả hơn; Le2i cao hơn),
  nhưng nhỏ hơn dao động giữa các seed và đảo chiều trên URFD.
- Với 3 seed đầu, recall d04 ở ngưỡng khóa của Transformer thấp hơn rõ (0,886 so với 0,910); thêm 2 seed hoặc chọn ngưỡng
  bằng lưới mịn thì chênh lệch biến mất: kết luận ở ngưỡng khóa rất nhạy với giao thức chọn ngưỡng.
- Attention: khi ngã, Transformer nhìn lùi về tư thế trước ngã. TCN nhỉnh hơn hai biến thể DGNN trong miền và nhanh hơn nhiều.

## Số liệu

Mọi con số trong báo cáo và slide được sinh từ `runs/` và `results/` bằng `nguon/hinh/ve_hinh.py`
(macro `\so{...}` trong `nguon/bao_cao/generated/so_lieu.tex`, bảng `generated/bang_*.tex`, hình `nguon/bao_cao/images/`,
`nguon/slide/img/`). Không gõ số tay; muốn sửa số thì chạy lại thí nghiệm rồi dựng lại.

## Dựng lại (từ gốc dự án)

```bash
# 1) Thí nghiệm + phân tích (xem Phụ lục A của báo cáo)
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

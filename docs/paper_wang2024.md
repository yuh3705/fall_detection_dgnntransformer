# So sánh với Wang & Deng (2024)

Y. Wang, T. Deng, "Enhancing elderly care: Efficient and reliable real-time fall detection algorithm",
*Digital Health* 10, 2024. https://doi.org/10.1177/20552076241233690 (CC BY).
Bản đã đọc: https://eprints.whiterose.ac.uk/id/eprint/209611/ · Code tái hiện: `scripts/paper_wang2024.py` · Chạy ngày 27/11/2026.

## 1. Phương pháp của bài

- Pose: BlazePose (33 khớp), kèm bộ phát hiện người bằng trừ nền để tăng tốc.
- 5 đặc trưng mỗi frame: rộng, cao, tỷ lệ rộng/cao của khung bao khớp; độ cao trọng tâm (chân − hông, theo trục dọc);
  vận tốc của độ cao này qua `n` frame.
- Random forest 2 tầng: tầng 1 đứng / không đứng; tầng 2 ngã / không ngã.
- Đánh giá từng frame trên URFD + một phần Le2i, cân bằng lớp (10.230 frame: 7.163 train, 3.067 test).
- Kết quả bài báo: accuracy 89,99%, sensitivity 90,33%, specificity 89,66%, precision 89,73%, F1 90,02%.

## 2. Chỗ khác bài gốc và chỗ tự quyết

| Mục | Bài báo | Bản tái hiện |
| --- | --- | --- |
| Pose | BlazePose 33 khớp | COCO-17: pose có sẵn của SAFER (train), YOLO26n-pose (Le2i, URFD) |
| Điểm "chân" | khớp 31, 32 (mũi bàn chân) | mắt cá (15, 16) |
| Phát hiện người bằng trừ nền | có | bỏ (chỉ để tăng tốc); frame không có người → điểm 0 |
| Độ phân giải | 640×480 | cao 480, giữ tỷ lệ khung gốc của từng dataset |
| `n` trong công thức vận tốc | không nêu | chọn trên **val SAFER** theo PR-AUC: 1 → 0,274; 3 → 0,365; 5 → 0,445; **15 → 0,510**; 30 → 0,352; 45 → 0,252 (fps = 15) |
| Tham số random forest | không nêu | mặc định scikit-learn, 100 cây |
| Tầng 1 | chữ viết "nằm / không nằm / tạm thời", Hình 6 vẽ "đứng / không đứng" | theo Hình 6; "đứng" = walk*, stand*, run, jump, reach, unstable |
| Ghép 2 tầng | quyết định cứng | điểm = p(ngã) nếu p(không đứng) ≥ 0,5, ngược lại 0 |
| Đặc trưng khi khớp bị mất | không nêu | giữ vị trí quan sát gần nhất (forward-fill, nhân quả) |

## 3. So sánh chính: cùng dữ liệu, cùng giao thức với TCN

Train SAFER train (1,47 triệu frame cho tầng 1, 68 nghìn cho tầng 2, đã cân bằng), ngưỡng chọn trên SAFER val
(recall cao nhất với FA/h ≤ 1), hậu xử lý 3-of-5 + cooldown 10 s, chấm theo sự kiện. 3 seed.

**PR-AUC cửa sổ (không phụ thuộc ngưỡng, chỉ số so sánh sạch nhất):**

| Tập | TCN (của dự án) | Wang & Deng |
| --- | --- | --- |
| SAFER val | **0,899 ± 0,007** | 0,506 ± 0,004 |
| SAFER test d04 | **0,972 ± 0,002** | 0,714 ± 0,007 |
| SAFER test mọi góc | **0,938 ± 0,005** | 0,658 ± 0,004 |
| Tại nhà (ngoài miền) | **0,551 ± 0,021** | 0,215 ± 0,002 |
| Le2i | **0,858 ± 0,007** | 0,360 ± 0,021 |
| URFD | **0,321 ± 0,052** | 0,100 ± 0,003 |

**Theo sự kiện, ở ngưỡng đã khóa** (số trong ngoặc: seed 0 / 1 / 2):

| Tập | TCN: recall · số FA | Wang & Deng: recall · số FA |
| --- | --- | --- |
| Test d04 (134 ngã) | 0,87/0,90/0,91 · 0/1/2 | 0,19/0,87/0,86 · 0/25/26 |
| Tại nhà (270) | 0,35/0,44/0,46 · 20/22/41 | 0,13/0,46/0,44 · 25/299/299 |
| Le2i (99) | 0,66/0,78/0,72 · 0/5/3 | 0,15/0,48/0,36 · 0/28/30 |
| URFD (30) | 0,23/0,30/0,33 · 1/0/1 | 0,00/0,33/0,27 · 3/16/10 |

⚠ **Không lấy trung bình 3 seed ở bảng này cho bài báo.** Điểm của random forest 100 cây chỉ có độ mịn 0,01. Ở ngưỡng
cao nhất của lưới (0,995), seed 1 và 2 vẫn có 6 FA trên val (giới hạn cho phép 4), nên theo quy tắc chung chúng
chuyển sang ngưỡng tối ưu F1 (0,9). Seed 0 đạt ràng buộc nhưng recall val chỉ 0,195. Ba seed thực chất nằm ở hai điểm
hoạt động khác nhau.

**Ở cùng số cảnh báo giả** (đọc từ đường cong **test**, hậu kiểm, chỉ để minh họa; recall seed 0/1/2):

| Tập, giới hạn | TCN | Wang & Deng |
| --- | --- | --- |
| Test d04, ≤ 1 FA | 0,89 / 0,90 / 0,88 | 0,46 / 0,21 / 0,24 |
| Test d04, ≤ 5 FA | 0,90 / 0,91 / 0,93 | 0,58 / 0,60 / 0,64 |
| Le2i, ≤ 5 FA | 0,77 / 0,83 / 0,83 | 0,23 / 0,11 / 0,11 |
| Tại nhà, ≤ 50 FA | 0,45 / 0,47 / 0,46 | 0,13 / 0,14 / 0,14 |

## 4. So sánh phụ: theo giao thức của chính bài báo

Gộp frame Le2i + URFD (28.846 frame có người, 1.635 frame ngã), cân bằng còn 3.270 frame, chia 70/30, chấm từng frame.
Trung bình ± độ lệch chuẩn qua 3 seed, `n` = 15 (giống mục 3):

| Cách chia | Accuracy | Sensitivity | Specificity | Precision | F1 |
| --- | --- | --- | --- | --- | --- |
| Bài báo công bố | 89,99 | 90,33 | 89,66 | 89,73 | 90,02 |
| Tái hiện, chia theo **frame** | 85,4 ± 1,7 | 79,5 ± 1,5 | 91,2 ± 2,7 | 90,1 ± 2,8 | 84,5 ± 1,7 |
| Tái hiện, chia theo **video** | 80,5 ± 1,9 | 74,5 ± 2,6 | 87,4 ± 2,3 | 87,0 ± 4,0 | 80,3 ± 3,2 |

Với `n` = 5 kết quả thấp hơn: frame 82,8 / video 79,1 accuracy (`results/paper_wang_framelevel_n5.json`).

- Chưa đạt số công bố (thấp hơn ~4,6 điểm accuracy khi chia cùng kiểu). Nguyên nhân khả dĩ, **chưa kiểm chứng**: khác
  bộ pose, khác tập con Le2i, khác cách gán nhãn (bài có khoảng 3 lần số frame sau cân bằng), tham số không công bố.
- Chia theo frame cho frame liền kề của cùng một video nằm ở cả train và test. Chia theo video làm accuracy giảm thêm
  ~5 điểm: số theo frame lạc quan hơn khả năng thật trên video mới.
- Số frame-level này **không so được** với recall theo sự kiện ở mục 3.

## 5. Kết luận và giới hạn

- Trên cùng dữ liệu và giao thức, TCN hơn rõ phương pháp 5 đặc trưng + random forest ở mọi tập (PR-AUC cao hơn
  0,22–0,50).
- Cách giải thích hợp lý (chưa tách riêng bằng thí nghiệm): bài báo chỉ nhìn từng frame cùng một vận tốc, đặc trưng
  tính bằng pixel nên phụ thuộc khoảng cách tới camera; TCN nhìn 2 giây lịch sử trên tọa độ đã chuẩn hóa.
- Đây là bản **tái hiện trên COCO-17**, không phải hệ thống gốc. Kết quả không chứng minh hệ thống BlazePose của tác
  giả kém như vậy.
- Không so tốc độ: bài báo đo 29,7 FPS trên máy và bộ pose khác.

## 6. Chạy lại

    .\.venv\Scripts\python.exe scripts\paper_wang2024.py protocol --n-grid 15 30 45
    # rồi evaluate.py cho runs\p1_wang_s{0,1,2}: val --select, sau đó các tập test
    .\.venv\Scripts\python.exe scripts\paper_wang2024.py paper --paper-n 15   # ghi results\paper_wang_framelevel.json

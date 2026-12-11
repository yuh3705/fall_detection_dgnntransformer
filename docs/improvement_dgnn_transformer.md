# E7: DGNN + Transformer so với DGNN + LSTM

Viết ngày 07/12/2026. Mục 1–5 viết **trước khi** train và trước khi xem bất kỳ số nào của E7.

## 1. Câu hỏi

Cùng một bộ trích đặc trưng không gian theo đồ thị khớp xương có hướng (DGNN), thay mô-đun thời gian
**LSTM** bằng **Transformer encoder (attention)** thì phát hiện ngã có tốt hơn không?

Bài đối chiếu: *Anticipatory Fall Detection in Humans with Hybrid Directed Graph Neural Networks and Long Short-Term
Memory* ([arXiv:2509.05337](https://arxiv.org/abs/2509.05337)), gọi tắt DGNN + LSTM.

## 2. Bài gốc làm gì và bản này khác chỗ nào

Thông tin dưới đây lấy từ toàn văn bài (arXiv v1); các mục "không nêu" là bài không công bố.

| Mục | Bài DGNN + LSTM | Bản trong dự án (E7) |
| --- | --- | --- |
| Bài toán | **Dự đoán ngã sớm** 0–500 ms; 3 lớp: ổn định / chuyển tiếp / ngã | **Phát hiện** ngã tại thời điểm hiện tại; 2 lớp, như E1–E6 |
| LSTM | Dự đoán **khớp xương tương lai** (hai lớp, 512 đơn vị ẩn), rồi đưa sang DGNN để phân loại; hai mạng train riêng | LSTM là **mô-đun thời gian bên trong** mạng, đọc chuỗi vector của DGNN và ra xác suất ngã |
| DGNN | 3 lớp [12, 16, 32, 64]; theo Shi và cộng sự 2019; danh sách cạnh, phương trình, bộ phận chập thời gian **không nêu** | Tự viết: 3 khối [16, 32, 64] trên đồ thị có hướng 17 đỉnh, 16 cạnh (cây xương, gốc hông trái), cập nhật cạnh rồi đỉnh, ma trận kề học thêm (khởi tạo 0); xử lý riêng từng khung |
| Khớp | 12 khớp 2D, YOLOv8-Pose | 17 khớp COCO 2D (pose SAFER) |
| Cửa sổ | 15 khung (fps không nêu) | 30 khung ở 15 fps (2 giây), như E1–E6 |
| Loss | LSTM: "cross entropy" cho hồi quy; DGNN: smooth L1 cho 3 lớp (không nhất quán, không giải thích) | BCE có trọng số lớp (như E1–E6) |
| Dữ liệu | URFD (30 ca ngã), chia 80/20 không rõ đơn vị chia, không có val | SAFER, chia theo người, val riêng để chọn ngưỡng; thêm 3 tập ngoài miền |
| Đánh giá | accuracy từng khung, một lần chạy, không phương sai | recall / cảnh báo giả theo sự kiện, PR-AUC, 3 seed |
| Mã nguồn | không công bố | `src/falldet/models/dgnn.py` |

Hệ quả: **số liệu của bài (accuracy 0,958 lúc 0 ms, 0,894 lúc 500 ms) không so được** với số của dự án. Chỉ so được khi
hai biến thể cùng train và test trên dữ liệu của dự án. Bản "DGNN + LSTM" ở đây là **phiên bản điều chỉnh** theo ý tưởng
của bài (DGNN cho không gian, LSTM cho thời gian), không phải bản tái hiện nguyên văn. Phần dự đoán sớm (LSTM dự đoán
khớp tương lai) chưa làm; nếu cần sẽ là thí nghiệm riêng.

## 3. Mô hình

    joints (30 khung × 17 khớp × 3) ─► DGNN từng khung ─┐
                                                        ├─► [vector khung, 6 đặc trưng toàn thân] ─► Linear ─► d = 64
                                                        │
        LSTM (2 lớp, ẩn 64, một chiều)   hoặc   Transformer encoder (2 lớp, 4 đầu, mặt nạ nhân quả, mã hóa vị trí học được)
                                                        │
                                          lấy bước/token cuối ─► Linear ─► logit

- Mỗi khối DGNN: `e' = f([e, v_cha, v_con])`, rồi `v' = f([v, e'_vào, trung bình e'_ra])`; vector của khung là
  [trung bình đỉnh, trung bình cạnh] (64 + 64 = 128 giá trị).
- Đặc trưng cạnh: vector xương (con − cha, tọa độ tương đối) và độ tin cậy nhỏ nhất của hai đầu mút.
- Hai biến thể **chỉ khác mô-đun thời gian**; số tham số xấp xỉ nhau (LSTM 104.321 và Transformer 106.753, chênh 2,3%).
- Nhân quả: DGNN không trộn thời gian, Transformer có mặt nạ nhân quả, cửa sổ chỉ chứa quá khứ. Có test kiểm tra
  (`tests/test_causality.py`).
- Mọi thứ khác giữ như E1: dữ liệu, cửa sổ, tăng cường, lấy mẫu ADL, early stopping, hậu xử lý 3-trong-5 và khóa 10 s,
  chọn ngưỡng trên val (recall cao nhất với FA/h ≤ 1).
- **Siêu tham số cố định một lần như ở mục 3, không tinh chỉnh** theo kết quả (không dò lưới), để so sánh công bằng.

## 4. Chạy thế nào

    bash scripts/run_experiments.sh e7        # DS=safer OOD=safer_home EVAL_CAM=d04 SEEDS='0 1 2'

Run: `e7_dgnn_lstm_s{0,1,2}` và `e7_dgnn_tf_s{0,1,2}`; mỗi run đánh giá trên val, test (d04 và mọi góc), tại nhà, Le2i,
URFD. Ngoài ra đo tốc độ suy luận một cửa sổ trên CPU.

## 5. Tiêu chí thành công (chốt trước)

**Thành công** nếu `dgnn_tf` so với `dgnn_lstm` (trung bình 3 seed):
1. test d04: recall không thấp hơn quá 0,01 và PR-AUC cửa sổ không giảm, **và**
2. tại nhà (ngoài miền): PR-AUC cửa sổ tăng ≥ 0,02, hoặc recall tăng ≥ 0,03 mà FA/h không tăng.

- Chênh lệch nhỏ hơn độ lệch chuẩn giữa các seed được ghi là "không kết luận được".
- Le2i, URFD: báo cáo kèm, không dùng để quyết định.
- Nếu `dgnn_tf` kém hơn thì ghi là kết quả âm tính.
- Để tham chiếu (không dùng để quyết định) báo thêm `e1_tcn` và `e6_tcn_kd`.

## 6. Kết quả

Chạy ngày 07/12/2026 trên RTX 4060 Laptop, log `runs/e7_dgnn.log` (kết thúc `exit 0`, không có Traceback). Số là trung
bình ± độ lệch chuẩn qua 3 seed, ở ngưỡng khóa trên val (ngưỡng 0,99–0,995, sát cuối lưới).

⚠ Hai run **không có ngưỡng nào đạt FA/h ≤ 1 trên val** nên chuyển sang ngưỡng tối ưu F1 theo quy tắc chung: `dgnn_lstm` seed 2 và `dgnn_tf` seed 0. Vì vậy các số theo sự kiện (recall, FA, FA/h) của mỗi biến thể trộn hai kiểu điểm hoạt động, và không so trực tiếp được từng ô. PR-AUC cửa sổ không phụ thuộc ngưỡng nên đáng tin hơn. Ví dụ d04 FA/h từng seed: LSTM 2,6/2,6/3,5; Transformer 6,2/1,8/3,5.

### 6.1. Đối chiếu tiêu chí đã chốt: **không kết luận được** (nghiêng về "ngang nhau")

| Tiêu chí (`dgnn_tf` so với `dgnn_lstm`) | `dgnn_lstm` | `dgnn_tf` | Kết quả |
| --- | --- | --- | --- |
| 1a. d04 recall không thấp hơn quá 0,01 | 0,898 ± 0,009 | 0,891 ± 0,023 | đạt (−0,007) |
| 1b. d04 PR-AUC không giảm | 0,964 ± 0,001 | 0,968 ± 0,005 | đạt (+0,004) |
| 2. Tại nhà PR-AUC tăng ≥ 0,02 | 0,568 ± 0,041 | 0,588 ± 0,027 | đạt sát ngưỡng (+0,020) nhưng **nhỏ hơn độ lệch chuẩn seed** |
| (nhánh "hoặc") recall +≥ 0,03, FA/h không tăng | 0,484 · 20,3 | 0,500 · 18,0 | không đạt (+0,016) |

Theo quy tắc chốt trước (chênh nhỏ hơn độ lệch chuẩn seed = "không kết luận được") kết quả là **không kết luận
được**: không có bằng chứng Transformer tốt hơn LSTM, cũng không có bằng chứng kém hơn. PR-AUC tại nhà từng seed
(LSTM → Transformer): 0,522 → 0,561; 0,580 → 0,588; 0,601 → 0,614 (tăng cả ba nhưng chênh 0,008–0,039).

### 6.2. PR-AUC cửa sổ · recall · số cảnh báo giả (FA/h)

| Tập | `dgnn_lstm` | `dgnn_tf` | `e1_tcn` (tham chiếu) | `e6_tcn_kd` (tham chiếu) |
| --- | --- | --- | --- | --- |
| Val | 0,905 · 0,769 · 1,4 | 0,907 · 0,789 · 0,96 | 0,899 · 0,734 · 0,68 | 0,915 · 0,760 · 0,48 |
| Test d04 | 0,964 · 0,898 · 2,9 | 0,968 · 0,891 · 3,8 | 0,972 · 0,896 · 0,88 | 0,979 · 0,915 · 0,88 |
| Test mọi góc | 0,937 · 0,873 · 3,1 | 0,945 · 0,872 · 3,3 | 0,938 · 0,860 · 1,4 | 0,950 · 0,878 · 1,1 |
| Tại nhà | 0,568 · 0,484 · 20,3 | 0,588 · 0,500 · 18,0 | 0,551 · 0,415 · 9,1 | 0,658 · 0,437 · 5,5 |
| Le2i | 0,839 · 0,774 · 12,1 | 0,876 · 0,825 · 12,1 | 0,858 · 0,717 · 7,4 | 0,897 · 0,795 · 6,5 |
| URFD | 0,362 · 0,344 · 14,8 | 0,320 · 0,433 · 37,0 | 0,321 · 0,289 · 7,4 | 0,401 · 0,400 · 44,3 |

### 6.3. Nhận xét

- DGNN + Transformer và DGNN + LSTM **ngang nhau** trong phạm vi nhiễu của 3 seed. Hướng chênh nhẹ nghiêng về
  Transformer (PR-AUC cao hơn ở val, d04, mọi góc, tại nhà, Le2i) nhưng không vượt độ lệch chuẩn; URFD ngược lại.
- Cả hai biến thể DGNN **không vượt** TCN: PR-AUC thấp hơn hoặc ngang `e1_tcn` ở d04 và mọi góc, và cao hơn nhẹ
  ở tại nhà chỉ trong khoảng nhiễu. Đáng chú ý là **cảnh báo giả của DGNN cao hơn TCN** (d04 khoảng 3–4 sự kiện so với 1;
  tại nhà 18–20 FA/h so với 9,1), và ngưỡng phải đẩy sát 0,99–0,995 (2/6 run còn không đạt được FA/h ≤ 1 trên val). So với `e6_tcn_kd`, cả hai DGNN kém
  ở mọi tập ngoài Le2i-recall.
- Số tham số tương đương (104 nghìn và 107 nghìn); suy luận CPU một cửa sổ 1,57 ms (LSTM) và 1,68 ms (Transformer), chậm hơn TCN
  (1,10 ms) nhưng không đáng kể so với YOLO pose.
- Kết quả này **không** kiểm tra bài gốc (dự đoán sớm 0–500 ms, URFD); chỉ trả lời câu hỏi thay mô-đun thời gian
  trong bài toán phát hiện ngã của dự án.

### 6.4. Giới hạn

3 seed; siêu tham số cố định, không tinh chỉnh (có thể một trong hai biến thể sẽ tốt hơn nếu dò); DGNN là bản tự viết,
không phải bản gốc; PR-AUC tại nhà của hai biến thể chênh đúng sát ngưỡng 0,02 nên kết luận "đạt" hay không tùy cách
làm tròn, vì vậy ghi là không kết luận được; URFD chỉ 30 ngã.

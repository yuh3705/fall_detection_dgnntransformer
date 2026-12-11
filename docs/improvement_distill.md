# Cải tiến E6: chưng cất tri thức từ ensemble vào một TCN nhỏ

Viết ngày 27/11/2026. Mục 1–5 viết **trước khi** train và trước khi xem bất kỳ số test nào của E6.

## 1. Vấn đề

- Mô hình đơn dao động mạnh giữa các seed: recall val TCN 0,68–0,77, GCN 0,69–0,81; FA ngoài miền TCN 20–41, GCN 6–77.
- GCN có recall cao hơn một chút nhưng nặng hơn và không ổn định; TCN ổn định hơn nhưng recall thấp hơn.
- Chạy cả 6 mô hình (ensemble) khi suy luận tốn gấp nhiều lần tính toán và phải giữ 6 checkpoint.

## 2. Ý tưởng

Dùng **ensemble 3 TCN + 3 GCN (đã train ở E1) làm thầy**, dạy **một TCN** (trò). Chỉ đổi hàm mất mát lúc train;
mô hình lúc suy luận vẫn là TCN nhân quả như cũ, demo và web app dùng được ngay.

    L = (1 - α) · BCE_pos_weight(z, y)  +  α · T² · BCE(z / T, q_T)
    q_T = trung bình qua 6 thầy của sigmoid(z_thầy / T)

- `y`: nhãn thật; `z`: logit của trò; `α`: trọng số chưng cất; `T`: nhiệt độ làm mềm.
- `q_T` tính một lần cho mọi cửa sổ train (không augment); trò vẫn thấy cửa sổ đã augment.
- Thầy chỉ được train trên tập train; không dùng val/test để tạo nhãn mềm.

Vì sao chọn cách này: nhãn mềm mang thông tin "cửa sổ này mơ hồ" (cúi, ngồi phịch) mà nhãn 0/1 không có, và trung
bình nhiều mô hình giảm dao động theo seed.

Lưu ý về "mô hình nhỏ hơn": TCN hiện tại chỉ ~102 nghìn tham số, thời gian chạy hệ thống chủ yếu nằm ở YOLO pose
(~50–70 ms/khung trên CPU máy này). Thu nhỏ TCN **không làm demo nhanh hơn đáng kể**; giá trị của bản nhỏ là cho
thiết bị yếu khi pose chạy trên phần cứng riêng.

## 3. Kiểm tra tiền đề (chỉ trên val)

| Mô hình trên val (mọi góc) | Recall | FA/h | PR-AUC cửa sổ |
| --- | --- | --- | --- |
| TCN đơn (trung bình 3 seed) | 0,734 | 0,68 | 0,899 |
| GCN đơn (trung bình 3 seed) | 0,765 | 1,71 | 0,909 |
| Ensemble 3 TCN | 0,773 | 0,82 | 0,909 |
| **Ensemble 3 TCN + 3 GCN (chọn làm thầy)** | **0,776** | **0,61** | **0,925** |

## 4. Các biến thể

| Run | Kênh TCN | Chưng cất | Vai trò |
| --- | --- | --- | --- |
| `e1_tcn` (đã có) | 64 | không | mốc so sánh |
| `e6_tcn_kd` | 64 | có | cải tiến chính |
| `e6_tcn32_kd` | 32 | có | mô hình nhỏ + chưng cất |
| `e6_tcn32` | 32 | không | đối chứng: tách tác dụng của chưng cất khỏi việc thu nhỏ |

Mỗi biến thể 3 seed (0, 1, 2); mọi thứ khác (dữ liệu, augment, early stopping, hậu xử lý) giữ như E1.

## 5. Quy tắc chọn tham số và tiêu chí thành công (chốt trước)

- `α ∈ {0,5; 0,9}`, `T ∈ {1; 2}`: chọn **một lần** bằng PR-AUC cửa sổ trên **val** của `e6_tcn_kd` seed 0, rồi dùng
  cho mọi run chưng cất.
- Ngưỡng cảnh báo chọn trên val (recall cao nhất với FA/h ≤ 1), khóa trước khi chạy test.
- **Thành công** nếu `e6_tcn_kd` so với `e1_tcn` (trung bình 3 seed):
  1. test d04: recall không thấp hơn quá 0,01 và PR-AUC cửa sổ không giảm, **và**
  2. ngoài miền (tập tại nhà): PR-AUC cửa sổ tăng ≥ 0,02, hoặc recall tăng ≥ 0,03 mà FA/h không tăng.
- Le2i, URFD: báo cáo kèm, không dùng để quyết định.
- Chênh lệch nhỏ hơn độ lệch chuẩn giữa các seed được ghi là "không kết luận được".

## 6. Cách chạy

    bash scripts/run_experiments.sh e6        # DS=safer OOD=safer_home EVAL_CAM=d04 SEEDS='0 1 2'

## 7. Kết quả

Chạy ngày 27/11/2026 trên RTX 4060 Laptop, log `runs/e6_distill.log` (kết thúc `exit 0`). Mọi số dưới đây là trung
bình ± độ lệch chuẩn qua 3 seed, ở ngưỡng khóa trên val.

### 7.1. Chọn α, T (val, seed 0)

| PR-AUC val tốt nhất | T = 1 | T = 2 |
| --- | --- | --- |
| α = 0,5 | 0,9080 | 0,9125 |
| α = 0,9 | 0,9096 | **0,9153** |

Chọn **α = 0,9; T = 2**. Giá trị này nằm ở góc lưới và bốn ô chênh nhau ít (0,007, cỡ dao động giữa các seed); không
mở rộng lưới vì quy tắc đã chốt trước.

### 7.2. Đối chiếu tiêu chí đã chốt: **đạt**

| Tiêu chí (`e6_tcn_kd` so với `e1_tcn`) | `e1_tcn` | `e6_tcn_kd` | Kết quả |
| --- | --- | --- | --- |
| 1a. d04 recall không thấp hơn quá 0,01 | 0,896 ± 0,020 | 0,915 ± 0,019 | đạt (phần tăng +0,019 chưa kết luận được) |
| 1b. d04 PR-AUC không giảm | 0,972 ± 0,002 | 0,979 ± 0,001 | đạt |
| 2. Tại nhà PR-AUC tăng ≥ 0,02 | 0,551 ± 0,021 | **0,658 ± 0,011** | **đạt (+0,107)** |
| (nhánh "hoặc") Tại nhà recall +≥ 0,03, FA/h không tăng | 0,415 ± 0,055 · 9,1 | 0,437 ± 0,019 · 5,5 | không đạt (+0,022) |

Tiêu chí 2 chỉ cần một trong hai nhánh. Ở tập tại nhà, PR-AUC từng seed (0/1/2) tăng cả ba: 0,548 → 0,645;
0,574 → 0,667; 0,531 → 0,660.

### 7.3. PR-AUC cửa sổ (không phụ thuộc ngưỡng)

| Tập | `e1_tcn` | `e6_tcn_kd` | `e6_tcn32_kd` | `e6_tcn32` |
| --- | --- | --- | --- | --- |
| SAFER val | 0,899 ± 0,007 | **0,915 ± 0,002** | 0,905 ± 0,004 | 0,892 ± 0,006 |
| SAFER test d04 | 0,972 ± 0,002 | **0,979 ± 0,001** | 0,975 ± 0,004 | 0,968 ± 0,003 |
| SAFER test mọi góc | 0,938 ± 0,005 | **0,950 ± 0,002** | 0,943 ± 0,005 | 0,932 ± 0,006 |
| Tại nhà (ngoài miền) | 0,551 ± 0,021 | **0,658 ± 0,011** | 0,576 ± 0,037 | 0,532 ± 0,054 |
| Le2i | 0,858 ± 0,007 | **0,897 ± 0,007** | 0,874 ± 0,012 | 0,872 ± 0,018 |
| URFD | 0,321 ± 0,052 | **0,401 ± 0,034** | 0,370 ± 0,037 | 0,272 ± 0,050 |

### 7.4. Theo sự kiện: recall · số cảnh báo giả (trung bình)

| Tập (số ngã) | `e1_tcn` | `e6_tcn_kd` | `e6_tcn32_kd` | `e6_tcn32` ⚠ |
| --- | --- | --- | --- | --- |
| Val (656) | 0,734 · 3,3 | 0,760 · 2,3 | 0,728 · 2,7 | 0,752 · 10,3 |
| Test d04 (134) | 0,896 · 1,0 | 0,915 · 1,0 | 0,898 · 1,0 | 0,893 · 3,7 |
| Test mọi góc (1072) | 0,860 · 13,0 | 0,878 · 10,3 | 0,873 · 13,7 | 0,876 · 28,0 |
| Tại nhà (270) | 0,415 · 27,7 | 0,437 · 16,7 | 0,399 · 28,0 | 0,452 · 66,3 |
| Le2i (99) | 0,717 · 2,7 | 0,795 · 2,3 | 0,734 · 3,3 | 0,811 · 4,0 |
| URFD (30) | 0,289 · 0,7 | 0,400 · **4,0** | 0,311 · 3,0 | 0,400 · 8,0 |

- Phần lớn chênh lệch ở bảng này **nhỏ hơn hoặc xấp xỉ độ lệch chuẩn giữa các seed** (ví dụ cảnh báo giả tại nhà
  từng seed: `e1_tcn` 20/22/41, `e6_tcn_kd` 26/14/10): chưa kết luận được. Kết luận chắc hơn dựa vào bảng 7.3.
- **Điểm xấu:** trên URFD, `e6_tcn_kd` tăng recall nhưng cảnh báo giả cũng tăng (từng seed 6/4/2 so với 1/0/1). Ngưỡng
  chọn trên val không giữ được mức cảnh báo giả trên dữ liệu này. URFD rất nhỏ (30 ngã, ~5 phút ADL).
- ⚠ `e6_tcn32` seed 1 không có ngưỡng nào đạt FA/h ≤ 1 trên val nên theo quy tắc chung chuyển sang ngưỡng tối ưu F1
  (0,97). Trung bình theo sự kiện của cột này trộn hai kiểu điểm hoạt động (d04: 1/10/0 cảnh báo giả).

### 7.5. Mô hình nhỏ

| | `e1_tcn` | `e6_tcn32_kd` |
| --- | --- | --- |
| Số tham số huấn luyện được | 102.273 | 29.633 (≈ 29%) |
| PR-AUC val / d04 / tại nhà | 0,899 / 0,972 / 0,551 | 0,905 / 0,975 / 0,576 |

- `e6_tcn32_kd` **ngang** `e1_tcn` với khoảng 29% số tham số; các phần hơn đều nhỏ, chưa kết luận được.
- So với đối chứng cùng cỡ không chưng cất (`e6_tcn32`), PR-AUC cao hơn ở mọi tập (rõ nhất val, d04, URFD; ở tại
  nhà và Le2i còn trong khoảng dao động) và 3/3 seed đạt được ràng buộc FA/h trên val.
- Không đo tốc độ. Như mục 2, thu nhỏ TCN không làm cả hệ thống nhanh hơn đáng kể vì YOLO pose chiếm phần lớn.

### 7.6. Kết luận và giới hạn

- Chưng cất từ ensemble cải thiện TCN cùng kiến trúc: PR-AUC tăng ở mọi tập đã đo, rõ nhất ngoài miền (tại nhà
  +0,107), suy luận không tốn thêm gì. Nên dùng `e6_tcn_kd` làm mô hình chính nếu ưu tiên chất lượng.
- Recall ngoài miền vẫn thấp (0,437 tại nhà): chưng cất **không giải quyết** được khoảng cách miền.
- Giới hạn: 3 seed; 3 trò dùng chung một bộ thầy nên độ lệch chuẩn chưa tính dao động của thầy; nhãn mềm lấy trên
  chính tập thầy đã train; α, T chọn bằng val seed 0 nên số val của bản chưng cất hơi lạc quan; chưa tách riêng được
  lợi ích đến từ việc trung bình nhiều mô hình hay từ việc có GCN trong thầy.

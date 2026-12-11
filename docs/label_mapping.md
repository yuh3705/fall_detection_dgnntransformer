# Ánh xạ nhãn SAFER-Activities

Mô hình học 3 nhóm: **ngã**, **ADL**, **bỏ qua**. SAFER có 36 lớp gốc (phần không xe lăn). Adapter giữ nguyên
nhãn gốc, chỉ gán lại hai trường hợp **theo ngữ cảnh**; `configs/label_map.yaml` gộp thành 3 nhóm.

## Quan sát từ dữ liệu

Một đoạn CSV thật (`apr_25_2023_fall_p005.csv`):

```
walk → stand → unstable → fall → bend → getting_up → walk ...
stand → sitting_down → sit_floor → lying_down → getting_up → unstable → walk ...
walk → unstable → fall → sit_floor → getting_up ...
```

- `unstable` **không phải lúc nào cũng dẫn tới ngã**: có lần vấp rồi đi tiếp.
- Sau `fall` không có một nhãn "nằm sau ngã" cố định: có thể là `bend`, `sit_floor`, `lie_down`...
- `sit_floor`, `lying_down` cũng xuất hiện khi người **chủ động** ngồi/nằm xuống sàn.

Vì vậy gộp theo tên lớp là không đủ; cần nhìn nhãn đứng trước/sau.

## Quy tắc

| Nhãn gốc | Điều kiện | Nhãn sau adapter | Nhóm | Lý do |
| --- | --- | --- | --- | --- |
| `fall` | | `fall` | **Ngã** | Chuyển động ngã (~1 s/đoạn) |
| `unstable` | Ngay trước `fall` | `unstable_pre_fall` | Bỏ qua | Giai đoạn mất thăng bằng dẫn tới ngã; cảnh báo sớm vài trăm ms không nên bị tính là sai, nhưng cũng không phải chuyển động ngã |
| `unstable` | Không dẫn tới ngã | `unstable` | ADL | Vấp rồi đứng vững: đúng là "không ngã", là mẫu ADL khó có giá trị |
| `lie_down`, `lying_down`, `sit_floor`, `bend` | Liên tiếp ngay sau `fall` | `post_fall_<nhãn>` | Bỏ qua | Trạng thái sau ngã: không phải ADL bình thường, cũng không phải chuyển động ngã |
| `lie_down`, `lying_down`, `sit_floor`, `bend` | Không đi sau `fall` | giữ nguyên | ADL | Chủ động nằm/ngồi sàn/cúi: chính là cặp dễ nhầm cần phân biệt |
| `mistake` | | `mistake` | Bỏ qua | Đoạn quay hỏng |
| Khoảng không có nhãn | Trước nhãn đầu, giữa các đoạn | | Bỏ qua | `unlabeled: ignore`; không biết người đang làm gì |
| Mọi lớp khác | | giữ nguyên | ADL | walk, stand, sit, getting_up, walk_cane, *_tremor, ... |

`getting_up` (đứng dậy) giữ là ADL kể cả sau ngã: lúc này người đã tự đứng lên; cảnh báo trong 2 giây sau ngã
vẫn được tính đúng nhờ dung sai đánh giá, cảnh báo muộn hơn nhiều là cảnh báo lặp hoặc sai.

## Lựa chọn có thể thử thêm (ablation nhỏ)

- Đưa `unstable_pre_fall` vào nhóm ngã → mô hình học phát hiện sớm hơn, đổi lại có thể báo nhầm khi vấp.
- Đưa các `post_fall_*` vào nhóm ngã → mô hình dễ học "nằm sàn = ngã", có thể tăng nhầm với chủ động nằm xuống.

Mỗi lựa chọn chỉ cần sửa `configs/label_map.yaml`, không phải chạy lại adapter hay trích pose.

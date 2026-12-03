# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (trọng số pretrained COCO, giữ cố định cho `baseline`, `round0`, `round1`, `round2`; cấu hình train 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp**: `30` ảnh test (trong đó 2 ảnh 0 box là `d19_139.jpg` và `d19_267.jpg`), tổng `113` box gồm **`car`: 90**, **`truck`: 11**, **`pedestrian`: 12**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Chạy `python tools/al.py init --seed 42` để chọn ngẫu nhiên có phân tầng đều qua các đoạn ghi trong `data/pool/images/`, đảm bảo hai ảnh cùng đoạn ghi cách nhau tối thiểu 3 giây. Mục tiêu là tập train ban đầu (20 ảnh: `41 car`, `5 truck`, `6 pedestrian`) có bối cảnh đa dạng (ngã tư, đường thẳng, bãi xe, ngược sáng, bóng râm) để model học nền tảng tốt trước khi sang Active Learning.
- **Quy ước tôi tự thêm khi gán nhãn**:
  - Xe nhà di động / RV cỡ lớn (`d19_272.jpg`) được gán là `truck` do kích thước và thân hộp tương đồng xe tải/chuyên dụng, không phải xe buýt chở khách công cộng.
  - Xe tải công trình lắp bảng đèn mũi tên cao trên thùng (`d19_137.jpg`) được gán là `truck` theo nhóm xe chuyên dụng.
  - Các vật bị ngược sáng hoặc che khuất chỉ gán khi còn nhận diện rõ lớp và đạt ngưỡng chiều cao ≥ 16 px; giữ nhất quán quy ước cho cả bộ test và 3 vòng train.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.621 | 0.827 | 0.717 | 0.768 | 0.844 | 0.334 | 0.685 |
| round0 | 20 | 0.666 | 0.841 | 0.796 | 0.818 | 0.921 | 0.426 | 0.649 |
| round1 | 35 | 0.723 | 0.886 | 0.823 | 0.853 | 0.923 | 0.469 | 0.778 |
| round2 | 50 | 0.720 | 0.858 | 0.805 | 0.831 | 0.916 | 0.521 | 0.722 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 10 / 0 / 5 / 12 | `d19_089.jpg` (`uncertainty = 0.9479`): ảnh ngược sáng rất mạnh kèm dãy nhiều xe đỗ chồng nhau trong bóng râm bên trái, khiến model phân vân khi tách từng xe và phân biệt xe bị che khuất. |
| round2 | 15 / 15 | 39 / 4 / 0 / 2 / 4 | `d19_264.jpg` (`uncertainty = 0.8344`): có rơ-moóc khung lưới tối màu ngay trước mặt (không gán theo guideline) và nhiều xe chồng nhau bên trái (sedan đen, pickup cắt ngang, xe tải phía sau), khiến model dễ phân vân giữa rơ-moóc và `truck`. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: Sau 2 vòng Active Learning (tổng 50 ảnh train), **mAP50 tăng từ `0.621` (baseline) lên `0.720` (`round2`, `+0.099`)** và đạt đỉnh `0.723` ở `round1` (`+0.102`). Cả Precision (`0.827 → 0.858`), Recall (`0.717 → 0.805`) và F1 (`0.768 → 0.831`) đều cải thiện rõ rệt so với baseline. Theo từng lớp từ `baseline` đến `round2`:
  - `car`: `0.844 → 0.916` (`+0.072`), TP tăng từ `69/90` lên `79/90`.
  - `truck`: `0.334 → 0.521` (`+0.187`), Precision tăng mạnh từ `0.400` lên `0.667` (FP giảm từ `9` xuống `2`).
  - `pedestrian`: `0.685 → 0.722` (`+0.037`, đạt đỉnh `0.778` ở `round1`), TP tăng từ `6/12` lên `8/12`.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất**: `truck` (`+0.187` AP50, tăng đều qua cả 3 vòng: `0.334 → 0.426 → 0.469 → 0.521`). Nguyên nhân là baseline COCO thường nhận nhầm pickup/xe buýt/rơ-moóc thành `truck` (FP = 9), nhưng sau khi được học đúng định nghĩa `truck` của guideline (đặc biệt thêm 4 box `truck` chất lượng ở `round2`), FP giảm mạnh xuống còn 2.
  - **Kém nhất (tuy vẫn là lớp khó nhất)**: `truck` vẫn có AP50 thấp nhất (`0.521`, Recall chỉ `0.364`, FN = `7/11`) do số mẫu train quá ít (tổng 50 ảnh chỉ có `11` box `truck`: `5 + 2 + 4`) và đa dạng hình dáng (box truck, van hàng thân kín, pickup lắp thùng đồ nghề). Trong khi đó `pedestrian` giảm nhẹ ở `round2` (`0.778 → 0.722`) vì 15 ảnh `round2` không chứa thêm box `pedestrian` nào (`0` box), làm tăng độ lệch lớp so với `car`.
- **Lỗi theo ID ảnh (trên kết quả `round2`)**:
  - **Ví dụ bỏ sót (FN)**: `d19_042.jpg` — model bỏ sót 1 `pedestrian` (cao 30 px, đứng cạnh biển STOP trên vỉa hè phải) và 1 `truck` (cao 22 px ở xa). *Giả thuyết*: người đi bộ đứng trong vùng bóng râm đậm, độ tương phản thấp với thân cây phía sau; đồng thời toàn bộ tập train chỉ có `11` box `pedestrian` (`6 + 5 + 0`), chưa đủ đa dạng điều kiện ánh sáng tối. Ngoài ra ở `d19_170.jpg`, model bỏ sót các xe đỗ bị tán cây/bụi rậm che một phần bên lề phải.
  - **Ví dụ nhận nhầm (FP)**:
    - `d19_070.jpg` — model dự đoán `car` (`conf = 0.65`, IoU `0.93`) lên chiếc pickup lắp thùng đồ nghề chuyên dụng cao hơn cabin (nhãn test là `truck`). *Giả thuyết*: phần đầu xe giống hệt xe bán tải (`car`) nên model thiên về lớp chiếm đa số (`car` có `146` box train so với `11` box `truck`).
    - `d19_253.jpg` — model dự đoán `pedestrian` (`conf = 0.56`) lên người đang đạp xe đạp vàng ở mép phải (guideline không gán người ngồi trên yên xe đạp). *Giả thuyết*: trọng số COCO gốc gán `person` cho cả người đi xe đạp, còn tập train 50 ảnh thiếu ví dụ âm (negative) về người đi xe đạp để model sửa thói quen cũ.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ảnh vòng 0 được chọn trải đều các đoạn ghi nên gồm nhiều cảnh thoáng, ít vật chồng chéo (có 3 ảnh 0 box).
  - Ngược lại, ảnh model chọn ở vòng 1 và vòng 2 tập trung rõ rệt vào **các ca khó**: cảnh đông xe xếp hàng chồng nhau, ngược sáng mạnh (`d19_089.jpg`), rơ-moóc che xe kéo (`d19_264.jpg`), hoặc xe có hình dáng giao thoa giữa `car` và `truck`. Đồng thời, số lượng chỉnh sửa pre-label giảm rõ rệt từ vòng 1 (27 thao tác: 10 chỉnh, 5 thêm, 12 xóa) xuống vòng 2 (10 thao tác: 4 chỉnh, 2 thêm, 4 xóa), cho thấy pre-label ngày càng chính xác hơn.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả**:
  - Kích thước mẫu rất nhỏ, đặc biệt `truck` chỉ có `11` box và `pedestrian` chỉ có `12` box — chỉ cần đoán đúng hoặc lệch thêm 1 box đã làm AP50 dao động khoảng `5–8%`, nên mức chênh nhỏ giữa `round1` (`0.723`) và `round2` (`0.720`) có thể bị nhiễu thống kê chứ chưa chắc là model tệ đi.
  - Chỉ đến từ 3 đoạn ghi ban ngày nên chưa phản ánh được khả năng tổng quát hóa ở điều kiện khác (trời tối, mưa, góc camera khác — *domain gap*).
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng sau **`round2`** (50 ảnh train) vì đã hoàn thành đủ 2 vòng Active Learning theo yêu cầu bài lab và `mAP50` có dấu hiệu chững lại (`0.723 → 0.720`) do `round2` không bổ sung thêm mẫu `pedestrian`.
  - Nếu có thêm 2 giờ, tôi sẽ: (1) chạy thêm `round3` kết hợp ưu tiên chọn ảnh chứa lớp thiểu số (`truck`, `pedestrian`) và các ca khó như người đi xe đạp/xe buýt để giảm FP; (2) mở rộng bộ test thêm ảnh từ nhiều đoạn ghi và điều kiện ánh sáng khác nhau để đo ổn định hơn; (3) thử nghiệm tinh chỉnh siêu tham số (ví dụ giảm `freeze` để fine-tune sâu hơn khi dữ liệu lớn hơn) trên tập validation tách riêng, tuyệt đối không dùng bộ test để chọn cấu hình.

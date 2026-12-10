# Protocol đánh giá (S03)

- **Trạng thái:** Chờ thầy xác nhận. Sau khi xác nhận, mọi thay đổi ghi vào mục 9 kèm ngày và lý do.
- **Phiên bản:** v0.1, 07/12/2026
- **Code:** `data/soccernet_jersey.py` (đọc dữ liệu, tách val), `eval/metrics.py` (metric), `tests/test_metrics.py`, `tests/test_soccernet_jersey.py`
- **Nguồn:** R08 mục 8 (cách chấm SoccerNet 2023), README `SoccerNet/sn-jersey` (định dạng nộp), `helpers.evaluate_results` trong code của R06, số liệu EDA ở `reports/S03_eda.md`

## 1. Tóm tắt

| Mục                      | Quy định                                                                                                  |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Metric chính (SoccerNet) | Tracklet accuracy, Tracklet thiếu dự đoán tính là −1                                                      |
| Metric chính (Hockey)    | Image accuracy trên `jersey_number_dataset/test` (486 ảnh)                                                |
| Tập chọn mô hình         | Val tách từ SoccerNet train theo tracklet: 1.142 train / 285 val (`data/splits/soccernet_val_seed0.json`) |
| Tập báo cáo              | SoccerNet test (1.211 tracklet)                                                                           |
| Số seed                  | 3 (0, 1, 2), báo cáo trung bình ± độ lệch chuẩn                                                           |
| Khoảng tin cậy           | Bootstrap 95% theo tracklet, 10.000 lần lấy mẫu                                                           |
| So sánh hai mô hình      | Bootstrap theo cặp cho hiệu accuracy, McNemar chính xác                                                   |

## 2. Dữ liệu và split

### 2.1 SoccerNet Jersey 2023

| Split         | Tracklet |   Frame | Label       | Dùng để                             |
| ------------- | -------: | ------: | ----------- | ----------------------------------- |
| train → train |    1.142 | 583.977 | có          | train                               |
| train → val   |      285 | 149.024 | có          | checkpoint, hyperparameters, ngưỡng |
| test          |    1.211 | 564.547 | có          | final report                        |
| challenge     |    1.426 | 748.666 | ẩn (EvalAI) | custom                              |

**Cách tách val** (`make_val_split`, val_frac = 0,2, seed = 0):
1. Nhóm tracklet theo label (kể cả −1).
2. Trong mỗi nhóm có n tracklet, xáo trộn với seed 0 và đưa round(0,2·n) tracklet vào val. Nhóm chỉ có 1 tracklet giữ ở train để train thấy mọi class
3. Mọi frame của một tracklet nằm train hoặc val; `assert_disjoint` kiểm tra mỗi lần đọc split.

Results: −1 chiếm 28,2% train và 28,4% val; mọi class ở val đều có ở train.

### 2.2 Hockey (R06)

Dùng nguyên split của tác giả: `legibility_dataset/{train,val,test}` và `jersey_number_dataset/{train,val,test}`. Đọc theo file label `<split>_gt.txt`, không quét thư mục. Bỏ dòng thiếu label ở `legibility_dataset/val/val_gt.txt`

## 3. Label −1 (không đọc được)

- Trong ground truth SoccerNet, −1 nghĩa là số áo không thấy ở bất kỳ frame nào của tracklet.
- Mô hình được phép trả −1 (từ chối). Ngưỡng từ chối chọn trên val.
- Khi train bộ nhận dạng ở mức frame, có thể bỏ tracklet −1 (`drop_illegible=True`) hoặc dùng chúng làm mẫu âm cho nhánh legibility.

## 4. Định nghĩa metric

Ký hiệu: G là tập tracklet trong ground truth của split đang chấm, $y_t$ là label, $\hat{y}_t$ là dự đoán (−1 nếu không có).

### 4.1 Tracklet accuracy (metric chính, SoccerNet)

$$\mathrm{Acc} = \frac{1}{|G|} \sum_{t \in G} \mathbb{1}[\hat{y}_t = y_t]$$

- So sánh theo số nguyên: "07" và 7 là một số.
- Dự đoán cho id không có trong G bị bỏ qua; tracklet trong G không có dự đoán tính là −1.
- File dự đoán: JSON phẳng `{"<tracklet_id>": <int>}`, giống định dạng nộp của sn-jersey.
- Hàm: `eval.metrics.tracklet_accuracy(preds, gt)`.

### 4.2 Metric phụ ở mức tracklet (`tracklet_report`)

| Metric                      | Định nghĩa                                         | Dùng để                             |
| --------------------------- | -------------------------------------------------- | ----------------------------------- |
| legible_accuracy            | Acc trên tracklet $y_t \ne -1$                     | tách lỗi đọc số khỏi lỗi legibility |
| illegible_accuracy          | tỷ lệ tracklet $y_t = -1$ được đoán −1             |                                     |
| legibility P / R / F1       | bài toán nhị phân "có số hay không", dương = có số | so nhánh legibility                 |
| legible_wrong_number        | có số, đoán một số khác                            | lỗi nhận dạng thuần                 |
| legible_predicted_illegible | có số, đoán −1                                     | lỗi từ chối sai                     |
| illegible_predicted_number  | −1, đoán một số                                    | lỗi ảo giác                         |

### 4.3 Frame accuracy (metric phụ, SoccerNet)

SoccerNet chỉ có label theo tracklet, không có label frame. Dự án định nghĩa:

$$\mathrm{FrameAcc} = \frac{\sum_{t \in G,\, y_t \ne -1} \sum_{f \in t} \mathbb{1}[\hat{y}_f = y_t]}{\sum_{t \in G,\, y_t \ne -1} |t|}$$

- Mỗi frame mượn label của tracklet. Chỉ tính trên tracklet có số, vì ở tracklet −1 "đúng" chỉ có nghĩa là đoán −1.
- Nhiều frame không thấy số mà vẫn mang label số, phụ thuộc mạnh vào số frame không đọc được trong tracklet. Chỉ dùng để so các mô hình với nhau trên cùng tập frame, không so với số frame accuracy của bài khác.
- Khi so H1 (rectification) cần frame accuracy chặt hơn: dùng tập frame gán tay ở S06 (200 lỗi) hoặc chỉ các frame mà legibility filter giữ lại, và ghi rõ tập nào.
- Hàm: `eval.metrics.frame_accuracy(frame_preds, gt, legible_only=True)`.

### 4.4 Oracle-frame accuracy (cho G1)

Tracklet đúng nếu **ít nhất một** frame của nó được đoán đúng (tracklet −1 đúng nếu có frame đoán −1). Đây là trần của mọi cách tổng hợp trên cùng các dự đoán frame; khoảng cách giữa oracle và accuracy sau vote cho biết tổng hợp thời gian còn bao nhiêu chỗ để cải thiện. Hàm: `oracle_tracklet_accuracy`.

### 4.5 Hockey

- Image accuracy trên `jersey_number_dataset/test`: mỗi ảnh crop số có label riêng (`image_accuracy`).
- Legibility: accuracy và F1 trên `legibility_dataset/test`.

## 5. Tập con báo cáo thêm

### 5.1 Tracklet quả bóng

EDA phát hiện các tracklet rất nhỏ (đường chéo median < 40 px) là **quả bóng**, không phải cầu thủ, nhưng mang label số áo, chủ yếu là 1 (đôi khi 2): ở train, 57/72 tracklet label 1 là tracklet nhỏ; ở test 49/58. Một số tracklet nhỏ label −1 là cầu thủ ở rất xa (số chi tiết ở `reports/S03_eda.md`). R06 phát hiện bóng và gán label 1; R07 bỏ các tracklet này khỏi train.

Quy định:
- Metric chính vẫn tính **mọi** tracklet, để so được với R05–R08.
- Báo cáo thêm accuracy trên tập **"cầu thủ"** = bỏ các tracklet trong `data/splits/soccernet_small_tracklets.json` (luật cố định: median kích thước trên 8 frame cách đều, đường chéo < 40 px). Luật này chốt trước khi chạy mô hình và không chỉnh theo kết quả.
- Mô hình được dùng luật kích thước để đoán 1 cho tracklet nhỏ (như R06), nhưng phải ghi rõ trong bảng kết quả.

### 5.2 Theo độ phân giải (cho H3)

Chia tracklet test theo tứ phân vị chiều cao crop (median trên 8 frame): ngưỡng 87, 106, 126 px. Ngưỡng tính từ test một lần ở S03 và cố định.

## 6. Thống kê

- **Seed:** mỗi cấu hình chạy seed 0, 1, 2 (`utils/seed.py`). Bảng chính báo cáo trung bình ± độ lệch chuẩn của 3 seed.
- **CI một mô hình:** bootstrap percentile 95%, lấy mẫu lại theo tracklet, 10.000 lần, seed bootstrap 0 (`bootstrap_ci`). Tính cho từng seed; bảng báo cáo CI của seed có accuracy trung vị.
- **So sánh hai mô hình (G2):** với từng seed i, bootstrap theo cặp hiệu accuracy (mô hình đề xuất − baseline) trên cùng tracklet test (`paired_bootstrap_ci`). G2 đạt khi hiệu trung bình 3 seed ≥ 2,0 điểm và CI 95% của cả ba seed không chứa 0.
- **McNemar:** kiểm định chính xác (binomial hai phía) trên các tracklet bất đồng (`mcnemar_exact`), báo cáo p-value cho từng cặp seed.

## 7. So sánh với số đã công bố

Chỉ đặt cạnh nhau những số cùng split và cùng metric. Bảng SOTA tách "số tự tái lập" và "số trích".

| Nguồn | Test | Challenge | Ghi chú protocol |
|---|---:|---:|---|
| R05 Balaji 2023 | 68,53 | 73,77 | val 286 tracklet tách từ train |
| R06 Koshkina 2024 | 87,45 | 79,31 | số trích từ Bảng 6 của R07 |
| R07 Grad 2025 (chỉ dữ liệu công khai) | 86,37 | 83,52 | test dùng làm tập validation |
| R07 Grad 2025 (dữ liệu riêng 200M) | 85,46 | 85,62 | |
| R08 đội thắng 2023 | – | 92,85 | ensemble, không công bố số test |

## 8. Kỷ luật chạy thí nghiệm

1. Protocol này khóa trước khi chạy baseline (S04). Sửa protocol thì ghi mục 9.
2. Mọi lựa chọn dựa trên val. Test chạy một lần cho mỗi cấu hình cuối; lần chạy test được ghi vào `reports/logs/`.
3. Mỗi kết quả lưu file dự đoán JSON theo tracklet (và theo frame nếu có) để tính lại mọi metric mà không cần chạy lại mô hình.
4. Nộp challenge (EvalAI) chỉ cho cấu hình cuối, nếu còn mở.

## 9. Lịch sử thay đổi

| Ngày | Phiên bản | Thay đổi | Lý do |
|---|---|---|---|
| 07/12/2026 | v0.1 | Bản đầu | S03 |

## 10. Cần thầy review

1. Tách val 20% theo tracklet, phân tầng theo label, seed 0 (mục 2.1), chấp nhận hạn chế không tách được theo trận.
2. Báo cáo thêm tập "cầu thủ" bỏ tracklet quả bóng (mục 5.1), và cho phép mô hình dùng luật kích thước nếu ghi rõ.
3. Định nghĩa frame accuracy theo label yếu (mục 4.3).
4. Tiêu chí G2 tính theo từng seed như mục 6.
5. Có nộp challenge lên EvalAI không.

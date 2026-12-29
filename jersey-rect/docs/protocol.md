# Protocol đánh giá (S03)

- **Trạng thái:** v1.2, thầy đã xác nhận cách tách val và định nghĩa oracle (bình luận trên PR #30 ngày 22/12/2026, ghi ở mục 10). Từ v1.0, mọi thay đổi ghi vào mục 9 kèm ngày và lý do.
- **Phiên bản:** v1.2, 29/12/2026 (v0.1: 07/12/2026, v0.2: 20/12/2026, v1.0: 21/12/2026, v1.1: 25/12/2026)
- **Code:** `data/soccernet_jersey.py` (đọc dữ liệu, tách val), `eval/metrics.py` (metric), `tests/test_metrics.py`, `tests/test_soccernet_jersey.py`
- **Nguồn:** R08 mục 8 (cách chấm SoccerNet 2023), README `SoccerNet/sn-jersey` (định dạng nộp), `helpers.evaluate_results` trong code của R06, số liệu EDA ở `reports/S03_eda.md`

## 1. Tóm tắt

| Mục                      | Quy định                                                                                                  |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Metric chính (SoccerNet) | Tracklet accuracy, Tracklet thiếu dự đoán tính là −1                                                      |
| Metric chính (Hockey)    | Image accuracy trên `jersey_number_dataset/test` (486 ảnh)                                                |
| Tập chọn mô hình         | Val tách từ SoccerNet train theo khối 100 id liên tiếp: 1.127 train / 300 val (`data/splits/soccernet_val_block100_seed0.json`) |
| Tập báo cáo              | SoccerNet test (1.211 tracklet)                                                                           |
| Số seed                  | 3 (0, 1, 2), báo cáo trung bình ± độ lệch chuẩn                                                           |
| Khoảng tin cậy           | Bootstrap 95% theo tracklet, 10.000 lần lấy mẫu                                                           |
| So sánh hai mô hình      | Bootstrap theo cặp cho hiệu accuracy, McNemar chính xác                                                   |

## 2. Dữ liệu và split

### 2.1 SoccerNet Jersey 2023

| Split         | Tracklet |   Frame | Label       | Dùng để                             |
| ------------- | -------: | ------: | ----------- | ----------------------------------- |
| train → train |    1.127 | 574.448 | có          | train                               |
| train → val   |      300 | 158.553 | có          | checkpoint, hyperparameters, ngưỡng |
| test          |    1.211 | 564.547 | có          | final report                        |
| challenge     |    1.426 | 748.666 | ẩn (EvalAI) | custom                              |

**Id tracklet đi theo thứ tự clip** (`reports/S03_eda.md` mục 4, notebook mục 4):
- Mỗi clip tracking có một tracklet quả bóng; các tracklet bóng cách nhau median 22 id (train và test), tức mỗi khoảng 22 id liên tiếp là một clip.
- Độ giống màu (histogram màu, hệ số Bhattacharyya) giữa hai tracklet giảm dần theo khoảng cách id: 0,80 khi cách 1 id, 0,71 khi cách 50, 0,64 khi cách 200, so với 0,59 cho cặp ngẫu nhiên (train). Tracklet gần nhau về id thường cùng clip, và có lẽ cùng trận.

**Cách tách val** (từ v0.2; `make_block_val_split`, block_size = 100, val_frac = 0,2, seed = 0):
1. Sắp id theo số, chia thành các khối 100 id liên tiếp (khoảng 4–5 clip).
2. Xáo thứ tự khối với seed 0, lấy khối cho tới khi val có ít nhất round(0,2 · 1.427) = 285 tracklet. Kết quả: 3 khối, 300 tracklet.
3. `assert_disjoint` kiểm tra mỗi lần đọc split.

**Để tái tạo:** id tracklet train liên tục từ 0 đến 1.426. Với seed 0, val gồm đúng ba khối **id 100–199, 900–999 và 1000–1099**; train là 1.127 id còn lại. Danh sách id nằm trong `data/splits/soccernet_val_block100_seed0.json` (trường `meta` ghi block_size, val_frac, seed). Chạy lại `python -m data.soccernet_jersey` sinh lại đúng file này; `test_default_split_reproducible` trong `tests/test_soccernet_jersey.py` kiểm tra file đã commit khớp với hàm và đúng ba khối trên.

**Phân bố label sau khi tách** (notebook mục 5; split không còn phân tầng theo label nên phải kiểm riêng):

| Tập | Tracklet | −1 | 1 chữ số | 2 chữ số | Số lớp | 10 lớp nhiều nhất chiếm (trên tracklet có số) |
|---|---:|---:|---:|---:|---:|---:|
| train (sau tách) | 1.127 | 325 (28,8%) | 313 (27,8%) | 489 (43,4%) | 44 | 55,6% |
| val | 300 | 78 (26,0%) | 85 (28,3%) | 137 (45,7%) | 35 | 56,3% |
| test | 1.211 | 355 (29,3%) | 248 (20,5%) | 608 (50,2%) | 48 | 53,2% |

- Mọi lớp ở val đều có ở train. 9 lớp chỉ có ở train: 16, 19, 21, 32, 38, 56, 62, 75, 93.
- **17 lớp có ở test nhưng không có ở val**, gồm 84 tracklet test (6,9%): 12, 16, 21, 32, 38, 43, 45, 53, 56, 59, 60, 62, 69, 76, 78, 93, 99. Lớp lớn nhất là 16 (27 tracklet test), 93 (16), 62 (13), 32 (7), 59 (6); 12 lớp còn lại mỗi lớp 1–3 tracklet. Trong 17 lớp này, 10 lớp (16 tracklet) không có ở cả thư mục train nên mô hình không học được; 7 lớp còn lại (68 tracklet) có ở train nhưng val không đo được.
- Hệ quả: accuracy trên val không phản ánh các lớp 16, 62, 93, 32. Đây là thêm một lý do để S04 báo chênh lệch val–test. Bảng đủ theo từng lớp nằm ở notebook mục 5.

Kết quả: −1 chiếm 28,8% train và 26,0% val; mọi lớp ở val đều có ở train (9 lớp hiếm chỉ có ở train). Kích thước khối và seed chốt trước khi chạy mô hình, chỉ dựa trên thống kê label và độ giống màu, không dựa trên kết quả mô hình. Bảng thử khối 25, 50, 100, 143, 285 với seed 0, 1, 2 nằm ở notebook mục 5. Với seed 0: khối 25 và 50 chỉ giảm tỷ lệ gần trùng xuống 59,6% và 68,0%; khối 100 còn 38,0%; khối 143 và 285 giảm thêm (21,0% và 9,8%) nhưng val chỉ còn 23 và 26 lớp (so với 35 ở khối 100). Tỷ lệ này dao động mạnh theo seed (khối 100: 38,0%, 41,6%, 60,0% với seed 0, 1, 2). Seed 0 là seed mặc định của dự án và giữ cố định; cần ghi nhận rằng seed 0 cũng là seed cho tỷ lệ thấp nhất ở khối 100.

So với v0.1 (phân tầng theo label, giữ ở `data/splits/soccernet_val_seed0.json` để đối chiếu): tỷ lệ tracklet val có một tracklet train gần trùng (độ giống > 0,95) giảm từ 68,8% xuống 38,0%.

**Hạn chế:** vẫn còn **38,0% tracklet val gần trùng một tracklet train**, và SoccerNet không cho id trận nên cùng một cầu thủ có thể nằm ở cả train và val. Val vì vậy có thể lạc quan. **Val chỉ dùng để chọn cấu hình (checkpoint, hyperparameter, ngưỡng); không báo accuracy val như kết quả** trong bảng hay bài báo. Kết quả báo cáo luôn là test; S04 báo cáo chênh lệch accuracy giữa val và test để đo mức này.

### 2.2 Hockey (R06)

Dùng nguyên split của tác giả: `legibility_dataset/{train,val,test}` và `jersey_number_dataset/{train,val,test}`. Đọc theo file label `<split>_gt.txt`, không quét thư mục. Bỏ dòng thiếu label ở `legibility_dataset/val/val_gt.txt`

## 3. Label −1 (không đọc được)

- Trong ground truth SoccerNet, −1 nghĩa là số áo không thấy ở bất kỳ frame nào của tracklet.
- Mô hình được phép trả −1 (từ chối). Ngưỡng từ chối chọn trên val. Vì val chưa tách theo trận, ngưỡng có thể hơi tự tin; S04 so accuracy val với test (cả legible_accuracy và illegible_accuracy) để đo mức lệch.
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

**Vấn đề của bản v0.1.** Định nghĩa cũ tính tracklet đúng nếu có ít nhất một frame (trong mọi frame) đoán đúng. Tracklet có median 490 frame (test; train 544), label chỉ có khoảng 50 giá trị, nên một mô hình đoán gần như ngẫu nhiên vẫn trúng label ở một frame nào đó; tracklet −1 chỉ cần một frame đoán −1. Oracle bị thổi phồng, và khoảng cách oracle − vote không còn đo được tổng hợp thời gian còn bao nhiêu chỗ cải thiện. Ví dụ trong `tests/test_metrics.py`: dự đoán ngẫu nhiên trong 50 lớp, 300 tracklet × 40 frame, cho oracle khoảng 56% dù dự đoán không mang thông tin gì; mốc null cũng khoảng 55%, nên headroom gần 0 (`test_oracle_null_uninformative_matches_null`).

**Đây là cận trên, không phải accuracy.** Oracle là cận trên của mọi cách tổng hợp, chỉ trên các frame qua legibility filter, và dùng label thật để chọn frame. Vì vậy:
- Không so trực tiếp oracle với accuracy đầu cuối (của mình hay của bài khác), và không đặt oracle vào bảng kết quả chính.
- Oracle **luôn báo kèm mốc null xáo trộn** (bước 3 dưới đây). Không báo oracle một mình.

**Định nghĩa** (từ v0.2; `eval.metrics.oracle_report(frame_preds, gt, keep, n_null, seed)`):

1. **Chỉ xét frame qua legibility filter.** `keep` là quyết định của legibility filter cho từng frame (ngưỡng chọn trên val). Gọi $K_t$ là tập dự đoán của các frame được giữ trong tracklet $t$.
2. **Tracklet có số** ($y_t \ne -1$): đúng nếu $y_t \in K_t$; không còn frame nào thì sai.
   **Tracklet −1:** đúng nếu $K_t = \varnothing$ (filter bỏ hết, pipeline sẽ trả −1) hoặc $-1 \in K_t$.
3. **Mốc null.** Xáo trộn ngẫu nhiên dự đoán giữa mọi frame đã giữ (số frame của mỗi tracklet không đổi), tính lại oracle; lặp 200 lần (seed 0), lấy trung bình và phân vị 95%. Một bộ dự đoán không mang thông tin về tracklet cho oracle ≈ null.
4. **Báo cáo riêng** cho tracklet có số và tracklet −1: oracle, null, và $\text{headroom} = \text{oracle}_{\text{có số}} - \text{null}_{\text{có số}}$. Chỉ phần headroom mới dùng để nói tổng hợp thời gian còn bao nhiêu chỗ cải thiện.

Báo cáo cho G1 gồm: accuracy sau vote (đặt riêng, là kết quả thật), oracle kèm null và headroom (trên tracklet có số), số frame được giữ. Nếu oracle không vượt phân vị 95% của null thì không kết luận gì từ oracle.

### 4.5 Hockey

- Image accuracy trên `jersey_number_dataset/test`: mỗi ảnh crop số có label riêng (`image_accuracy`).
- Legibility: accuracy và F1 trên `legibility_dataset/test`.

## 5. Tập con báo cáo thêm

### 5.1 Tập "bỏ tracklet nhỏ"

EDA phát hiện phần lớn tracklet rất nhỏ (đường chéo median < 40 px) là **quả bóng**, không phải cầu thủ, nhưng mang label số áo, chủ yếu là 1 (đôi khi 2): ở train, 57/72 tracklet label 1 là tracklet nhỏ; ở test 49/58. Một số tracklet nhỏ label −1 là cầu thủ ở rất xa (số chi tiết ở `reports/S03_eda.md`). R06 phát hiện bóng theo kích thước trung bình của ảnh bóng trong train (R06 mục 3.2.2); R07 bỏ các tracklet này khỏi train hoặc gán label 1 khi suy luận.

Quy định:
- Metric chính vẫn tính **mọi** tracklet, để so được với R05–R08.
- Báo cáo thêm accuracy trên tập **"bỏ tracklet nhỏ"** = bỏ các tracklet trong `data/splits/soccernet_small_tracklets.json` (luật cố định: median kích thước trên 8 frame cách đều, đường chéo < 40 px). Ngưỡng 40 px lấy từ R07 (mục 3.1.1: tracklet có đường chéo trung bình nhỏ hơn 40 px bị loại khỏi train hoặc gán label 1 khi suy luận, vì thường là box của quả bóng); dự án dùng median trên 8 frame thay cho trung bình trên mọi frame. Luật này chốt trước khi chạy mô hình và không chỉnh theo kết quả.
- Ngưỡng 40 px chốt **dựa trên train** (notebook mục 3): cả 70 tracklet nhỏ mang label 1 hoặc 2 ở train đều có đường chéo dưới 35 px; từ 35 đến 60 px không có tracklet nào mang label 1 hoặc 2. Test chỉ dùng để báo số lượng (64 tracklet).
- Không gọi tập này là "cầu thủ", vì trong nhóm bị bỏ có cả tracklet label −1 là cầu thủ ở xa (13 ở train, 6 ở test).
- Mô hình được dùng luật kích thước để đoán 1 cho tracklet nhỏ (như R06), nhưng phải ghi rõ trong bảng kết quả.

### 5.2 Theo độ phân giải (cho H3)

Chia tracklet theo chiều cao crop (median trên 8 frame) với ba ngưỡng **78,5 / 96,5 / 113,5 px**. Đây là tứ phân vị tính trên toàn bộ thư mục train (1.427 tracklet), cố định từ v1.0 và áp nguyên cho test, nên không có lựa chọn thiết kế nào dựa vào test. Vì crop ở test cao hơn train, bốn nhóm ở test không bằng nhau:

| Nhóm | Chiều cao h (px) | Tracklet test | Tỷ lệ −1 ở test |
|---|---|---:|---:|
| 1 (nhỏ nhất) | h < 78,5 | 195 | 44,1% |
| 2 | 78,5 ≤ h < 96,5 | 247 | 42,1% |
| 3 | 96,5 ≤ h < 113,5 | 293 | 26,6% |
| 4 (lớn nhất) | h ≥ 113,5 | 476 | 18,3% |

Các nhóm chỉ dùng để mô tả kết quả, không dùng để chọn mô hình, ngưỡng hay cấu hình.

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
| R06 Koshkina 2024 | 87,45 | 79,31 | nguồn chính: R06 Bảng 9; R07 Bảng 6 trích lại cùng số |
| R07 Grad 2025 (chỉ dữ liệu công khai) | 86,37 | 83,52 | test dùng làm tập validation |
| R07 Grad 2025 (dữ liệu riêng 200M) | 85,46 | 85,62 | |
| R08 đội thắng 2023 | – | 92,85 | ensemble, không công bố số test |

## 8. Kỷ luật chạy thí nghiệm

1. Protocol này khóa trước khi chạy baseline (S04). Sửa protocol thì ghi mục 9.
2. Mọi lựa chọn dựa trên val. Test chạy một lần cho mỗi cấu hình cuối; lần chạy test được ghi vào `reports/logs/`. Baseline 1 có hai cấu hình, mỗi cấu hình chạy test một lần: `baseline1` (giữ nguyên code tác giả, số tái lập) và `baseline1_fixed` (chỉ sửa lỗi bbox dùng chung ở khâu pose).
3. Mỗi kết quả lưu file dự đoán JSON theo tracklet (và theo frame nếu có) để tính lại mọi metric mà không cần chạy lại mô hình. File được commit ở `results/predictions/`.
4. Nộp challenge (EvalAI) chỉ cho cấu hình cuối, nếu còn mở.

## 9. Lịch sử thay đổi

| Ngày | Phiên bản | Thay đổi | Lý do |
|---|---|---|---|
| 07/12/2026 | v0.1 | Bản đầu | S03 |
| 20/12/2026 | v0.2 | Mục 4.4: oracle chỉ tính trên frame qua legibility filter, thêm mốc null xáo trộn, báo riêng tracklet có số / −1. Mục 2.1: tách val theo khối 100 id (1.127 / 300) thay cho phân tầng theo label. Mục 3: đo chênh lệch val–test ở S04. Mục 5.1, 5.2, 7: ghi nguồn ngưỡng 40 px (R07), ba ngưỡng độ phân giải chỉ để mô tả, nguồn chính của số R06 | Góp ý của thầy trên PR #30 |
| 21/12/2026 | v1.0 | Mục 5.1: chốt 40 px dựa trên train, đổi tên tập "cầu thủ" thành "bỏ tracklet nhỏ". Mục 5.2: tính lại ngưỡng chiều cao trên train (78,5 / 96,5 / 113,5 px) thay cho ngưỡng tính trên test (87 / 106 / 126 px). Mục 2.1: ghi rõ hạn chế cùng cầu thủ và val chỉ để chọn cấu hình | Bình luận của thầy trên PR #30 ngày 12/12/2026 |
| 25/12/2026 | v1.1 | Mục 2.1: thêm seed và danh sách khối id của val, bảng phân bố label train / val / test, 17 lớp có ở test mà val không có; ghi rõ 38,0% val gần trùng train nên val không báo như kết quả. Mục 4.4: oracle là cận trên trên frame qua legibility filter, không so với accuracy đầu cuối, luôn báo kèm mốc null. Mục 10: ghi thầy đã xác nhận | Bình luận của thầy trên PR #30 ngày 22/12/2026 |
| 29/12/2026 | v1.2 | Mục 8.2: thêm cấu hình `baseline1_fixed`, chạy test một lần dù val tăng hay giảm; số của `baseline1` giữ nguyên. Mục 8.3: ghi nơi commit file dự đoán. Cấu hình này được thêm sau khi đã có kết quả test của `baseline1` và Baseline 2 | Góp ý của thầy trên PR #32 |

**Thầy trả lời các câu hỏi của v0.1 (bình luận PR #30 ngày 12/12/2026 và góp ý gửi sau đó):**
1. Tách val: đồng ý 20% theo tracklet, seed 0, ghi rõ hạn chế cùng cầu thủ; val chỉ dùng để chọn cấu hình. Góp ý sau yêu cầu kiểm tra id có theo trận không và nếu có thì tách theo khối id. → Id đi theo thứ tự clip, nên tách theo khối id thay cho phân tầng theo label (mục 2.1).
2. Tracklet quả bóng: đồng ý báo cáo thêm tập bỏ tracklet nhỏ; chốt 40 px dựa trên train, test chỉ để báo số lượng; gọi là "bỏ tracklet nhỏ". Metric chính vẫn tính mọi tracklet, luật kích thước được dùng nếu ghi rõ trong bảng (mục 5.1).
3. Frame accuracy: đồng ý định nghĩa theo label yếu, chỉ để so nội bộ (mục 4.3).
4. G2: đồng ý tiêu chí theo từng seed (mục 6). Ở S05 tính trước độ rộng CI kỳ vọng từ số tracklet bất đồng giữa hai baseline.
5. EvalAI: có nộp, chỉ cho cấu hình cuối, nếu còn mở (mục 8). Đây là số sạch nhất để so với R07, vì R07 dùng test để chọn mô hình.

## 10. Thầy đã xác nhận (bình luận trên PR #30 ngày 22/12/2026)

1. **Tách val theo khối 100 id:** đồng ý, vì id đi theo thứ tự clip thì tách theo tracklet sẽ để cùng clip ở cả train và val. Bổ sung theo yêu cầu: bảng phân bố label và số lớp test có mà val không có, ghi rõ 38,0% gần trùng, seed và danh sách khối id (mục 2.1).
2. **Oracle mới:** đồng ý, kèm ghi chú oracle là cận trên, không so trực tiếp với accuracy đầu cuối, luôn báo kèm mốc null xáo trộn (mục 4.4).

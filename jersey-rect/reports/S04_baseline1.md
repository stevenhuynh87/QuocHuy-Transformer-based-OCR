# S04: Baseline 1, pipeline Koshkina & Elder (R06)

- **Trạng thái:** xong. Val chạy ngày 25/12/2026; test chạy một lần, từ 22:05 ngày 25/12 đến 07:03 ngày 26/12/2026.
- **Code:** `baselines/koshkina_wrapper.py`, `baselines/koshkina_stages.py`, `baselines/score_baseline1.py`, `configs/baseline1.yaml`, `scripts/run_baseline.sh`
- **Protocol:** `docs/protocol.md` v1.1

## 1. Kết quả chính (SoccerNet test, 1.211 tracklet)

| Mục | Giá trị |
|---|---|
| Tracklet accuracy, trung bình ± std của 3 seed | **86,71 ± 0,00%** |
| CI 95% (bootstrap 10.000 lần) | 84,81–88,60% |
| Paper R06 | 87,45% |
| Chênh lệch so với paper (mục tiêu trong ±3 điểm) | **−0,74 điểm, đạt** |
Mô hình có dùng luật kích thước để đoán 1 cho tracklet nhỏ (quả bóng), như code gốc.

## 2. Cách chạy

Các bước: lọc bóng theo kích thước → đặc trưng Centroid-ReID → lọc ngoại lai Gauss (N = 3,5, K = 3) → legibility ResNet34 (ngưỡng 0,5) → ViTPose-H → crop thân → PARSeq → bỏ phiếu có trọng số.

- Weights và tham số là của tác giả (commit `007d54e`). Không huấn luyện, không tune tham số nào trên val.
- Wrapper gọi thẳng hàm của tác giả, chỉ chia tracklet thành lượt 50 để chạy tiếp được khi bị ngắt.
- Khác bản gốc một dòng: `num_workers=0` ở bước legibility, vì Windows thiếu bộ nhớ ảo (đã sửa từ S01). Bốn env conda như `docs/setup_notes.md`.
- Bước ngẫu nhiên duy nhất là lọc bóng (chọn 10 ảnh mỗi tracklet), nên 3 seed chỉ khác nhau ở bước này.
- Máy: RTX 3050 6 GB. Val mất 3 giờ 3 phút. Test mất 8 giờ 58 phút, trong đó pose 5 giờ 13 phút, ReID 2 giờ 14 phút, legibility 49 phút, PARSeq 37 phút. Máy có ứng dụng khác dùng chung GPU nên thời gian chỉ để tham khảo.

**Kiểm tra wrapper.** Chạy lại 3 tracklet của demo S01 (834, 683, 55): cả 57/57 crop và nhãn frame trùng với code gốc, chênh lệch confidence lớn nhất là 0,0. Ba tracklet này thuộc test và đã được chạy từ S01; ở đây chỉ dùng để kiểm tra hai bản code cho cùng đầu ra, không dùng để chọn cấu hình.

Ngày 28/12/2026 kiểm tra thêm trên 13 tracklet val (101, 150, 902–905, 907, 911, 979, 982, 989, 1003, 1075): chạy `main.py` gốc (chỉ đổi đường dẫn và cách gọi env) và wrapper trên cùng dữ liệu. Danh sách bóng, frame sau lọc Gauss, 469 frame đọc được, 468 crop, nhãn và confidence PARSeq, và 13 số cuối cùng đều trùng tuyệt đối. Wrapper chia lượt 4 tracklet, nên việc chia lượt cũng không đổi kết quả. Do thiếu RAM, `main.py` gốc được chạy làm hai phần (tới hết legibility, rồi từ pose), dùng danh sách bước có sẵn của tác giả. Hàm `helpers.evaluate_results` của tác giả chấm dự đoán test ra cùng số: 1.050/1.211 = 86,71%.

**Lỗi trong code gốc, được giữ nguyên.** `helpers.generate_json` không tăng `ann_id`, nên ở bước pose mọi ảnh dùng chung bbox của ảnh cuối danh sách. Baseline giữ lỗi này để tái lập đúng bản đã công bố. Config có lựa chọn `pose.bbox: per_image` để sửa, nhưng chưa chạy với mô hình nên chưa biết ảnh hưởng tới accuracy.

**Code gốc khác mô tả trong paper ở bước lọc Gauss, cũng được giữ nguyên.** Paper bỏ ảnh xa trung bình hơn N = 3,5 *độ lệch chuẩn*. `gaussian_outliers.py` có tính `th = threshold * std` nhưng không dùng, mà so khoảng cách với đúng số 3,5. Ngoài ra, tracklet có tối đa 2 ảnh không được ghi vào danh sách sau lọc, nên luôn ra −1 (trừ khi bị luật bóng gán 1).

## 3. Chênh lệch val–test

Val (300 tracklet) chỉ dùng để kiểm tra pipeline và đo chênh lệch, **không phải kết quả**. Val lạc quan vì hai lý do:

1. Weights legibility và PARSeq của tác giả được huấn luyện trên SoccerNet train, mà val của dự án tách ra từ đó. Mô hình có thể đã thấy chính các tracklet này.
2. 38,0% tracklet val gần trùng một tracklet train (protocol mục 2.1).

| Metric | Val | Test | Val − test |
|---|---:|---:|---:|
| Tracklet accuracy | 90,0 (CI 86,7–93,3) | 86,7 (CI 84,8–88,6) | +3,3 |
| legible_accuracy | 91,0 | 87,0 | +4,0 |
| illegible_accuracy | 87,2 | 85,9 | +1,3 |
| Legibility F1 (tracklet) | 95,5 | 94,4 | +1,1 |
| Accuracy, bỏ tracklet nhỏ | 91,5 (282 tracklet) | 87,3 (1.147 tracklet) | +4,2 |
| Frame accuracy trên frame được đọc | 92,7 | 84,2 | +8,5 |

Val cao hơn test ở mọi metric, đúng hướng dự đoán. Hai CI có phần chồng nhau và val chỉ có 300 tracklet, nên con số 3,3 điểm là ước lượng thô. Thí nghiệm này không tách được phần do weights đã thấy val và phần do hai tập khác nhau.

Theo chiều cao crop:

| Nhóm | Val | Test |
|---|---:|---:|
| 1 (thấp nhất, gồm phần lớn tracklet bóng) | 78,3 (69) | 81,5 (195) |
| 2 | 92,4 (66) | 77,3 (247) |
| 3 | 92,9 (85) | 85,3 (293) |
| 4 (cao nhất) | 95,0 (80) | 94,5 (476) |

Trong ngoặc là số tracklet. Trên test, nhóm 1 được luật bóng kéo lên, nên không nên đọc là "ảnh nhỏ nhất dễ hơn nhóm 2".

## 4. Kết quả theo từng bước

### Số frame còn lại

| Sau bước | Val | Test |
|---|---:|---:|
| Đầu vào (không tính tracklet bị coi là bóng) | 150.267 (100%) | 530.418 (100%) |
| Lọc đối tượng chính (ReID + Gauss) | 133.719 (89,0%) | 468.595 (88,3%) |
| Legibility | 27.119 (18,0%) | 105.169 (19,8%) |
| Crop thân | 26.872 (17,9%) | 97.467 (18,4%) |

Tracklet bị coi là bóng (val 18 tracklet, 8.286 frame; test 65 tracklet, 34.129 frame) không đi qua các bước này.

Bước crop làm mất 7,3% frame đọc được ở test, so với 0,9% ở val. Lỗi dùng chung bbox (mục 2) có thể là một nguyên nhân, nhưng chưa kiểm chứng.

### Tracklet dừng ở đâu (test)

| Bước dừng | Tracklet | Đúng | Sai | Accuracy | Nhãn −1 |
|---|---:|---:|---:|---:|---:|
| Bóng (đoán 1) | 65 | 49 | 16 | 75,4 | 7 |
| Không có frame đọc được (đoán −1) | 315 | 284 | 31 | 90,2 | 284 |
| Không crop được (đoán −1) | 7 | 2 | 5 | 28,6 | 2 |
| Không đủ phiếu (đoán −1) | 29 | 19 | 10 | 65,5 | 19 |
| Đọc ra số | 795 | 696 | 99 | 87,5 | 43 |
| **Tổng** | **1.211** | **1.050** | **161** | **86,7** | **355** |

- **Số tracklet bị loại** (pipeline trả −1): 351, chiếm 29,0%. Trong đó 305 đúng là không có số, 46 có số nhưng bị bỏ.
- **161 lỗi:** 65 có số nhưng đoán số khác, 46 có số nhưng đoán −1, 50 nhãn −1 nhưng đoán ra số.
- **Bước đọc gây nhiều lỗi nhất (99/161).** 43 lỗi là tracklet nhãn −1 lọt qua legibility, 56 lỗi là đọc nhầm số.
- Trong 56 tracklet đọc nhầm, 43 vẫn có phiếu cho số đúng và 41 sai đúng một trong hai chữ số. Cặp hay gặp nhất: 31 → 30 (8), 17 → 27 (8), 16 → 36 (5), 11 → 17 (4). Chỉ 6 trường hợp số hai chữ số bị đọc thành một chữ số.
- **Luật bóng** luôn đoán 1. Nó sai ở 8 tracklet nhãn 2, 1 tracklet nhãn 3 và 7 tracklet nhãn −1.

Trên val, 30 lỗi gồm 14 ở bước đọc, 6 ở luật bóng, 6 không có frame đọc được và 4 không đủ phiếu.

### Oracle (cận trên, không phải accuracy)

Tracklet bị luật bóng xử lý không có frame nào được đọc nên oracle luôn tính là sai. Vì vậy oracle ở đây chỉ tính trên tracklet không bị coi là bóng.

| Tracklet có số, không tính bóng | Val | Test |
|---|---:|---:|
| Oracle | 95,2 | 93,0 |
| Mốc null (trung bình / phân vị 95%) | 79,4 / 82,1 | 78,4 / 79,8 |
| Headroom (oracle − null) | 15,8 | 14,6 |
| Accuracy sau vote, cùng tập tracklet | 91,8 | 87,2 |

Mốc null cao vì mỗi tracklet giữ nhiều frame, nên xáo trộn vẫn dễ trúng nhãn.

## 5. So với paper

86,71% so với 87,45%, thấp hơn 0,74 điểm (khoảng 9 tracklet). Số của paper nằm trong CI 95% của lần chạy này, nên không thể nói hai kết quả khác nhau thật sự. Các nguyên nhân có thể, chưa kiểm chứng cái nào:

1. Phiên bản thư viện và phần cứng khác máy của tác giả (bốn env dựng lại ở S01).
2. Checkpoint đã phát hành có thể không trùng checkpoint dùng cho bảng trong bài.
3. Lỗi dùng chung bbox làm kết quả phụ thuộc vào ảnh cuối danh sách. Wrapper giữ đúng ảnh cuối của cả split, nhưng không có dữ liệu để xác nhận tác giả chạy cùng thứ tự ảnh.

Bước lọc bóng ngẫu nhiên không phải nguyên nhân đáng kể: cả 3 seed cho cùng accuracy.

## 6. File kết quả

- Dự đoán (không commit, `outputs/` nằm trong `.gitignore`): `outputs/baseline1/{val,test}/predictions_seed{0,1,2}.json`, `details_seed{0,1,2}.json`, `frame_predictions.json`
- Điểm: `reports/logs/S04_baseline1_{val,test}_metrics.json`
- Log chạy (commit pipeline, hash config, thời gian từng bước): `reports/logs/S04_baseline1_{val,test}_run.json`

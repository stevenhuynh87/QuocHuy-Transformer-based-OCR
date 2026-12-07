# Dữ liệu

Dữ liệu thô **không** nằm trong git. Mặc định đặt ở `E:\datasets\` (ngoài repo); `.gitignore` chặn thêm `datasets/`, `data/raw/`, `*.zip`.
Tải lại bằng `scripts/download_data.sh`.

## 1. SoccerNet Jersey Number Recognition 2023 (SN-Jersey-2023)

| Trường             | Giá trị                                                                                                                                                                                                |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Nguồn              | Hugging Face `SoccerNet/SN-Jersey-2023` (revision `c33a74e`), https://huggingface.co/datasets/SoccerNet/SN-Jersey-2023                                                                                 |
| Trang chính thức   | https://github.com/SoccerNet/sn-jersey                                                                                                                                                                 |
| Ngày tải           | 03/12/2026                                                                                                                                                                                             |
| Điều kiện truy cập | Công khai, không cần đăng ký hay ký NDA (dataset không gated trên Hugging Face)                                                                                                                        |
| Giấy phép          | Không tìm thấy file license trên Hugging Face lẫn repo `sn-jersey`. README yêu cầu trích dẫn các bài SoccerNet khi dùng. Chỉ dùng cho nghiên cứu phi thương mại; **cần TS xác nhận** trước khi công bố |
| Vị trí trên máy    | `E:\datasets\SN-Jersey-2023\`                                                                                                                                                                          |

### Checksum (SHA256, khớp với giá trị LFS mà Hugging Face công bố)

| File | Kích thước (byte) | SHA256 |
|---|---:|---|
| `train.zip` | 1.249.810.960 | `3af2f15150bac924e9c40d2d01c864ee95da581b1ff13beb3ac38dd6d67972f1` |
| `test.zip` | 1.074.009.748 | `113e1186a4cac197193487da3f76ed85c671199a7e0330581ef7c29c7d71f1d9` |
| `challenge.zip` | 1.248.385.392 | `f7a1d6250e273d7539e5e3439c6e0e72510a486a91f3c8553434af83c364aceb` |

Sum: 3,57 GB zip

### Thống kê (đếm ngày 03/12/2026)

| Split | Tracklet | Ảnh (frame) | TB ảnh/tracklet | Có nhãn | Không đọc được (`-1`) | Số lớp số áo |
|---|---:|---:|---:|---|---:|---:|
| train | 1.427 | 733.001 | 513,7 | có (`train_gt.json`) | 403 (28,2%) | 44 |
| test | 1.211 | 564.547 | 466,2 | có (`test_gt.json`) | 355 (29,3%) | 48 |
| challenge | 1.426 | 748.666 | 525,0 | **không** (nhãn ẩn, nộp lên server) | – | – |
| **Tổng** | **4.064** | **2.046.214** | 503,5 | | | |

Số tracklet khớp với R05 (4.064). Số ảnh lệch nhẹ so với Bảng 1 của R05 (2.052.306; test 565.758; challenge 750.092), có thể do R05 dùng phiên bản dữ liệu khác. Mọi thống kê của dự án dùng số đếm ở bảng trên.
Label ở mức **tracklet**, không ở mức frame. Mỗi `images/` còn có một file rác `.DS_Store` (macOS); loader phải bỏ qua file không phải thư mục.

### Cấu trúc thư mục

```
SN-Jersey-2023/
├── train/
│   ├── images/<tracklet_id>/<tracklet_id>_<frame>.jpg
│   └── train_gt.json        # {"<tracklet_id>": số áo (int), -1 = không đọc được}
├── test/
│   ├── images/<tracklet_id>/...
│   └── test_gt.json
└── challenge/
    └── images/<tracklet_id>/...   # không có nhãn
```

Split train/val chưa chốt: SoccerNet không có tập val riêng. Cách tách val từ train (theo tracklet, không rò rỉ) sẽ chốt ở S03 trong `docs/protocol.md`.

## 2. Hockey (Koshkina & Elder)

| Trường             | Giá trị                                                                                                                   |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| Nguồn              | Repo `mkoshkina/jersey-number-pipeline`, mục Data                                                                         |
| Điều kiện truy cập | **Không công khai.** Phải email xin quyền Maria Koshkina (koshkina@hotmail.com, tiêu đề "Hockey"); đã được cấp quyền      |
| Ngày tải           | 07/12/2026                                                                                                                |
| Giấy phép          | Gói dữ liệu không kèm file license. Chỉ dùng cho nghiên cứu phi thương mại, trích dẫn R06, không phát hành lại ảnh        |
| File nén           | `Hockey.zip`, 718.650.366 byte                                                                                            |
| SHA256             | `9545235ed5682a543b83ea4b445e33e17174828c60f7ffb43623fca98a5fc928` (tự tính; tác giả không công bố checksum để đối chiếu) |
| Giải nén           | 142.177 file, 721.143.143 byte                                                                                            |
| Vị trí trên máy    | `E:\datasets\Hockey\`                                                                                                     |

### Thống kê (đếm ngày 07/12/2026)

| Split    | Legibility: ảnh | Đọc được (`1`) | Jersey number: ảnh có nhãn | Số lớp số áo |
| -------- | --------------: | -------------: | -------------------------: | -----------: |
| train    |          94.036 |   4.706 (5,0%) |                      3.531 |           54 |
| val      |          14.138 |     923 (6,5%) |                        233 |           12 |
| test     |          24.809 |   2.158 (8,7%) |                        486 |           50 |
| **Tổng** |     **132.983** |      **7.787** |                  **4.250** |              |
Số lượng khớp với bảng dataset trong R06 (xem `notes/R06.md`).

Lưu ý:
- `legibility_dataset/val/val_gt.txt` có **1 dòng thiếu nhãn** (dòng 1, `game6_1_crop_19_846.jpg`).
- `jersey_number_dataset/*/imgs/` có ảnh không nằm trong file nhãn: train 19, val 178, test 10. Loader phải đọc theo file nhãn, không quét thư mục.

### Cấu trúc thư mục

```
Hockey/
├── legibility_dataset/
│   └── {train,val,test}/
│       ├── images/
│       └── <split>_gt.txt              # tên_ảnh,nhãn (1 = đọc được, 0 = không)
└── jersey_number_dataset/
    ├── {train,val,test}/
    │   ├── imgs/                        # crop vùng số
    │   └── <split>_gt.txt               # tên_ảnh,số áo
    ├── {train,val,test}_full_imgs/      # ảnh cầu thủ đầy đủ + file nhãn / json
    └── jersey_numbers_lmdb/             # LMDB để train STR
```

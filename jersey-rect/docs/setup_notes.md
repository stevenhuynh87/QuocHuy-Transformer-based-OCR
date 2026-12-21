# Setup notes: Koshkina & Elder jersey-number-pipeline (S01)

Ngày cài: 2026-10-08. Máy: Windows 11, RTX 3050 6 GB (driver 610.88), RAM 16 GB, không có conda/nvcc/MSVC/make.

## Phiên bản đã pin

| Thành phần | Nguồn | Commit / phiên bản |
|---|---|---|
| jersey-number-pipeline | https://github.com/mkoshkina/jersey-number-pipeline | `007d54e5530a66616ed5081ca35e0028b36aadb5` (2024-10-07) |
| ViTPose | clone bởi `setup.py` vào `pose/ViTPose` | HEAD lúc cài |
| centroids-reid | clone bởi `setup.py` vào `reid/centroids-reid` | HEAD lúc cài |
| SAM | clone bởi `setup.py`, đổi tên thành `sam/` | HEAD lúc cài |
| PARSeq | bản đi kèm repo, `str/parseq` | |

Pipeline là git submodule tại `jersey-rect/third_party/jersey-number-pipeline` (tính từ gốc repo), pin ở commit trên. Sửa cục bộ duy nhất nằm trong `third_party/patches/` (xem mục "Patch cho third_party" bên dưới).

## Môi trường conda

Conda: Miniforge 26.7.2 cài ở `C:\Users\PC\miniforge3` (chế độ JustMe, không thêm vào PATH). Chọn Miniforge thay vì Anaconda để không phải chấp nhận ToS kênh `defaults`.

| Env | Python | PyTorch | Dùng cho |
|---|---|---|---|
| `jnr` | 3.8 | 1.9.0+cu111, torchvision 0.10.0 | `main.py`, legibility classifier, gaussian outliers, gdown |
| `vitpose` | 3.8 | 1.9.0+cu111, mmcv-full 1.4.8, mmpose 0.24.0, timm 0.4.9 | `pose.py` |
| `parseq2` | 3.9 | 1.13.1+cu117, pytorch-lightning 1.9.5 | `str.py` |
| `centroids` | 3.8 | 1.9.0+cu111, pytorch-lightning 1.1.4 | `centroid_reid.py` |

## Lỗi cài đặt và cách sửa

| # | Bước | Lỗi | Nguyên nhân | Cách sửa |
|---|---|---|---|---|
| 1 | README / `setup.py` | `conda: command not found` | Máy không có conda, mọi bước đều gọi `conda create` / `conda run` | Cài Miniforge, thêm `C:\Users\PC\miniforge3\condabin` vào PATH của phiên chạy |
| 2 | `setup_sam` | `ModuleNotFoundError` tiềm ẩn: `legibility_classifier.py` import `sam.sam` | `setup.py` clone vào `sam2/`, README và code dùng `sam/`; lần chạy lại `setup.py` còn clone thêm một `sam2/` mới | `mv sam2 sam`, xóa bản `sam2` thừa |
| 3 | `setup_pose` | Env `vitpose` cài torch 2.4.1 (CPU) | `setup.py` không cài torch; `pip install -e .` của ViTPose kéo torch mới nhất từ PyPI, lệch với mmcv-full 1.4.8 build cho cu111/torch1.9 | `pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html` |
| 4 | `setup_pose` | mmcv 1.x `Config` lỗi với yapf mới (`FormatCode() got an unexpected keyword argument 'verify'`, lỗi đã biết của mmcv 1.x) | yapf 0.43 | Pin `yapf==0.40.1` (sửa phòng ngừa, cùng lúc pin `opencv-python==4.8.1.78`, `numpy<1.24`) |
| 5 | `download_models_common` | `The syntax of the command is incorrect.` rồi `FileNotFoundError: './pose\\ViTPose\\checkpoints'` | `os.system("mkdir ./pose/...")` chạy trong cmd.exe, cmd không hiểu dấu `/` | Tạo thư mục bằng tay: `mkdir -p pose/ViTPose/checkpoints`, chạy lại `setup.py` |
| 6 | `setup_str` | `'make' is not recognized` | `make torch-cu117` cần GNU make | Làm tay đúng việc Makefile làm: `sed 's\|cpu\|cu117\|' requirements/core.txt > requirements/core.cu117.txt` |
| 7 | `setup_str` | `Could not open requirements file: requirements/core.cu117.txt` | Hệ quả của lỗi 6 | Sau khi tạo file: `pip install -r requirements/core.cu117.txt -e .[train,test]` trong env `parseq2` |
| 8 | `setup_reid` | `The syntax of the command is incorrect.` rồi `FileNotFoundError: ./reid\\centroids-reid\\models\\...ckpt` | Giống lỗi 5 (`mkdir` với `/`) | `mkdir -p reid/centroids-reid/models`; tải 2 checkpoint bằng `gdown 1w9yzdP_5oJppGIM4gs3cETyLujanoHK8` (duke) và `gdown 1ZFywKEytpyNocUQd2APh2XqTe8X0HMom` (market) thay vì URL `urllib` cũ có token hết hạn |
| 9 | `setup_reid` (dự đoán, không chạy thử) | `requirements.txt` của centroids-reid pin `torch==1.7.1+cu101` | CUDA 10.1 không có kernel cho GPU Ampere (sm_86) như RTX 3050 | Tạo env `centroids` với torch 1.9.0+cu111, các gói còn lại theo requirements (`pytorch-lightning==1.1.4`, einops, mlflow, yacs, tqdm, opencv) |
| 10 | `main.py` | `python3` không tồn tại trong env conda trên Windows | Code gọi `python3 ...` và `conda run -n <env> python3 ...` | Copy `python.exe` thành `python3.exe` trong mỗi env (`envs/<env>/python3.exe`), không sửa code |
| 11 | `main.py`, bước legibility | `OSError: [WinError 1455] The paging file is too small` khi nạp `cudnn_cnn_train64_8.dll`, rồi `DataLoader worker exited unexpectedly` | Trên Windows mỗi DataLoader worker spawn lại tiến trình và nạp lại toàn bộ DLL CUDA; 4 worker vượt bộ nhớ ảo khả dụng (~7 GB lúc chạy) | Patch cục bộ duy nhất trong `third_party`: `legibility_classifier.py:351` `num_workers=4` thành `num_workers=0` (hàm `run`, chỉ dùng cho inference; lưu ở `third_party/patches/0001-legibility-num-workers-0.patch`). Cách khác: tăng paging file của Windows |
| 12 | Dữ liệu | Link `sn-jersey` trong README trỏ tới SoccerNet downloader; dữ liệu jersey-2023 nay nằm trên Hugging Face | | Tải trực tiếp `https://huggingface.co/datasets/SoccerNet/SN-Jersey-2023/resolve/main/test.zip` (1,07 GB). `test.zip` đã chứa sẵn `test/test_gt.json` |

Lỗi không chặn (ghi lại để khỏi bận tâm): cảnh báo `apex is not installed` (ViTPose), `pkg_resources is deprecated` (PARSeq), `nn.functional.sigmoid is deprecated`.

Lỗi nhỏ của code gốc: `consolidated_results` liệt kê thư mục crops thay vì thư mục ảnh, nên `final_results.json` có thêm khóa `imgs` (log in `11 10`). Không ảnh hưởng accuracy vì đánh giá duyệt theo GT.

## Dữ liệu demo

10 tracklet từ SoccerNet test, chọn ngẫu nhiên (`random.seed(0)`) trong số tracklet có tối đa 400 ảnh: 7 tracklet có số, 3 tracklet `-1` (không đọc được). Tổng 2348 ảnh. Đặt ở `third_party/jersey-number-pipeline/data/SoccerNet/test/images/`, GT rút gọn ở `data/SoccerNet/test/test_gt.json`.

Model weights (đều tải qua `gdown` từ link trong `configuration.py`):

- `pose/ViTPose/checkpoints/vitpose-h.pth` (2,55 GB)
- `models/legibility_resnet34_soccer_20240215.pth`
- `models/parseq_epoch=24-step=2575-val_accuracy=95.6044-val_NED=96.3255.ckpt`
- `reid/centroids-reid/models/{market1501,dukemtmcreid}_resnet50_256_128_epoch_120.ckpt`

## Cách chạy lại

```powershell
$env:PATH = "C:\Users\PC\miniforge3\condabin;" + $env:PATH
cd third_party\jersey-number-pipeline
conda run -n jnr --live-stream python main.py SoccerNet test
```

Kết quả nằm ở `out/SoccerNetResults/` (`final_results.json`, `legible.json`, `pose_results.json`, `crops/`, `jersey_id_results.json`).

## Kết quả demo (10 tracklet)

Pipeline chạy hết 9 bước (lọc bóng, reid features, lọc outlier Gauss, legibility, pose, crop, PARSeq, gộp tracklet, đánh giá), tất cả trên GPU. Accuracy 7/10 = 70%.

| Tracklet | GT | Dự đoán | Ảnh legible | Đúng |
|---|---|---|---|---|
| 55 | 11 | 11 | 27 | ✓ |
| 357 | 25 | 25 | 58 | ✓ |
| 510 | 17 | 11 | 109 | ✗ (nhầm chữ số) |
| 529 | -1 | -1 | 0 | ✓ |
| 553 | 5 | 5 | 23 | ✓ |
| 683 | -1 | 55 | 3 | ✗ (legibility false positive) |
| 747 | -1 | -1 | 0 | ✓ |
| 834 | 36 | 36 | 27 | ✓ |
| 928 | 1 | -1 | 0 | ✗ (legibility bỏ sót) |
| 1007 | 5 | 5 | 79 | ✓ |

Hai trong ba lỗi đến từ khâu legibility, một lỗi từ STR. Mẫu quá nhỏ để so với con số trong paper; chỉ chứng minh pipeline chạy được trên 1 GPU 6 GB.

## Patch cho third_party

Submodule được pin ở `007d54e` và giữ nguyên. Sửa duy nhất là `legibility_classifier.py:351` `num_workers=4` thành `num_workers=0`
(lỗi #11, paging file trên Windows), lưu thành `third_party/patches/0001-legibility-num-workers-0.patch`.
Áp dụng sau khi clone (chạy từ thư mục `jersey-rect/`; thêm `--ignore-whitespace` nếu file bị đổi CRLF trên Windows):

```powershell
git submodule update --init third_party/jersey-number-pipeline
git -C third_party/jersey-number-pipeline apply --check --ignore-whitespace ../patches/0001-legibility-num-workers-0.patch
git -C third_party/jersey-number-pipeline apply --ignore-whitespace ../patches/0001-legibility-num-workers-0.patch
```

Gỡ patch: thêm `-R` vào lệnh `apply` ở trên. Hai dòng `--check` và `apply` chỉ chạy được khi chưa áp patch.

## Ground truth của demo 10 tracklet

`final_results.json` của pipeline không chứa GT. GT rút gọn cho đúng 10 tracklet đã chạy, trích từ
`data/SoccerNet/test/test_gt.json` (trong `test.zip`, lỗi #12), nằm ở `reports/logs/S01_koshkina_gt_10tracklets.json`.
Kiểm tra 7/10 chỉ từ file trong repo (chạy từ `jersey-rect/`):

```powershell
python -c "import json; p=json.load(open('reports/logs/S01_koshkina_final_results.json')); g=json.load(open('reports/logs/S01_koshkina_gt_10tracklets.json')); print(sum(str(p[k])==str(v) for k,v in g.items()), '/', len(g))"
```

Kết quả mong đợi: `7 / 10`. Ba tracklet sai: 510, 683, 928.

## Hai nhóm môi trường

| Nhóm | Env | Python / PyTorch | Dùng cho |
|---|---|---|---|
| Code jersey-rect (`utils/`, `models/`, `tests/`, `scripts/`) | `jersey-rect` | 3.10, torch >= 2.2 (`requirements.txt`) | toàn bộ code của luận văn, `check_env`, `pytest` |
| Chỉ cho pipeline gốc Koshkina | `jnr`, `vitpose`, `parseq2`, `centroids` | 3.8 / 3.9, torch 1.9 / 1.13 | chạy demo `main.py` trong `third_party/` |

`reports/logs/S01_check_env.txt` và `S01_pytest.txt` chạy trong env `jersey-rect`. Bản log cũ chạy trong `parseq2`
(Python 3.9, torch 1.13.1) là env của pipeline gốc nên không dùng để chứng minh `requires-python>=3.10` / `torch>=2.2`.

# jersey-rect

Spatio-Temporal Deformable Rectification and Transformer-based OCR for
in-the-wild sports jersey number recognition (target: IEEE Signal Processing Letters).

```
Tracklet (T frames)
 -> legibility filter -> pose (ViTPose) -> normalized torso crop
 -> rectifier (TPS-STN) -> deformable temporal alignment (DCNv2)
 -> recognizer (PARSeq, digits 0-9, length <= 2) -> tracklet head
 -> jersey number + confidence (or "illegible")
```

## Layout

Sprint 01 only uses the folders below; the others are empty (`.gitkeep`) and get filled in later sprints.

| Folder | Content (S01) |
|---|---|
| `scripts/` | `check_env.py`: GPU, PyTorch version, free memory |
| `utils/` | `seed.py` (seed + deterministic), `logging.py` (W&B / TensorBoard) |
| `third_party/` | `jersey-number-pipeline` (Koshkina & Elder, git submodule pinned at `007d54e`); local changes only as patches in `third_party/patches/` |
| `tests/` | pytest |
| `notes/` | reading notes `R01-R04.md`, `R06.md` |
| `reports/` | sprint reports `Sxx.md` |
| `docs/` | `setup_notes.md`, `jnr_onepager.md` |

Reserved for later sprints: `configs/`, `data/`, `models/`, `augment/`, `eval/`,
`analysis/`, `experiments/`, `baselines/`, `paper/`, `thesis/`, `demo/`.

## Setup

Dùng **hai nhóm môi trường riêng**:

- `jersey-rect` (Python 3.10, torch >= 2.2): code của repo này. Mọi `pytest`, `scripts/check_env.py` chạy ở đây.
- `jnr`, `vitpose`, `parseq2`, `centroids` (Python 3.8/3.9, torch 1.9/1.13): chỉ để chạy pipeline gốc của Koshkina trong `third_party/`. Xem `docs/setup_notes.md`.

```bash
conda create -n jersey-rect python=3.10 -y
conda activate jersey-rect
# Install PyTorch matching your CUDA first, e.g. CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python scripts/check_env.py
pre-commit install
pytest
```

## Code style

`black` formats, `ruff` lints (line length 100). Both run on every commit through
pre-commit; run them on the whole repo with `pre-commit run --all-files`.

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

ILLEGIBLE = -1
SPLITS_WITH_GT = ("train", "test")
ALL_SPLITS = ("train", "test", "challenge")
DEFAULT_ROOT = Path(os.environ.get("SN_JERSEY_ROOT", r"E:\datasets\SN-Jersey-2023"))
SPLIT_DIR = Path(__file__).resolve().parent / "splits"


@dataclass
class Tracklet:
    tid: str
    label: int | None
    frames: list[Path] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.frames)


def _frame_index(path: Path) -> int:
    stem = path.stem
    return int(stem.rsplit("_", 1)[1])


def load_gt(root: Path | str, split: str) -> dict[str, int]:
    if split not in SPLITS_WITH_GT:
        raise ValueError(f"Split '{split}' No label; Only {SPLITS_WITH_GT}")
    path = Path(root) / split / f"{split}_gt.json"
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {str(k): int(v) for k, v in raw.items()}


def list_frames(tracklet_dir: Path) -> list[Path]:
    frames = [
        Path(e.path)
        for e in os.scandir(tracklet_dir)
        if e.is_file() and e.name.lower().endswith(".jpg")
    ]
    return sorted(frames, key=_frame_index)


def list_tracklets(
    root: Path | str = DEFAULT_ROOT,
    split: str = "train",
    ids: Iterable[str] | None = None,
    with_frames: bool = True,
) -> list[Tracklet]:
    if split not in ALL_SPLITS:
        raise ValueError(f"Split không hợp lệ: {split}")
    img_dir = Path(root) / split / "images"
    gt = load_gt(root, split) if split in SPLITS_WITH_GT else {}
    wanted = None if ids is None else {str(i) for i in ids}

    dirs = [e for e in os.scandir(img_dir) if e.is_dir()]
    tracklets = []
    for e in sorted(dirs, key=lambda d: int(d.name) if d.name.isdigit() else d.name):
        if wanted is not None and e.name not in wanted:
            continue
        frames = list_frames(Path(e.path)) if with_frames else []
        tracklets.append(Tracklet(tid=e.name, label=gt.get(e.name), frames=frames))

    if gt:
        missing = set(gt) - {t.tid for t in tracklets}
        if wanted is not None:
            missing &= wanted
        if missing:
            first = sorted(missing, key=_id_key)[:5]
            raise FileNotFoundError(
                f"split '{split}': {len(missing)} tracklet có label nhưng thiếu thư mục ảnh "
                f"trong {img_dir}, ví dụ {first}"
            )
    return tracklets


# Val


def make_val_split(
    labels: dict[str, int], val_frac: float = 0.2, seed: int = 0
) -> tuple[list[str], list[str]]:
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must in (0, 1)")
    by_label: dict[int, list[str]] = defaultdict(list)
    for tid, lab in labels.items():
        by_label[int(lab)].append(str(tid))

    rng = random.Random(seed)
    train, val = [], []
    for lab in sorted(by_label):
        ids = sorted(by_label[lab], key=_id_key)
        rng.shuffle(ids)
        n_val = int(round(len(ids) * val_frac)) if len(ids) > 1 else 0
        n_val = min(n_val, len(ids) - 1)
        val.extend(ids[:n_val])
        train.extend(ids[n_val:])
    train.sort(key=_id_key)
    val.sort(key=_id_key)
    assert_disjoint(train, val)
    return train, val


def make_block_val_split(
    labels: dict[str, int], block_size: int = 100, val_frac: float = 0.2, seed: int = 0
) -> tuple[list[str], list[str]]:
    """Tách val theo khối id liên tiếp.

    Id tracklet SoccerNet đi theo thứ tự clip/trận (xem reports/S03_eda.md mục 4), nên tracklet
    có id gần nhau thường cùng clip, cùng camera. Chia id đã sắp thành các khối `block_size` id
    liên tiếp, xáo các khối theo `seed`, lấy khối cho tới khi val đủ round(val_frac * n).
    """
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must in (0, 1)")
    if block_size < 1:
        raise ValueError("block_size phải >= 1")
    ids = sorted((str(k) for k in labels), key=_id_key)
    blocks = [ids[i : i + block_size] for i in range(0, len(ids), block_size)]
    random.Random(seed).shuffle(blocks)
    target = round(len(ids) * val_frac)
    val: list[str] = []
    for block in blocks:
        if len(val) >= target:
            break
        val.extend(block)
    val_set = set(val)
    train = [i for i in ids if i not in val_set]
    val.sort(key=_id_key)
    assert_disjoint(train, val)
    return train, val


def _id_key(tid: str) -> tuple[int, str]:
    return (int(tid), tid) if tid.isdigit() else (10**12, tid)


def assert_disjoint(*groups: Sequence[str]) -> None:
    seen: dict[str, int] = {}
    clashes: list[tuple[str, int, int]] = []
    for gi, group in enumerate(groups):
        for tid in group:
            if tid in seen and seen[tid] != gi:
                clashes.append((tid, seen[tid], gi))
            seen[tid] = gi
    if clashes:
        ex = ", ".join(f"{t} (nhóm {a} và {b})" for t, a, b in clashes[:5])
        raise ValueError(f"{len(clashes)} tracklet nằm ở nhiều hơn một nhóm, ví dụ: {ex}")


def save_split(train: list[str], val: list[str], path: Path, meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta or {}, "train": train, "val": val}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
        f.write("\n")


DEFAULT_SPLIT = SPLIT_DIR / "soccernet_val_block100_seed0.json"


def load_split(path: Path | str = DEFAULT_SPLIT) -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    assert_disjoint(payload["train"], payload["val"])
    return payload


# Dataset


class SoccerNetJersey:
    """Dataset SoccerNet jersey, mode "frame" hoặc "tracklet".

    Lưu ý: `split="train"` mặc định chỉ nạp phần train của `split_file`
    (`DEFAULT_SPLIT`: 1.127 / 1.427 tracklet, 300 tracklet còn lại là val). Lần train cuối
    trên toàn bộ thư mục train phải đặt `split="train", split_file=None`.
    """

    def __init__(
        self,
        root: Path | str = DEFAULT_ROOT,
        split: str = "train",
        mode: str = "frame",
        split_file: Path | str | None = DEFAULT_SPLIT,
        drop_illegible: bool = False,
        max_frames: int | None = None,
        transform: Callable | None = None,
        load_images: bool = True,
    ) -> None:
        if mode not in ("frame", "tracklet"):
            raise ValueError("'frame'/'tracklet'")
        self.root, self.split, self.mode = Path(root), split, mode
        self.max_frames, self.transform, self.load_images = max_frames, transform, load_images

        if split in ("train", "val") and split_file is not None:
            ids = load_split(split_file)[split]
            self.tracklets = list_tracklets(self.root, "train", ids=ids)
        elif split == "val":
            raise ValueError("split='val' needs split_file")
        else:
            self.tracklets = list_tracklets(self.root, split)

        if drop_illegible:
            self.tracklets = [t for t in self.tracklets if t.label != ILLEGIBLE]

        self._index: list[tuple[int, int]] = []
        if mode == "frame":
            for ti, t in enumerate(self.tracklets):
                self._index.extend((ti, fi) for fi in range(len(t.frames)))

    @property
    def tracklet_ids(self) -> list[str]:
        return [t.tid for t in self.tracklets]

    @property
    def labels(self) -> dict[str, int | None]:
        return {t.tid: t.label for t in self.tracklets}

    def __len__(self) -> int:
        return len(self._index) if self.mode == "frame" else len(self.tracklets)

    def _load(self, path: Path):
        if not self.load_images:
            return path
        from PIL import Image

        img = Image.open(path).convert("RGB")
        return self.transform(img) if self.transform else img

    def __getitem__(self, idx: int) -> dict:
        if self.mode == "frame":
            ti, fi = self._index[idx]
            t = self.tracklets[ti]
            path = t.frames[fi]
            return {
                "image": self._load(path),
                "label": t.label,
                "tid": t.tid,
                "frame": _frame_index(path),
            }
        t = self.tracklets[idx]
        frames = sample_evenly(t.frames, self.max_frames)
        return {
            "images": [self._load(p) for p in frames],
            "label": t.label,
            "tid": t.tid,
            "frames": [_frame_index(p) for p in frames],
        }


def sample_evenly(items: Sequence, k: int | None) -> list:
    n = len(items)
    if k is None or k >= n:
        return list(items)
    if k <= 0:
        return []
    if k == 1:
        return [items[n // 2]]
    step = (n - 1) / (k - 1)
    return [items[int(round(i * step))] for i in range(k)]


def main() -> None:
    import sys

    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    labels = load_gt(root, "train")
    src = "SN-Jersey-2023 train/train_gt.json"

    train, val = make_val_split(labels, val_frac=0.2, seed=0)
    out = SPLIT_DIR / "soccernet_val_seed0.json"
    meta = {
        "source": src,
        "method": "phân tầng theo nhãn (kể cả -1), mỗi lớp round(n*0.2) vào val, lớp 1 mẫu ở train",
        "status": "protocol v0.1, thay bằng soccernet_val_block100_seed0.json từ v0.2",
        "val_frac": 0.2,
        "seed": 0,
        "n_train": len(train),
        "n_val": len(val),
    }
    save_split(train, val, out, meta)
    print(f"wrote {out}: train {len(train)}, val {len(val)}")

    train, val = make_block_val_split(labels, block_size=100, val_frac=0.2, seed=0)
    meta = {
        "source": src,
        "method": "khối 100 id liên tiếp, xáo khối với seed 0, lấy khối tới khi val >= round(0.2*n)",
        "status": "split mặc định từ protocol v0.2",
        "block_size": 100,
        "val_frac": 0.2,
        "seed": 0,
        "n_train": len(train),
        "n_val": len(val),
    }
    save_split(train, val, DEFAULT_SPLIT, meta)
    print(f"wrote {DEFAULT_SPLIT}: train {len(train)}, val {len(val)}")


if __name__ == "__main__":
    main()

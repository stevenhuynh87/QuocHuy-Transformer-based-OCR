"""Kiểm tra data/soccernet_jersey.py trên một dataset giả nhỏ (không cần dữ liệu thật)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.soccernet_jersey import (
    DEFAULT_SPLIT,
    SoccerNetJersey,
    assert_disjoint,
    list_tracklets,
    load_split,
    make_block_val_split,
    make_val_split,
    sample_evenly,
    save_split,
)


@pytest.fixture()
def fake_root(tmp_path: Path) -> Path:
    labels = {"0": 10, "1": 7, "2": -1, "3": 10, "10": 23}
    img = tmp_path / "train" / "images"
    for tid in labels:
        d = img / tid
        d.mkdir(parents=True)
        for f in (1, 2, 10, 3):  # cố ý không theo thứ tự, có số 10
            (d / f"{tid}_{f}.jpg").write_bytes(b"")
    (img / ".DS_Store").write_bytes(b"")  # file rác như dữ liệu thật
    (tmp_path / "train" / "train_gt.json").write_text(json.dumps(labels))
    return tmp_path


def test_list_tracklets_skips_junk_and_sorts(fake_root: Path) -> None:
    tl = list_tracklets(fake_root, "train")
    assert [t.tid for t in tl] == ["0", "1", "2", "3", "10"]
    assert [p.name for p in tl[0].frames] == ["0_1.jpg", "0_2.jpg", "0_3.jpg", "0_10.jpg"]
    assert tl[2].label == -1


def test_missing_tracklet_dir_raises(fake_root: Path) -> None:
    gt = json.loads((fake_root / "train" / "train_gt.json").read_text())
    gt["99"] = 5
    (fake_root / "train" / "train_gt.json").write_text(json.dumps(gt))
    with pytest.raises(FileNotFoundError, match=r"split 'train': 1 tracklet.*\['99'\]"):
        list_tracklets(fake_root, "train")


def test_val_split_disjoint_stratified_deterministic() -> None:
    labels = {str(i): (i % 5) - 1 for i in range(100)}  # 5 lớp x 20 tracklet, có -1
    labels["100"] = 77  # lớp chỉ có 1 tracklet -> phải ở train
    tr, va = make_val_split(labels, 0.2, seed=0)
    assert set(tr).isdisjoint(va)
    assert set(tr) | set(va) == set(labels)
    assert len(va) == 20 and "100" in tr
    for lab in range(-1, 4):
        assert sum(labels[i] == lab for i in va) == 4
    # không phụ thuộc thứ tự dict
    shuffled = dict(reversed(list(labels.items())))
    assert make_val_split(shuffled, 0.2, seed=0) == (tr, va)
    assert make_val_split(labels, 0.2, seed=1) != (tr, va)


def test_assert_disjoint() -> None:
    assert_disjoint(["1", "2"], ["3"])
    with pytest.raises(ValueError, match=r"1 tracklet.*2 \(nhóm 0 và 1\)"):
        assert_disjoint(["1", "2"], ["2"])


def test_block_val_split_contiguous_and_deterministic() -> None:
    labels = {str(i): i % 7 - 1 for i in range(1000)}
    tr, va = make_block_val_split(labels, block_size=100, val_frac=0.2, seed=0)
    assert set(tr).isdisjoint(va) and set(tr) | set(va) == set(labels)
    assert len(va) == 200
    # val gồm đúng 2 khối 100 id liên tiếp
    starts = {int(i) // 100 for i in va}
    assert len(starts) == 2 and all(int(i) // 100 in starts for i in va)
    assert make_block_val_split(dict(reversed(list(labels.items()))), 100, 0.2, 0) == (tr, va)
    assert make_block_val_split(labels, 100, 0.2, seed=1) != (tr, va)
    with pytest.raises(ValueError):
        make_block_val_split(labels, block_size=0)


def test_dataset_frame_and_tracklet_modes(fake_root: Path, tmp_path: Path) -> None:
    labels = json.loads((fake_root / "train" / "train_gt.json").read_text())
    tr, va = make_val_split(labels, 0.4, seed=0)
    split_file = tmp_path / "split.json"
    save_split(tr, va, split_file)
    assert load_split(split_file)["val"] == va

    kw = {"root": fake_root, "split_file": split_file, "load_images": False}
    f_tr = SoccerNetJersey(split="train", mode="frame", **kw)
    f_va = SoccerNetJersey(split="val", mode="frame", **kw)
    assert len(f_tr) == 4 * len(tr) and len(f_va) == 4 * len(va)
    # không frame nào của val lọt vào train
    assert {f_tr[i]["tid"] for i in range(len(f_tr))}.isdisjoint(
        {f_va[i]["tid"] for i in range(len(f_va))}
    )
    item = f_tr[0]
    assert item["label"] == labels[item["tid"]] and item["frame"] == 1

    t_va = SoccerNetJersey(split="val", mode="tracklet", max_frames=2, **kw)
    assert len(t_va) == len(va)
    assert t_va[0]["frames"] == [1, 10]

    no_ill = SoccerNetJersey(
        split="train",
        mode="frame",
        split_file=None,
        drop_illegible=True,
        root=fake_root,
        load_images=False,
    )
    assert all(no_ill[i]["label"] != -1 for i in range(len(no_ill)))
    assert len(no_ill) == 4 * 4


def test_val_requires_split_file(fake_root: Path) -> None:
    with pytest.raises(ValueError):
        SoccerNetJersey(fake_root, split="val", split_file=None, load_images=False)


def test_sample_evenly() -> None:
    x = list(range(10))
    assert sample_evenly(x, None) == x
    assert sample_evenly(x, 20) == x
    assert sample_evenly(x, 2) == [0, 9]
    assert sample_evenly(x, 1) == [5]
    assert sample_evenly(x, 4) == [0, 3, 6, 9]
    assert sample_evenly(x, 0) == []


@pytest.mark.parametrize("name", ["soccernet_val_seed0.json", DEFAULT_SPLIT.name])
def test_committed_split_is_clean(name: str) -> None:
    p = Path(__file__).resolve().parents[1] / "data" / "splits" / name
    sp = load_split(p)
    assert len(sp["train"]) + len(sp["val"]) == 1427
    assert len(set(sp["train"]) | set(sp["val"])) == 1427


def test_default_split_is_block_split() -> None:
    sp = load_split()
    assert sp["meta"]["block_size"] == 100
    assert (len(sp["train"]), len(sp["val"])) == (1127, 300)


def test_default_split_reproducible() -> None:
    sp = load_split()
    ids = sp["train"] + sp["val"]
    assert sorted(int(i) for i in ids) == list(range(1427))
    meta = sp["meta"]
    train, val = make_block_val_split(
        dict.fromkeys(ids, 0),
        block_size=meta["block_size"],
        val_frac=meta["val_frac"],
        seed=meta["seed"],
    )
    assert (train, val) == (sp["train"], sp["val"])
    assert val == [str(i) for r in ((100, 200), (900, 1000), (1000, 1100)) for i in range(*r)]

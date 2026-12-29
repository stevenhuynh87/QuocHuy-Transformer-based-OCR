import json
import sys
import types
from pathlib import Path

import pytest

from baselines import koshkina_stages as stages
from baselines import koshkina_wrapper as kw
from data.soccernet_jersey import Tracklet

COUNTS = {"n_frames": 10, "n_main_subject": 9, "n_legible": 4, "n_crops": 3}


def test_make_shards_covers_every_id_once_in_numeric_order():
    shards = kw.make_shards(["10", "2", "1", "30", "4"], 2)
    assert shards == [["1", "2"], ["4", "10"], ["30"]]
    with pytest.raises(ValueError):
        kw.make_shards(["1"], 0)


def test_decide_read_confidence_is_vote_share():
    p = kw.decide(False, COUNTS, {"number": 17, "votes": {"17": 3.0, "11": 1.0}})
    assert (p.number, p.stage) == (17, "read")
    assert p.confidence == pytest.approx(0.75)


def test_decide_ball_rule_overrides_votes():
    p = kw.decide(True, COUNTS, {"number": 17, "votes": {"17": 3.0}})
    assert (p.number, p.stage, p.confidence) == (1, "ball", None)


@pytest.mark.parametrize(
    ("counts", "vote", "stage"),
    [
        ({**COUNTS, "n_legible": 0, "n_crops": 0}, None, "no_legible"),
        ({**COUNTS, "n_crops": 0}, None, "no_crop"),
        (COUNTS, {"number": -1, "votes": {}}, "no_valid_read"),
        (COUNTS, {"number": -1, "votes": {"5": 0.4}}, "low_votes"),
    ],
)
def test_decide_illegible_records_the_stage(counts, vote, stage):
    p = kw.decide(False, counts, vote)
    assert (p.number, p.stage, p.confidence) == (-1, stage, None)


def test_last_legible_image_uses_listdir_string_order():
    # os.listdir trên Windows xếp theo chuỗi: "1007" < "834" < "99"
    legible = {"99": ["99_1.jpg", "99_7.jpg"], "834": ["834_2.jpg"], "1007": ["1007_9.jpg"]}
    assert kw.last_legible_image(legible) == "99_7.jpg"
    assert kw.last_legible_image({}) is None


def test_link_dir_shows_target_files(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    (target / "a.jpg").write_bytes(b"x")
    link = tmp_path / "links" / "7"
    kw.link_dir(target, link)
    kw.link_dir(target, link)
    assert [p.name for p in link.iterdir()] == ["a.jpg"]


def test_config_pins_author_parameters():
    cfg = kw.load_config()
    assert cfg["pipeline"]["commit"] == "007d54e5530a66616ed5081ca35e0028b36aadb5"
    assert cfg["gaussian"] == {"threshold": 3.5, "rounds": 3}
    assert cfg["legibility"]["threshold"] == 0.5
    assert cfg["pose"]["bbox"] == "author"
    assert cfg["seeds"] == [0, 1, 2]


def test_fixed_config_differs_only_in_bbox():
    a, b = kw.load_config(), kw.load_config(kw.REPO / "configs" / "baseline1_fixed.yaml")
    assert b["pose"].pop("bbox") == "per_image"
    assert a["pose"].pop("bbox") == "author"
    assert b.pop("reuse_filters_from") == "configs/baseline1.yaml"
    for cfg in (a, b):
        cfg.pop("name")
    assert (a.pop("output_dir"), b.pop("output_dir")) == (
        "outputs/baseline1",
        "outputs/baseline1_fixed",
    )
    assert a == b


def test_log_path_is_separate_per_config():
    a = kw.log_path({"output_dir": "outputs/baseline1"}, "test", "run")
    b = kw.log_path({"output_dir": "outputs/baseline1_fixed"}, "test", "run")
    assert a.name == "S04_baseline1_test_run.json"
    assert b.name == "S04_baseline1_fixed_test_run.json"


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_predict_merges_shards_and_ball_seeds(tmp_path, monkeypatch):
    tracklets = []
    for tid in ("1", "2", "3"):
        d = tmp_path / "data" / tid
        d.mkdir(parents=True)
        frame = d / f"{tid}_1.jpg"
        frame.write_bytes(b"x")
        tracklets.append(Tracklet(tid, None, [frame]))

    pipe = object.__new__(kw.KoshkinaPipeline)
    pipe.cfg = {"seeds": [0, 1], "shard_size": 1}
    pipe.work = tmp_path / "work"
    # 1 là bóng ở mọi seed, 2 chỉ ở seed 1, 3 không bao giờ
    _write(pipe.work / "balls" / "balls_seed0.json", {"ball_tracks": ["1"]})
    _write(pipe.work / "balls" / "balls_seed1.json", {"ball_tracks": ["1", "2"]})
    monkeypatch.setattr(pipe, "_run", lambda *a, **k: None)
    ran, last_images = [], []

    def fake_filters(shard, out):
        tid = shard[0].tid
        ran.append(tid)
        name = f"{tid}_1.jpg"
        _write(out / "legible_scores.json", {tid: {name: 0.9}})
        _write(out / "legible.json", {tid: [name]})

    def fake_readers(out, last_image):
        last_images.append(last_image)
        name = json.loads((out / "legible.json").read_text()).popitem()[1][0]
        tid = name.split("_")[0]
        _write(out / "str_results.json", {name: {"label": "9", "confidence": [0.9, 1.0]}})
        _write(out / "votes.json", {tid: {"number": 9, "votes": {"9": 2.0}}})

    monkeypatch.setattr(pipe, "_run_filters", fake_filters)
    monkeypatch.setattr(pipe, "_run_readers", fake_readers)
    preds = pipe.predict(tracklets)
    assert ran == ["2", "3"]
    assert last_images == ["3_1.jpg", "3_1.jpg"]
    assert {i: p.number for i, p in preds[0].items()} == {"1": 1, "2": 9, "3": 9}
    assert {i: p.number for i, p in preds[1].items()} == {"1": 1, "2": 1, "3": 9}
    assert pipe.frame_predictions()["3_1.jpg"] == {"label": "9", "confidence": 0.9}


def test_test_split_needs_confirmation(monkeypatch):
    monkeypatch.setattr("sys.argv", ["x", "--split", "test"])
    with pytest.raises(SystemExit, match="một lần"):
        kw.main()


def _finished_filters(source: Path) -> None:
    _write(source / "ids.json", ["1"])
    for name in ("balls.done", "balls_seed0.json"):
        _write(source / "balls" / name, {})
    for name in ("reid.done", "gauss.done", "legible.done", "legible_scores.json", "legible.json"):
        _write(source / "shard_000" / name, {})
    _write(source / "shard_000" / "pose.done", {})


def test_reuse_filters_copies_only_stages_before_pose(tmp_path):
    cfg = {**{k: 1 for k in kw.FILTER_KEYS}, "seeds": [0]}
    source, work = tmp_path / "a", tmp_path / "b"
    _finished_filters(source)
    kw.reuse_filters(cfg, dict(cfg), source, work)
    assert (work / "shard_000" / "legible.done").is_file()
    assert not (work / "shard_000" / "pose.done").exists()
    with pytest.raises(ValueError, match="gaussian"):
        kw.reuse_filters(cfg, {**cfg, "gaussian": 2}, source, work)
    (source / "shard_000" / "legible.done").unlink()
    with pytest.raises(FileNotFoundError):
        kw.reuse_filters(cfg, dict(cfg), source, tmp_path / "c")


@pytest.mark.parametrize(("bbox", "boxes"), [("author", [30, 30, 30]), ("per_image", [10, 20])])
def test_pose_input_box_seen_by_vitpose(tmp_path, monkeypatch, bbox, boxes):
    """Bản gốc: mọi ảnh nhận bbox của ảnh cuối. Bản sửa: mỗi ảnh nhận bbox của chính nó."""

    def generate_json(files, out):  # như helpers.generate_json: ann_id không tăng
        size = {"a": 10, "b": 20, "last": 30}
        images = [{"id": i, "file_name": f} for i, f in enumerate(files)]
        anns = [
            {"id": 0, "image_id": i, "bbox": [0, 0, size[f], size[f]]} for i, f in enumerate(files)
        ]
        _write(Path(out), {"images": images, "annotations": anns})

    monkeypatch.setitem(sys.modules, "helpers", types.SimpleNamespace(generate_json=generate_json))
    _write(tmp_path / "legible.json", {"1": ["a"], "2": ["b"]})
    stages.pose_input(types.SimpleNamespace(out=str(tmp_path), bbox=bbox, last_image="last"))
    data = json.loads((tmp_path / "pose_input.json").read_text(encoding="utf-8"))
    # Như COCO trong pose.py: lấy id annotation theo ảnh, rồi tra annotation theo id.
    by_id = {a["id"]: a for a in data["annotations"]}
    seen = [by_id[a["id"]]["bbox"][2] for a in data["annotations"]]
    assert seen == boxes


def test_finished_test_run_cannot_repeat(tmp_path, monkeypatch):
    monkeypatch.setattr(kw, "log_path", lambda *a: tmp_path / "run.json")
    _write(tmp_path / "run.json", {"finished": "2026-12-26T07:03:00", "config_sha256": "x"})
    monkeypatch.setattr("sys.argv", ["x", "--split", "test", "--confirm-test"])
    with pytest.raises(SystemExit, match="đã chạy"):
        kw.main()

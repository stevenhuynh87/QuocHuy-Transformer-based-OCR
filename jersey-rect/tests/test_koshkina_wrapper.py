import json
from pathlib import Path

import pytest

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

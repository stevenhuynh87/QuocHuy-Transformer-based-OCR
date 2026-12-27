import pytest

from baselines.score_baseline1 import frame_number, score


@pytest.mark.parametrize(
    ("label", "number"), [("7", 7), ("07", 7), ("99", 99), ("0", -1), ("", -1), ("123", -1)]
)
def test_frame_number(label, number):
    assert frame_number(label) == number


def _detail(number, stage, crops=0):
    return {
        "number": number,
        "stage": stage,
        "n_frames": 10,
        "n_main_subject": 8,
        "n_legible": crops,
        "n_crops": crops,
    }


def test_score_counts_stages_subsets_and_seeds():
    gt = {"1": 1, "2": -1, "3": 10, "4": 22}
    details = {
        "1": _detail(1, "ball"),
        "2": _detail(-1, "no_legible"),
        "3": _detail(10, "read", 2),
        "4": _detail(2, "read", 1),
    }
    base = {k: d["number"] for k, d in details.items()}
    preds = {0: base, 1: {**base, "1": -1}, 2: base}
    frames = {
        "3_1.jpg": {"label": "10", "confidence": 0.9},
        "3_2.jpg": {"label": "1", "confidence": 0.4},
        "4_1.jpg": {"label": "2", "confidence": 0.8},
    }
    heights = {"1": 20.0, "2": 78.5, "3": 100.0, "4": 113.5}
    r = score(preds, details, frames, gt, {"1"}, heights)
    assert r["accuracy_by_seed"] == {"0": 0.75, "1": 0.5, "2": 0.75}
    assert r["accuracy_mean"] == pytest.approx(2 / 3)
    assert preds[r["median_seed"]] == base
    assert r["no_small"] == {"n": 3, "accuracy": pytest.approx(2 / 3)}
    assert {g: v["n"] for g, v in r["height_groups"].items()} == {"1": 1, "2": 1, "3": 1, "4": 1}
    assert r["stages"]["read"] == {"n": 2, "correct": 1, "gt_illegible": 0}
    assert sum(s["n"] for s in r["stages"].values()) == len(gt)
    assert r["frame_flow"]["n_frames"] == 30  # không tính tracklet bóng
    assert r["frame_accuracy_read_frames"] == pytest.approx(1 / 3)
    o = r["oracle_no_ball"]
    assert o["n_tracklets"] == 3
    assert o["oracle_legible"] == pytest.approx(1 / 2)
    assert o["vote_legible_accuracy"] == pytest.approx(1 / 2)

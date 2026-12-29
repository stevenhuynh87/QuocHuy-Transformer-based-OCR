import pytest

from baselines.compare_baseline1 import compare


def _d(number, stage="read", legible=10, crops=10):
    counts = {"n_frames": 20, "n_main_subject": 20, "n_legible": legible, "n_crops": crops}
    return {"number": number, "stage": stage, **counts}


def test_compare_is_new_minus_old_and_counts_lost_crops():
    gt = {"1": 7, "2": 8, "3": 9, "4": 1}
    old = {"1": _d(7), "2": _d(3, crops=5), "3": _d(4), "4": _d(1, "ball", 0, 0)}
    new = {**old, "2": _d(8, crops=9), "3": _d(9)}
    r = compare(old, new, gt)
    assert r["accuracy"] == {"author": 0.5, "per_image": 1.0}
    assert r["diff"] == pytest.approx(0.5)
    assert r["n_changed"] == 2
    assert r["crop_loss"]["author"]["rate"] == pytest.approx(5 / 30)
    assert r["crop_loss"]["per_image"]["n_lost"] == 1

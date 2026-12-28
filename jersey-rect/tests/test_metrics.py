"""Kiểm tra eval/metrics.py bằng các ví dụ tính tay (xem docs/protocol.md)."""

from __future__ import annotations

import numpy as np
import pytest

from eval.metrics import (
    align,
    bootstrap_ci,
    frame_accuracy,
    image_accuracy,
    majority_vote,
    mcnemar_exact,
    oracle_report,
    oracle_tracklet_accuracy,
    paired_bootstrap_ci,
    tracklet_accuracy,
    tracklet_correct,
    tracklet_report,
)

GT = {"0": 10, "1": 7, "2": -1, "3": -1, "4": 23}


# ------------------------------------------------------------------ tracklet accuracy


def test_perfect_prediction() -> None:
    assert tracklet_accuracy(dict(GT), GT) == 1.0


def test_illegible_is_a_class() -> None:
    # đoán -1 đúng cho tracklet -1 được tính điểm; đoán số cho tracklet -1 bị tính sai
    preds = {"0": 10, "1": 7, "2": -1, "3": 5, "4": 23}
    assert tracklet_accuracy(preds, GT) == pytest.approx(4 / 5)


def test_missing_prediction_counts_as_illegible() -> None:
    preds = {"0": 10}  # thiếu 1,2,3,4 -> coi là -1: đúng ở 2 và 3
    assert tracklet_accuracy(preds, GT) == pytest.approx(3 / 5)


def test_extra_ids_ignored_and_key_types() -> None:
    preds = {0: "10", 1: 7.0, "2": "-1", "3": -1, "4": "23", "999": 5}
    gt_int_keys = {int(k): v for k, v in GT.items()}
    assert tracklet_accuracy(preds, gt_int_keys) == 1.0


def test_leading_zero_is_same_number() -> None:
    # SoccerNet lưu số áo là int, nên "07" và 7 là một số
    assert tracklet_accuracy({"a": "07"}, {"a": 7}) == 1.0


def test_non_integer_prediction_rejected() -> None:
    with pytest.raises(ValueError):
        tracklet_accuracy({"a": 7.5}, {"a": 7})


def test_empty_gt_rejected() -> None:
    with pytest.raises(ValueError):
        tracklet_accuracy({}, {})


def test_align_order_and_vector() -> None:
    ids, y, yhat = align({"10": 1, "2": 3}, {"10": 1, "2": 4, "1": -1})
    assert ids == ["1", "2", "10"]
    assert y.tolist() == [-1, 4, 1]
    assert yhat.tolist() == [-1, 3, 1]
    assert tracklet_correct({"10": 1, "2": 3}, {"10": 1, "2": 4, "1": -1}).tolist() == [1, 0, 1]


def test_report_breakdown() -> None:
    # 0: đúng; 1: đọc được nhưng sai số; 2: -1 đoán -1; 3: -1 đoán số; 4: đọc được đoán -1
    preds = {"0": 10, "1": 1, "2": -1, "3": 9, "4": -1}
    r = tracklet_report(preds, GT)
    assert r["n"] == 5 and r["n_legible"] == 3 and r["n_illegible"] == 2
    assert r["accuracy"] == pytest.approx(2 / 5)
    assert r["legible_accuracy"] == pytest.approx(1 / 3)
    assert r["illegible_accuracy"] == pytest.approx(1 / 2)
    assert r["legible_wrong_number"] == 1
    assert r["legible_predicted_illegible"] == 1
    assert r["illegible_predicted_number"] == 1
    # legibility: TP=2 (0,1), FP=1 (3), FN=1 (4), TN=1 (2)
    assert r["legibility_accuracy"] == pytest.approx(3 / 5)
    assert r["legibility_precision"] == pytest.approx(2 / 3)
    assert r["legibility_recall"] == pytest.approx(2 / 3)
    assert r["legibility_f1"] == pytest.approx(2 / 3)


# ------------------------------------------------------------------ frame / image


def test_frame_accuracy_weak_labels() -> None:
    frames = [("0", 10), ("0", -1), ("0", 10), ("1", 1), ("2", -1), ("2", 4)]
    # legible_only: tracklet 0 (3 frame, 2 đúng) + tracklet 1 (1 frame, sai) = 2/4
    assert frame_accuracy(frames, GT) == pytest.approx(2 / 4)
    # tính cả tracklet -1: thêm 2 frame của tracklet 2, 1 đúng -> 3/6
    assert frame_accuracy(frames, GT, legible_only=False) == pytest.approx(3 / 6)


def test_frame_accuracy_no_frames() -> None:
    with pytest.raises(ValueError):
        frame_accuracy([("2", -1)], GT)  # chỉ có tracklet -1 mà legible_only=True


def test_image_accuracy() -> None:
    assert image_accuracy([1, 22, "3"], [1, 2, 3]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        image_accuracy([1], [1, 2])


# ------------------------------------------------------------------ tổng hợp


def test_majority_vote() -> None:
    frames = [("a", 7), ("a", 7), ("a", 1), ("a", -1), ("a", -1), ("a", -1), ("b", -1)]
    assert majority_vote(frames) == {"a": 7, "b": -1}
    # khi -1 được bỏ phiếu, -1 thắng ở a
    assert majority_vote(frames, ignore_illegible=False) == {"a": -1, "b": -1}


def test_majority_vote_weights_and_ties() -> None:
    frames = [("a", 7), ("a", 1)]
    assert majority_vote(frames) == {"a": 1}  # hòa -> số nhỏ hơn
    assert majority_vote(frames, weights=[0.9, 0.2]) == {"a": 7}


def test_oracle_accuracy() -> None:
    frames = [("0", 1), ("0", 10), ("1", 3), ("2", 5), ("3", -1)]
    # đúng: 0 (có 10), 3 (có -1); sai: 1, 2, 4 (không có frame)
    assert oracle_tracklet_accuracy(frames, GT) == pytest.approx(2 / 5)


def test_oracle_bounds_majority() -> None:
    rng = np.random.default_rng(0)
    gt = {str(i): int(rng.integers(-1, 100)) for i in range(50)}
    frames = [(str(i), int(rng.choice([gt[str(i)], 5, -1]))) for i in range(50) for _ in range(7)]
    assert oracle_tracklet_accuracy(frames, gt) >= tracklet_accuracy(majority_vote(frames), gt)


def test_oracle_keep_filter() -> None:
    frames = [("0", 10), ("0", 3), ("1", 7), ("2", 5), ("3", 4)]
    keep = [False, True, True, False, True]
    # giữ: 0 -> {3} sai; 1 -> {7} đúng; 2 -> bị lọc hết, là -1 nên đúng; 3 -> {4} sai; 4 -> sai
    assert oracle_tracklet_accuracy(frames, GT, keep=keep) == pytest.approx(2 / 5)
    with pytest.raises(ValueError):
        oracle_tracklet_accuracy(frames, GT, keep=[True])


def test_oracle_report_splits_legible_and_illegible() -> None:
    frames = [("0", 10), ("1", 3), ("2", -1), ("3", 8), ("4", 23)]
    r = oracle_report(frames, GT, n_null=50)
    assert r["oracle_legible"] == pytest.approx(2 / 3)
    assert r["oracle_illegible"] == pytest.approx(1 / 2)
    assert r["oracle"] == pytest.approx(3 / 5)
    assert r["n_frames_kept"] == 5 and r["n_tracklets"] == 5


def _toy(n_tracklets: int, n_frames: int, informative: bool, seed: int):
    """Tracklet nhãn 0..49; mỗi frame đoán một số ngẫu nhiên trong 0..49.
    informative=True: thêm một frame đoán đúng nhãn cho mỗi tracklet."""
    rng = np.random.default_rng(seed)
    gt = {str(i): int(rng.integers(0, 50)) for i in range(n_tracklets)}
    frames = [(t, int(rng.integers(0, 50))) for t in gt for _ in range(n_frames)]
    if informative:
        frames += [(t, y) for t, y in gt.items()]
    return gt, frames


def test_oracle_null_uninformative_matches_null() -> None:
    # 40 frame/tracklet, 50 lớp: trúng nhãn ở ít nhất một frame khá dễ dù dự đoán vô nghĩa
    gt, frames = _toy(300, 40, informative=False, seed=0)
    r = oracle_report(frames, gt, n_null=100, seed=0)
    assert r["oracle_legible"] > 0.4  # oracle bị thổi phồng
    assert abs(r["headroom_legible"]) < 0.05  # nhưng không hơn mốc null
    assert r["oracle_legible"] <= r["null_oracle_legible_p95"] + 0.02


def test_oracle_null_informative_beats_null() -> None:
    gt, frames = _toy(300, 40, informative=True, seed=0)
    r = oracle_report(frames, gt, n_null=100, seed=0)
    assert r["oracle_legible"] == 1.0
    assert r["headroom_legible"] > 0.3
    assert r["oracle_legible"] > r["null_oracle_legible_p95"]


def test_oracle_null_deterministic() -> None:
    gt, frames = _toy(50, 10, informative=True, seed=1)
    a = oracle_report(frames, gt, n_null=30, seed=3)
    assert a == pytest.approx(oracle_report(frames, gt, n_null=30, seed=3), nan_ok=True)


# ------------------------------------------------------------------ thống kê


def test_bootstrap_ci_contains_mean_and_is_deterministic() -> None:
    c = np.array([1] * 70 + [0] * 30)
    acc, lo, hi = bootstrap_ci(c, n_boot=2000, seed=1)
    assert acc == pytest.approx(0.7)
    assert lo < 0.7 < hi
    assert lo > 0.55 and hi < 0.85
    assert bootstrap_ci(c, n_boot=2000, seed=1) == (acc, lo, hi)


def test_bootstrap_ci_degenerate() -> None:
    assert bootstrap_ci([1, 1, 1], n_boot=100) == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_paired_bootstrap() -> None:
    a = np.array([1, 0, 1, 0] * 25)
    d, lo, hi = paired_bootstrap_ci(a, a, n_boot=500)
    assert (d, lo, hi) == (0.0, 0.0, 0.0)
    b = np.ones(100, dtype=int)
    d, lo, hi = paired_bootstrap_ci(a, b, n_boot=2000)
    assert d == pytest.approx(0.5) and lo > 0
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1, 0], [1])


def test_mcnemar_exact() -> None:
    a = [1, 1, 0, 0, 1]
    assert mcnemar_exact(a, a) == {"b01": 0, "b10": 0, "p_value": 1.0}
    # b01 = 0, b10 = 6 -> p = 2 * 0.5^6 = 0.03125
    a = [1] * 6 + [1] * 4
    b = [0] * 6 + [1] * 4
    r = mcnemar_exact(a, b)
    assert r["b01"] == 0 and r["b10"] == 6
    assert r["p_value"] == pytest.approx(0.03125)
    # b01 = 3, b10 = 5, n = 8 -> p = 2 * P(X<=3) = 2 * 93/256
    a = [0] * 3 + [1] * 5
    b = [1] * 3 + [0] * 5
    assert mcnemar_exact(a, b)["p_value"] == pytest.approx(2 * 93 / 256)


def test_mcnemar_large_n_no_overflow() -> None:
    a = np.r_[np.ones(600), np.zeros(400)]
    b = np.r_[np.zeros(600), np.ones(400)]
    p = mcnemar_exact(a, b)["p_value"]
    assert 0.0 < p < 1e-9

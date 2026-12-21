from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

ILLEGIBLE = -1


def _norm(v) -> int:
    if isinstance(v, bool):
        raise TypeError("No bool")
    if isinstance(v, int | np.integer):
        return int(v)
    if isinstance(v, float):
        if not v.is_integer():
            raise ValueError(f"Not an integer: {v}")
        return int(v)
    return int(str(v).strip())


def align(preds: Mapping, gt: Mapping) -> tuple[list[str], np.ndarray, np.ndarray]:
    p = {str(k): _norm(v) for k, v in preds.items()}
    g = {str(k): _norm(v) for k, v in gt.items()}
    if len(g) != len(gt):
        raise ValueError("Duplicate ID")
    ids = sorted(g, key=lambda s: (len(s), s))
    y = np.array([g[k] for k in ids], dtype=np.int64)
    yhat = np.array([p.get(k, ILLEGIBLE) for k in ids], dtype=np.int64)
    return ids, y, yhat


# Tracklet
def tracklet_correct(preds: Mapping, gt: Mapping) -> np.ndarray:
    _, y, yhat = align(preds, gt)
    return (y == yhat).astype(np.int64)


def tracklet_accuracy(preds: Mapping, gt: Mapping) -> float:
    if len(gt) == 0:
        raise ValueError("Empty grouth truth")
    return float(tracklet_correct(preds, gt).mean())


def tracklet_report(preds: Mapping, gt: Mapping) -> dict[str, float | int]:
    _, y, yhat = align(preds, gt)
    leg, pleg = y != ILLEGIBLE, yhat != ILLEGIBLE
    tp = int(np.sum(leg & pleg))
    fp = int(np.sum(~leg & pleg))
    fn = int(np.sum(leg & ~pleg))
    tn = int(np.sum(~leg & ~pleg))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": int(len(y)),
        "n_legible": int(leg.sum()),
        "n_illegible": int((~leg).sum()),
        "accuracy": float(np.mean(y == yhat)),
        "legible_accuracy": float(np.mean(y[leg] == yhat[leg])) if leg.any() else float("nan"),
        "illegible_accuracy": (
            float(np.mean(yhat[~leg] == ILLEGIBLE)) if (~leg).any() else float("nan")
        ),
        "legibility_accuracy": (tp + tn) / len(y),
        "legibility_precision": prec,
        "legibility_recall": rec,
        "legibility_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "legible_wrong_number": int(np.sum(leg & pleg & (y != yhat))),
        "legible_predicted_illegible": fn,
        "illegible_predicted_number": fp,
    }


# Frame
def frame_accuracy(
    frame_preds: Iterable[tuple[str, int]],
    gt: Mapping,
    legible_only: bool = True,
) -> float:
    gtn = {str(k): _norm(v) for k, v in gt.items()}
    hits = total = 0
    for tid, pred in frame_preds:
        tid = str(tid)
        if tid not in gtn:
            continue
        lab = gtn[tid]
        if legible_only and lab == ILLEGIBLE:
            continue
        hits += int(_norm(pred) == lab)
        total += 1
    if total == 0:
        raise ValueError("No frame")
    return hits / total


def image_accuracy(preds: Sequence, labels: Sequence) -> float:
    if len(preds) != len(labels):
        raise ValueError("preds & labels not on the same length")
    if len(labels) == 0:
        raise ValueError("Rỗng")
    return float(np.mean([_norm(p) == _norm(t) for p, t in zip(preds, labels, strict=False)]))


# Compile
def majority_vote(
    frame_preds: Iterable[tuple[str, int]],
    weights: Iterable[float] | None = None,
    ignore_illegible: bool = True,
) -> dict[str, int]:
    votes: dict[str, Counter] = defaultdict(Counter)
    seen: set[str] = set()
    ws = iter(weights) if weights is not None else None
    for tid, pred in frame_preds:
        w = next(ws) if ws is not None else 1.0
        tid, pred = str(tid), _norm(pred)
        seen.add(tid)
        if ignore_illegible and pred == ILLEGIBLE:
            continue
        votes[tid][pred] += w
    out = {}
    for tid in seen:
        if votes[tid]:
            best = max(votes[tid].values())
            out[tid] = min(k for k, v in votes[tid].items() if v == best)
        else:
            out[tid] = ILLEGIBLE
    return out


def _oracle_hits(
    tids: Sequence[str], preds: Sequence[int], gtn: Mapping[str, int]
) -> dict[str, bool]:
    """Tracklet có số: đúng nếu có frame (đã lọc) đoán đúng số.
    Tracklet -1: đúng nếu không còn frame nào sau khi lọc, hoặc có frame đoán -1."""
    found: dict[str, set[int]] = defaultdict(set)
    for tid, pred in zip(tids, preds, strict=True):
        found[tid].add(pred)
    hits = {}
    for k, y in gtn.items():
        f = found.get(k)
        hits[k] = (not f or ILLEGIBLE in f) if y == ILLEGIBLE else (f is not None and y in f)
    return hits


def _prepare_frames(
    frame_preds: Iterable[tuple[str, int]], keep: Iterable[bool] | None, gtn: Mapping[str, int]
) -> tuple[list[str], np.ndarray]:
    fp = [(str(t), _norm(p)) for t, p in frame_preds]
    if keep is not None:
        k = list(keep)
        if len(k) != len(fp):
            raise ValueError("keep phải cùng độ dài với frame_preds")
        fp = [x for x, m in zip(fp, k, strict=True) if m]
    fp = [x for x in fp if x[0] in gtn]
    return [t for t, _ in fp], np.array([p for _, p in fp], dtype=np.int64)


def _summarize(hits: Mapping[str, bool], gtn: Mapping[str, int]) -> tuple[float, float, float]:
    leg = [hits[k] for k, y in gtn.items() if y != ILLEGIBLE]
    ill = [hits[k] for k, y in gtn.items() if y == ILLEGIBLE]
    nan = float("nan")
    return (
        float(np.mean(list(hits.values()))),
        float(np.mean(leg)) if leg else nan,
        float(np.mean(ill)) if ill else nan,
    )


def oracle_tracklet_accuracy(
    frame_preds: Iterable[tuple[str, int]], gt: Mapping, keep: Iterable[bool] | None = None
) -> float:
    """Oracle-frame accuracy trên các frame còn lại sau bộ lọc `keep` (None = giữ hết).
    Nên dùng `oracle_report` để có thêm mốc null và tách tracklet có số / -1."""
    gtn = {str(k): _norm(v) for k, v in gt.items()}
    tids, preds = _prepare_frames(frame_preds, keep, gtn)
    return _summarize(_oracle_hits(tids, preds, gtn), gtn)[0]


def oracle_report(
    frame_preds: Iterable[tuple[str, int]],
    gt: Mapping,
    keep: Iterable[bool] | None = None,
    n_null: int = 200,
    seed: int = 0,
) -> dict[str, float | int]:
    """Oracle-frame accuracy kèm mốc null (protocol mục 4.4).

    - `keep`: kết quả legibility filter cho từng frame (True = giữ). Oracle chỉ xét frame giữ lại.
    - Mốc null: xáo trộn dự đoán giữa mọi frame đã giữ (giữ nguyên số frame mỗi tracklet),
      tính lại oracle, lặp `n_null` lần. Oracle của một bộ dự đoán không mang thông tin về
      tracklet vẫn đạt mức null, nên phần có nghĩa là oracle - null.
    - Báo riêng tracklet có số (`*_legible`) và tracklet -1 (`*_illegible`).
    """
    gtn = {str(k): _norm(v) for k, v in gt.items()}
    if not gtn:
        raise ValueError("Ground truth rỗng")
    tids, preds = _prepare_frames(frame_preds, keep, gtn)
    acc, leg, ill = _summarize(_oracle_hits(tids, preds, gtn), gtn)

    rng = np.random.default_rng(seed)
    null = (
        np.array(
            [
                _summarize(_oracle_hits(tids, rng.permutation(preds), gtn), gtn)
                for _ in range(n_null)
            ]
        )
        if n_null > 0 and len(preds)
        else np.full((1, 3), np.nan)
    )
    return {
        "n_tracklets": len(gtn),
        "n_frames_kept": len(preds),
        "oracle": acc,
        "oracle_legible": leg,
        "oracle_illegible": ill,
        "null_oracle": float(np.mean(null[:, 0])),
        "null_oracle_legible": float(np.mean(null[:, 1])),
        "null_oracle_illegible": float(np.mean(null[:, 2])),
        "null_oracle_legible_p95": float(np.quantile(null[:, 1], 0.95)),
        "headroom_legible": leg - float(np.mean(null[:, 1])),
    }


def bootstrap_ci(
    correct: Sequence[int] | np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    c = np.asarray(correct, dtype=np.float64)
    if c.ndim != 1 or len(c) == 0:
        raise ValueError("One-dimesional, non-empty")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(c), size=(n_boot, len(c)))
    means = c[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(c.mean()), float(lo), float(hi)


def paired_bootstrap_ci(
    correct_a: Sequence[int] | np.ndarray,
    correct_b: Sequence[int] | np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    a = np.asarray(correct_a, dtype=np.float64)
    b = np.asarray(correct_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("Same length, one-dimesional, non-empty")
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)


def mcnemar_exact(
    correct_a: Sequence[int] | np.ndarray, correct_b: Sequence[int] | np.ndarray
) -> dict[str, float | int]:

    a = np.asarray(correct_a).astype(bool)
    b = np.asarray(correct_b).astype(bool)
    if a.shape != b.shape:
        raise ValueError("Same length")
    b01 = int(np.sum(~a & b))
    b10 = int(np.sum(a & ~b))
    n = b01 + b10
    if n == 0:
        return {"b01": 0, "b10": 0, "p_value": 1.0}
    k = min(b01, b10)
    logs = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
        for i in range(k + 1)
    ]
    m = max(logs)
    tail = math.exp(m) * sum(math.exp(x - m) for x in logs)
    return {"b01": b01, "b10": b10, "p_value": min(1.0, 2.0 * tail)}

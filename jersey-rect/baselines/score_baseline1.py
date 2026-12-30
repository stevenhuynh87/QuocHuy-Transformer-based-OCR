"""Chấm Baseline 1 theo docs/protocol.md từ file dự đoán đã lưu, không chạy lại mô hình.

Đồng thời chép dự đoán từ `outputs/` (không commit) sang `results/predictions/` (commit, protocol 8.3).

python -m baselines.score_baseline1 --split val
python -m baselines.score_baseline1 --split test
python -m baselines.score_baseline1 --split val --config configs/baseline1_fixed.yaml
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from baselines.koshkina_wrapper import DEFAULT_CONFIG, REPO, load_config, load_tracklets, log_path
from data.soccernet_jersey import ILLEGIBLE, SPLIT_DIR, Tracklet, sample_evenly
from eval.metrics import (
    bootstrap_ci,
    frame_accuracy,
    oracle_report,
    tracklet_accuracy,
    tracklet_correct,
    tracklet_report,
)

PAPER_TEST_ACC = 0.8745  # R06 Bảng 9
PRED_DIR = REPO / "results" / "predictions"
PART_BYTES = 1_000_000  # pre-commit chặn file trên 1 MB
HEIGHT_EDGES = (78.5, 96.5, 113.5)  # protocol mục 5.2


def frame_number(label: str) -> int:
    """Số hợp lệ 1–99, còn lại là -1; giống `helpers.is_valid_number` của tác giả."""
    if len(label) > 2 or not label.isdigit():
        return ILLEGIBLE
    return int(label) if int(label) > 0 else ILLEGIBLE


def median_height(t: Tracklet) -> float:
    from PIL import Image

    heights = []
    for path in sample_evenly(t.frames, 8):
        with Image.open(path) as img:
            heights.append(img.size[1])
    return float(np.median(heights))


def stage_table(details: Mapping[str, dict], gt: Mapping[str, int]) -> dict[str, dict]:
    """Mỗi tracklet dừng ở đúng một khâu; đếm số tracklet và số đúng của khâu đó."""
    out: dict[str, Counter] = {}
    for tid, d in details.items():
        row = out.setdefault(d["stage"], Counter(n=0, correct=0, gt_illegible=0))
        row["n"] += 1
        row["correct"] += int(d["number"] == gt[tid])
        row["gt_illegible"] += int(gt[tid] == ILLEGIBLE)
    return {k: dict(v) for k, v in out.items()}


def frame_flow(details: Mapping[str, dict]) -> dict[str, int]:
    keys = ("n_frames", "n_main_subject", "n_legible", "n_crops")
    rows = [d for d in details.values() if d["stage"] != "ball"]
    return {k: sum(d[k] for d in rows) for k in keys}


def subset(gt: Mapping[str, int], ids: set[str]) -> dict[str, int]:
    return {k: v for k, v in gt.items() if k in ids}


def score(
    preds: Mapping[int, Mapping[str, int]],
    details: Mapping[str, dict],
    frames: Mapping[str, dict],
    gt: Mapping[str, int],
    small: set[str],
    heights: Mapping[str, float],
) -> dict:
    accs = {s: tracklet_accuracy(p, gt) for s, p in preds.items()}
    mid = sorted(accs, key=lambda s: (accs[s], s))[len(accs) // 2]
    _, lo, hi = bootstrap_ci(tracklet_correct(preds[mid], gt))
    big = subset(gt, set(gt) - small)
    groups = {}
    for g in range(4):
        ids = {t for t, h in heights.items() if int(np.searchsorted(HEIGHT_EDGES, h, "right")) == g}
        part = subset(gt, ids)
        if part:
            groups[str(g + 1)] = {"n": len(part), "accuracy": tracklet_accuracy(preds[mid], part)}
    # Tracklet do luật quả bóng quyết định không có frame nào được đọc, nên oracle luôn sai ở đó
    # dù vote đúng. Bỏ chúng ở cả oracle lẫn vote để oracle vẫn là cận trên của vote.
    not_ball = subset(gt, {t for t, d in details.items() if d["stage"] != "ball"})
    final = {t: d["number"] for t, d in details.items()}
    vote = tracklet_report(final, not_ball)
    fp = [(name.split("_")[0], frame_number(r["label"])) for name, r in frames.items()]
    return {
        "n": len(gt),
        "accuracy_by_seed": {str(s): a for s, a in accs.items()},
        "accuracy_mean": statistics.fmean(accs.values()),
        "accuracy_std": statistics.stdev(accs.values()) if len(accs) > 1 else 0.0,
        "median_seed": mid,
        "ci95": [lo, hi],
        "report": tracklet_report(preds[mid], gt),
        "no_small": {"n": len(big), "accuracy": tracklet_accuracy(preds[mid], big)},
        "height_groups": groups,
        "stages": stage_table(details, gt),
        "frame_flow": frame_flow(details),
        "frame_accuracy_read_frames": frame_accuracy(fp, gt),
        "oracle_no_ball": {
            **oracle_report(fp, not_ball),
            "vote_accuracy": vote["accuracy"],
            "vote_legible_accuracy": vote["legible_accuracy"],
        },
    }


def load_predictions(work: Path, seeds: Sequence[int]) -> dict[int, dict[str, int]]:
    return {
        s: json.loads((work / f"predictions_seed{s}.json").read_text(encoding="utf-8"))
        for s in seeds
    }


def compact(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def split_parts(obj: Mapping[str, object], max_bytes: int = PART_BYTES) -> list[dict]:
    """Chia dict thành các phần, giữ thứ tự; gộp các phần lại được đúng dict ban đầu."""
    parts: list[dict] = [{}]
    size = 0
    for key, value in obj.items():
        n = len(compact({key: value}).encode("utf-8"))
        if parts[-1] and size + n > max_bytes:
            parts.append({})
            size = 0
        parts[-1][key] = value
        size += n
    return parts


def export_predictions(work: Path, name: str, split: str, seeds: Sequence[int], dest: Path) -> None:
    """Chép nguyên giá trị, chỉ bỏ thụt dòng và chia dự đoán theo frame thành nhiều file."""
    files = {f"seed{s}": f"predictions_seed{s}" for s in seeds}
    files |= {f"details_seed{s}": f"details_seed{s}" for s in seeds}
    objs = {k: json.loads((work / f"{v}.json").read_text("utf-8")) for k, v in files.items()}
    frames = json.loads((work / "frame_predictions.json").read_text(encoding="utf-8"))
    objs |= {f"frames_part{i}": part for i, part in enumerate(split_parts(frames), 1)}
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob(f"{name}_{split}_frames*.json"):
        old.unlink()
    for suffix, obj in objs.items():
        out = dest / f"{name}_{split}_{suffix}.json"
        out.write_text(compact(obj) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = p.parse_args()
    cfg = load_config(args.config)
    work = REPO / cfg["output_dir"] / args.split
    preds = load_predictions(work, cfg["seeds"])
    tracklets = load_tracklets(args.split)
    gt = {t.tid: t.label for t in tracklets}
    small = json.loads((SPLIT_DIR / "soccernet_small_tracklets.json").read_text(encoding="utf-8"))
    folder = "train" if args.split == "val" else "test"
    details = json.loads((work / f"details_seed{cfg['seeds'][0]}.json").read_text(encoding="utf-8"))
    frames = json.loads((work / "frame_predictions.json").read_text(encoding="utf-8"))
    heights = {t.tid: median_height(t) for t in tracklets}
    result = score(preds, details, frames, gt, set(small[folder]) & set(gt), heights)
    result = {"split": args.split, "config": args.config.name, **result}
    if args.split == "test":
        result["paper_accuracy"] = PAPER_TEST_ACC
        result["diff_vs_paper"] = result["accuracy_mean"] - PAPER_TEST_ACC
    export_predictions(work, Path(cfg["output_dir"]).name, args.split, cfg["seeds"], PRED_DIR)
    out = log_path(cfg, args.split, "metrics")
    text = json.dumps(result, indent=1, ensure_ascii=False)
    out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()

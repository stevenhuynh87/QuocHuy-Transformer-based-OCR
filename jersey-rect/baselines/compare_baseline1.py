"""So Baseline 1 đã sửa lỗi bbox với bản gốc, từ `results/predictions/`, không chạy lại mô hình.

python -m baselines.compare_baseline1 --split val
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping

from baselines.koshkina_wrapper import REPO, load_tracklets
from baselines.score_baseline1 import PRED_DIR, frame_flow
from eval.metrics import mcnemar_exact, paired_bootstrap_ci, tracklet_accuracy, tracklet_correct


def crop_loss(details: Mapping[str, dict]) -> dict:
    """Frame đọc được nhưng không cắt được thân (keypoint kém tin cậy hoặc crop rỗng)."""
    flow = frame_flow(details)
    lost = flow["n_legible"] - flow["n_crops"]
    return {"n_legible": flow["n_legible"], "n_lost": lost, "rate": lost / flow["n_legible"]}


def compare(old: Mapping[str, dict], new: Mapping[str, dict], gt: Mapping[str, int]) -> dict:
    a = {t: d["number"] for t, d in old.items()}
    b = {t: d["number"] for t, d in new.items()}
    ca, cb = tracklet_correct(a, gt), tracklet_correct(b, gt)
    diff, lo, hi = paired_bootstrap_ci(ca, cb)
    return {
        "n": len(gt),
        "accuracy": {"author": tracklet_accuracy(a, gt), "per_image": tracklet_accuracy(b, gt)},
        "diff": diff,
        "ci95": [lo, hi],
        "mcnemar": mcnemar_exact(ca, cb),
        "n_changed": sum(a[t] != b[t] for t in gt),
        "stages": {
            "author": dict(Counter(d["stage"] for d in old.values())),
            "per_image": dict(Counter(d["stage"] for d in new.values())),
        },
        "crop_loss": {"author": crop_loss(old), "per_image": crop_loss(new)},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], required=True)
    split = p.parse_args().split
    gt = {t.tid: t.label for t in load_tracklets(split)}
    out = {}
    for seed in (0, 1, 2):
        old, new = (
            json.loads((PRED_DIR / f"{n}_{split}_details_seed{seed}.json").read_text("utf-8"))
            for n in ("baseline1", "baseline1_fixed")
        )
        out[str(seed)] = compare(old, new, gt)
    text = json.dumps({"split": split, "by_seed": out}, indent=1, ensure_ascii=False)
    path = REPO / "reports" / "logs" / f"S04_baseline1_fixed_vs_baseline1_{split}.json"
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out["0"], indent=1), "\nseeds equal:", out["0"] == out["1"] == out["2"])


if __name__ == "__main__":
    main()

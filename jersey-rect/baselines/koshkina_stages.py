"""Các bước của pipeline Koshkina chạy bằng hàm gốc của tác giả.

File này chạy trong env `jnr` (Python 3.8), thư mục hiện tại là thư mục pipeline gốc.
`koshkina_wrapper.py` gọi nó bằng subprocess; không import từ code của jersey-rect.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def balls(args):
    import helpers
    import numpy as np

    for seed in args.seeds:
        np.random.seed(seed)
        helpers.identify_soccer_balls(args.images, os.path.join(args.out, f"balls_seed{seed}.json"))


def legible(args):
    import legibility_classifier as lc

    filtered = read_json(args.filtered)
    scores, kept = {}, {}
    for tid in sorted(filtered, key=int):
        paths = [os.path.join(args.images, tid, name) for name in filtered[tid]]
        # threshold=-1: hàm gốc trả điểm thô; so với ngưỡng sau, giống phép (outputs > threshold).
        raw = lc.run(paths, args.model, threshold=-1, arch=args.arch)
        scores[tid] = {os.path.basename(p): s for p, s in zip(paths, raw)}  # noqa: B905
        good = [p for p, s in zip(paths, raw) if s > args.threshold]  # noqa: B905
        if good:
            kept[tid] = good
    write_json(scores, os.path.join(args.out, "legible_scores.json"))
    write_json(kept, os.path.join(args.out, "legible.json"))


def pose_input(args):
    import helpers

    kept = read_json(os.path.join(args.out, "legible.json"))
    files = [p for paths in kept.values() for p in paths]
    out = os.path.join(args.out, "pose_input.json")
    if args.bbox == "author":
        # `generate_json` của tác giả không tăng ann_id nên mọi ảnh dùng chung bbox của ảnh CUỐI
        # danh sách. Thêm ảnh cuối của cả split vào cuối mỗi lượt để giống chạy một lần. Khâu
        # crop bỏ qua ảnh thêm này vì nó không nằm trong legible.json của lượt.
        helpers.generate_json([*files, args.last_image], out)
        return
    helpers.generate_json(files, out)
    data = read_json(out)
    for i, (img, ann) in enumerate(zip(data["images"], data["annotations"])):  # noqa: B905
        assert ann["image_id"] == img["id"]
        ann["id"] = i
    write_json(data, out)


def crops(args):
    import helpers

    dest = os.path.join(args.out, "crops", "imgs")
    os.makedirs(dest, exist_ok=True)
    kept = read_json(os.path.join(args.out, "legible.json"))
    helpers.generate_crops(os.path.join(args.out, "pose_results.json"), dest, kept)


def combine(args):
    import helpers

    final, full = helpers.process_jersey_id_predictions(
        os.path.join(args.out, "str_results.json"), useBias=bool(args.use_bias)
    )
    out = {}
    for tid, number in final.items():
        info = full.get(tid)
        votes = {}
        if info is not None:
            pairs = zip(info["unique"], info["weights"])  # noqa: B905 (Python 3.8)
            votes = {str(int(n)): float(w) for n, w in pairs}
        out[tid] = {"number": int(number), "votes": votes}
    write_json(out, os.path.join(args.out, "votes.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["balls", "legible", "pose_input", "crops", "combine"])
    p.add_argument("--images")
    p.add_argument("--out", required=True)
    p.add_argument("--filtered")
    p.add_argument("--model")
    p.add_argument("--arch", default="resnet34")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--bbox", choices=["author", "per_image"], default="author")
    p.add_argument("--last-image")
    p.add_argument("--use-bias", type=int, default=1)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = p.parse_args()
    globals()[args.stage](args)


if __name__ == "__main__":
    main()

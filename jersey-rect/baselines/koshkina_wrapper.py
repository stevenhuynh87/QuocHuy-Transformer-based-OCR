"""Bọc pipeline gốc Koshkina & Elder (R06) theo interface của repo.

Nhận danh sách `Tracklet`, trả số áo và confidence cho từng tracklet. Mỗi khâu chạy bằng script
hoặc hàm gốc trong env riêng của nó; file này chỉ sắp xếp thứ tự, chia lượt và ghi log.

    python -m baselines.koshkina_wrapper --split val
    python -m baselines.koshkina_wrapper --split test --confirm-test

Mặc định là bản gốc (`configs/baseline1.yaml`); bản sửa lỗi bbox: thêm
`--config configs/baseline1_fixed.yaml`.

Khác với `main.py` gốc (không đổi kết quả): chạy trên Python của từng env thay vì `conda run`, chia tracklet thành các lượt để chạy tiếp được khi bị
ngắt, lưu điểm legibility thô, và đặt seed cho bước lọc bóng (bản gốc không đặt).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from data.soccernet_jersey import DEFAULT_ROOT, ILLEGIBLE, Tracklet, list_tracklets, load_split

REPO = Path(__file__).resolve().parents[1]
STAGES = Path(__file__).with_name("koshkina_stages.py")
DEFAULT_CONFIG = REPO / "configs" / "baseline1.yaml"
# Các phần config quyết định kết quả trước khâu pose, phải trùng nhau mới được dùng lại.
FILTER_KEYS = ("pipeline", "envs", "gaussian", "legibility", "seeds", "shard_size")


@dataclass
class Prediction:
    """Dự đoán cho một tracklet.

    `confidence`: tỷ trọng phiếu (đã nhân confidence và bias) của số thắng, trong [0, 1];
    None khi số đến từ luật quả bóng hoặc khi pipeline từ chối (-1).
    `stage`: khâu quyết định: ball, no_legible, no_crop, no_valid_read, low_votes, read.
    """

    number: int
    confidence: float | None
    stage: str
    n_frames: int = 0
    n_main_subject: int = 0
    n_legible: int = 0
    n_crops: int = 0
    votes: dict[str, float] = field(default_factory=dict)


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def log_path(cfg: dict, split: str, kind: str) -> Path:
    """`reports/logs/S04_<tên output_dir>_<split>_<run|metrics>.json`, riêng cho từng cấu hình."""
    return REPO / "reports" / "logs" / f"S04_{Path(cfg['output_dir']).name}_{split}_{kind}.json"


def _read(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
    tmp.replace(path)


def link_dir(target: Path, link: Path) -> None:
    """Junction trên Windows (không cần quyền admin), symlink ở hệ khác. Không sao chép ảnh."""
    if link.exists():
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def make_shards(ids: Sequence[str], size: int) -> list[list[str]]:
    if size < 1:
        raise ValueError("shard_size phải >= 1")
    ordered = sorted(ids, key=int)
    return [ordered[i : i + size] for i in range(0, len(ordered), size)]


def reuse_filters(cfg: dict, source_cfg: dict, source: Path, work: Path) -> None:
    """Chép kết quả các khâu trước pose (balls, reid, gauss, legible) từ lần chạy `source`."""
    diff = [k for k in FILTER_KEYS if cfg[k] != source_cfg[k]]
    if diff:
        raise ValueError(f"Không dùng lại được khâu lọc, config khác ở: {diff}")
    if not (source / "ids.json").is_file():
        raise FileNotFoundError(f"Chưa có kết quả ở {source}")
    names = ["reid.done", "gauss.done", "legible_scores.json", "legible.json", "legible.done"]
    files = [source / "ids.json", source / "balls" / "balls.done"]
    files += [source / "balls" / f"balls_seed{s}.json" for s in cfg["seeds"]]
    files += [d / n for d in sorted(source.glob("shard_*")) for n in names]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"Lần chạy nguồn chưa xong, thiếu: {missing[:5]}")
    for f in files:
        dest = work / f.relative_to(source)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)


def last_legible_image(legible: dict[str, list[str]]) -> str | None:
    """Ảnh cuối trong danh sách pose của `main.py` gốc (tracklet theo thứ tự `os.listdir`).

    Code gốc dùng kích thước của ảnh này làm bbox cho mọi ảnh, xem `koshkina_stages.pose_input`.
    """
    return legible[max(legible)][-1] if legible else None


def decide(is_ball: bool, counts: dict[str, int], vote: dict | None) -> Prediction:
    """Gộp kết quả các khâu thành dự đoán cuối, theo `consolidated_results` của tác giả."""
    votes = dict(vote["votes"]) if vote else {}
    if is_ball:  # luật quả bóng của tác giả ghi đè mọi khâu khác
        return Prediction(1, None, "ball", **counts)
    if vote is None:
        stage = "no_legible" if counts["n_legible"] == 0 else "no_crop"
        return Prediction(ILLEGIBLE, None, stage, **counts)
    number = int(vote["number"])
    if number == ILLEGIBLE:
        stage = "low_votes" if votes else "no_valid_read"
        return Prediction(ILLEGIBLE, None, stage, votes=votes, **counts)
    confidence = votes[str(number)] / sum(votes.values())
    return Prediction(number, confidence, "read", votes=votes, **counts)


class KoshkinaPipeline:
    def __init__(self, config: dict, work_dir: Path | str) -> None:
        self.cfg = config
        self.work = Path(work_dir).resolve()
        self.dir = Path(os.environ.get("KOSHKINA_PIPELINE_DIR", config["pipeline"]["dir"]))
        if not self.dir.is_absolute():
            self.dir = REPO / self.dir
        self.envs = Path(os.environ.get("CONDA_ENVS_DIR", config["envs"]["root"]))
        self._check()

    def _check(self) -> None:
        c = self.cfg
        need = [
            self.dir / c["legibility"]["model"],
            self.dir / c["str"]["checkpoint"],
            self.dir / "pose/ViTPose" / c["pose"]["checkpoint"],
        ]
        missing = [str(p) for p in need if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Thiếu weights: {missing}. Đặt KOSHKINA_PIPELINE_DIR tới bản cài ở S01."
            )
        head = self._git("rev-parse", "HEAD").strip()
        if head != c["pipeline"]["commit"]:
            raise RuntimeError(f"Pipeline ở commit {head}, config ghi {c['pipeline']['commit']}")

    def _git(self, *args: str) -> str:
        r = subprocess.run(
            ["git", "-C", str(self.dir), *args], capture_output=True, text=True, check=True
        )
        return r.stdout

    def provenance(self) -> dict:
        return {
            "pipeline_dir": str(self.dir),
            "pipeline_commit": self._git("rev-parse", "HEAD").strip(),
            "pipeline_diff": self._git("diff", "HEAD"),
        }

    def _run(self, env: str, args: Sequence, log: Path) -> None:
        root = self.envs / self.cfg["envs"][env]
        exe = root / "python.exe" if os.name == "nt" else root / "bin" / "python"
        path = [root, root / "Library/bin", root / "Scripts", root / "bin"]
        environ = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONNOUSERSITE": "1"}
        environ["PATH"] = os.pathsep.join([*map(str, path), os.environ.get("PATH", "")])
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8") as f:
            r = subprocess.run(
                [str(exe), *map(str, args)],
                cwd=self.dir,
                env=environ,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if r.returncode != 0:
            tail = log.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"Khâu {log.stem} lỗi (mã {r.returncode}), log {log}:\n{tail}")

    def _stage(self, name: str, folder: Path, fn) -> None:
        """Chạy một khâu nếu chưa xong; ghi thời gian vào `<khâu>.done`."""
        done = folder / f"{name}.done"
        if done.exists():
            return
        t0 = time.time()
        fn(folder / "logs" / f"{name}.log")
        _write({"seconds": round(time.time() - t0, 1)}, done)
        print(f"{datetime.now():%H:%M:%S} {folder.name} {name} {time.time() - t0:.0f}s", flush=True)

    def _run_filters(self, tracklets: Sequence[Tracklet], out: Path) -> None:
        """Lọc đối tượng chính và legibility cho một lượt."""
        c = self.cfg
        images, feat = out / "images", out / "features"
        for t in tracklets:
            link_dir(t.frames[0].parent, images / t.tid)
        g = c["gaussian"]
        filtered = feat / f"main_subject_gauss_th={float(g['threshold'])}_r={g['rounds']}.json"

        def reid(log):
            a = ["centroid_reid.py", "--tracklets_folder", images, "--output_folder", feat]
            self._run("reid", a, log)

        def gauss(log):
            a = ["gaussian_outliers.py", "--tracklets_folder", images, "--output_folder", feat]
            a += ["--threshold", g["threshold"], "--rounds", g["rounds"]]
            self._run("main", a, log)
            for npy in feat.glob("*_features.npy"):  # khoảng 8 KB mỗi frame, không dùng nữa
                npy.unlink()

        def legible(log):
            m = c["legibility"]
            a = [STAGES, "legible", "--images", images, "--out", out, "--filtered", filtered]
            a += ["--model", m["model"], "--arch", m["arch"], "--threshold", m["threshold"]]
            self._run("main", a, log)

        for fn in (reid, gauss, legible):
            self._stage(fn.__name__, out, fn)

    def _run_readers(self, out: Path, last_image: str | None) -> None:
        """Pose, crop thân, PARSeq và gộp phiếu cho một lượt."""
        c = self.cfg
        vit = self.dir / "pose/ViTPose"

        def pose(log):
            if not _read(out / "legible.json"):
                _write({"pose_results": []}, out / "pose_results.json")
                return
            a = [STAGES, "pose_input", "--out", out, "--bbox", c["pose"]["bbox"]]
            a += ["--last-image", last_image]
            self._run("main", a, log.with_name("pose_in.log"))
            a = ["pose.py", vit / c["pose"]["config"], vit / c["pose"]["checkpoint"]]
            a += ["--img-root", "/", "--json-file", out / "pose_input.json"]
            self._run("pose", [*a, "--out-json", out / "pose_results.json"], log)

        def crops(log):
            self._run("main", [STAGES, "crops", "--out", out], log)

        def read(log):
            a = ["str.py", c["str"]["checkpoint"], f"--data_root={out / 'crops'}"]
            a += ["--batch_size=1", "--inference", "--result_file", out / "str_results.json"]
            self._run("str", a, log)

        def combine(log):
            bias = int(c["combine"]["use_bias"])
            self._run("main", [STAGES, "combine", "--out", out, "--use-bias", bias], log)

        for fn in (pose, crops, read, combine):
            self._stage(fn.__name__, out, fn)

    def predict(self, tracklets: Sequence[Tracklet]) -> dict[int, dict[str, Prediction]]:
        """Trả `{seed: {tracklet_id: Prediction}}`."""
        seeds = list(self.cfg["seeds"])
        by_id = {t.tid: t for t in tracklets}
        if any(not t.frames for t in tracklets):
            raise ValueError("Có tracklet không có frame")
        ids_file = self.work / "ids.json"
        ids = sorted(by_id, key=int)
        if ids_file.exists() and _read(ids_file) != ids:
            raise RuntimeError(f"{self.work} chứa kết quả của tập tracklet khác")
        _write(ids, ids_file)

        ball_dir = self.work / "balls"
        for t in tracklets:
            link_dir(t.frames[0].parent, ball_dir / "images" / t.tid)

        def balls(log):
            a = [STAGES, "balls", "--images", ball_dir / "images", "--out", ball_dir, "--seeds"]
            self._run("main", [*a, *seeds], log)

        self._stage("balls", ball_dir, balls)
        ball_sets = {s: set(_read(ball_dir / f"balls_seed{s}.json")["ball_tracks"]) for s in seeds}
        # Bóng ở mọi seed thì không cần chạy tiếp: tác giả gán 1 bất kể các khâu sau.
        always_ball = set.intersection(*ball_sets.values())

        shards = make_shards([i for i in ids if i not in always_ball], self.cfg["shard_size"])
        counts = {i: self._counts(len(by_id[i].frames)) for i in ids}
        votes: dict[str, dict] = {}
        outs = [self.work / f"shard_{k:03d}" for k in range(len(shards))]
        legible: dict[str, list[str]] = {}
        for shard, out in zip(shards, outs, strict=True):
            self._run_filters([by_id[i] for i in shard], out)
            legible.update(_read(out / "legible.json"))
        last = last_legible_image(legible)
        for shard, out in zip(shards, outs, strict=True):
            self._run_readers(out, last)
            self._collect(shard, out, counts, votes)
        return {
            s: {i: decide(i in ball_sets[s], counts[i], votes.get(i)) for i in ids} for s in seeds
        }

    @staticmethod
    def _counts(n: int) -> dict[str, int]:
        return {"n_frames": n, "n_main_subject": 0, "n_legible": 0, "n_crops": 0}

    @staticmethod
    def _collect(shard: Sequence[str], out: Path, counts: dict, votes: dict) -> None:
        scores, kept = _read(out / "legible_scores.json"), _read(out / "legible.json")
        reads: dict[str, int] = {}
        for name in _read(out / "str_results.json"):
            tid = name.split("_")[0]
            reads[tid] = reads.get(tid, 0) + 1
        for i in shard:
            counts[i]["n_main_subject"] = len(scores[i])
            counts[i]["n_legible"] = len(kept.get(i, []))
            counts[i]["n_crops"] = reads.get(i, 0)
        votes.update(_read(out / "votes.json"))

    def frame_predictions(self) -> dict[str, dict]:
        """Dự đoán từng frame qua legibility: `{tên ảnh: {label, confidence}}` (label thô)."""
        out = {}
        for path in sorted(self.work.glob("shard_*/str_results.json")):
            for name, r in _read(path).items():
                conf = 1.0
                for x in r["confidence"][:-1]:  # bỏ xác suất token kết thúc, như code gốc
                    conf *= float(x)
                out[name] = {"label": r["label"], "confidence": conf}
        return out


def load_tracklets(split: str, root: Path | str = DEFAULT_ROOT) -> list[Tracklet]:
    if split == "val":
        return list_tracklets(root, "train", ids=load_split()["val"])
    if split == "test":
        return list_tracklets(root, "test")
    raise ValueError(f"Split không hợp lệ: {split}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--confirm-test", action="store_true", help="bắt buộc khi chạy test")
    args = p.parse_args()
    cfg = load_config(args.config)
    sha = hashlib.sha256(args.config.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    run_log = log_path(cfg, args.split, "run")
    if args.split == "test":
        if not args.confirm_test:
            sys.exit(
                "Protocol mục 8: mỗi cấu hình chạy test một lần. "
                "Thêm --confirm-test nếu đã chốt config."
            )
        if run_log.exists():
            log = _read(run_log)
            if log.get("finished") or log["config_sha256"] != sha:
                sys.exit(f"Test đã chạy, xem {run_log}")

    work = REPO / cfg["output_dir"] / args.split
    pipe = KoshkinaPipeline(cfg, work)
    started = datetime.now().isoformat(timespec="seconds")
    run = {"split": args.split, "config": args.config.name, "config_sha256": sha}
    run |= {"started": started, "finished": None, **pipe.provenance()}
    if cfg.get("reuse_filters_from"):
        source_cfg = load_config(REPO / cfg["reuse_filters_from"])
        source = REPO / source_cfg["output_dir"] / args.split
        reuse_filters(cfg, source_cfg, source, work)
        run["reused_filters_from"] = f"{source_cfg['output_dir']}/{args.split}"
    if run_log.exists():  # chạy tiếp sau khi bị ngắt: giữ giờ bắt đầu cũ
        run["started"] = _read(run_log)["started"]
    _write(run, run_log)

    preds = pipe.predict(load_tracklets(args.split))
    for seed, by_id in preds.items():
        _write({i: q.number for i, q in by_id.items()}, work / f"predictions_seed{seed}.json")
        _write({i: asdict(q) for i, q in by_id.items()}, work / f"details_seed{seed}.json")
    _write(pipe.frame_predictions(), work / "frame_predictions.json")
    seconds: dict[str, float] = {}
    for done in work.glob("*/*.done"):
        seconds[done.stem] = round(seconds.get(done.stem, 0) + _read(done)["seconds"], 1)
    run |= {"finished": datetime.now().isoformat(timespec="seconds"), "stage_seconds": seconds}
    _write(run, run_log)
    print(f"Xong {args.split}: {work}", flush=True)


if __name__ == "__main__":
    main()

"""Experiment logging: a console logger plus a thin TensorBoard wrapper.

Usage::

    from utils.logging import ExperimentLogger, get_logger

    log = get_logger(__name__)
    with ExperimentLogger("parseq_baseline", config=cfg) as exp:
        exp.log_metrics({"train/loss": loss, "train/lr": lr}, step=step)
        exp.log_image("val/rectified", img, step=step)

Runs are written to ``runs/<run_name>/`` (git-ignored). View with ``tensorboard --logdir runs``.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(
    name: str = "jersey_rect", level: int = logging.INFO, log_file: str | Path | None = None
) -> logging.Logger:
    """Console (and optional file) logger with a consistent format."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested config into ``{"a/b": v}`` for TensorBoard hparams."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            out.update(_flatten(v, key))
        elif isinstance(v, int | float | str | bool):
            out[key] = v
        else:
            out[key] = str(v)
    return out


def _to_scalar(value: Any) -> float:
    """Accept Python numbers, NumPy scalars and 0-d tensors."""
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


class ExperimentLogger:
    """Log metrics, hyper-parameters, images and text to TensorBoard."""

    def __init__(
        self,
        run_name: str | None = None,
        config: Mapping[str, Any] | None = None,
        log_dir: str | Path = "runs",
    ) -> None:
        from torch.utils.tensorboard import SummaryWriter

        self.run_name = run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.config = dict(config or {})
        self.log_dir = Path(log_dir) / self.run_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        if self.config:
            self.writer.add_text("config", _config_markdown(self.config), 0)

    def log_metrics(self, metrics: Mapping[str, Any], step: int) -> None:
        """Log a dict of scalars, e.g. ``{"train/loss": 0.3, "val/acc": 0.91}``."""
        for k, v in metrics.items():
            self.writer.add_scalar(k, _to_scalar(v), step)

    def log_hparams(self, hparams: Mapping[str, Any], final_metrics: Mapping[str, Any]) -> None:
        """Record hparams with final results (shown in the HParams tab)."""
        scalars = {k: _to_scalar(v) for k, v in final_metrics.items()}
        self.writer.add_hparams(_flatten(hparams), scalars, run_name=".")

    def log_image(self, tag: str, image: Any, step: int, dataformats: str = "CHW") -> None:
        """Log one image (tensor or array, ``CHW`` by default, values in [0, 1] or uint8)."""
        arr = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
        self.writer.add_image(tag, arr, step, dataformats=dataformats)

    def log_images(self, tag: str, images: Any, step: int, dataformats: str = "NCHW") -> None:
        """Log a batch of images as a grid (e.g. input vs. rectified crops)."""
        arr = images.detach().cpu().numpy() if hasattr(images, "detach") else np.asarray(images)
        self.writer.add_images(tag, arr, step, dataformats=dataformats)

    def log_text(self, tag: str, text: str, step: int = 0) -> None:
        self.writer.add_text(tag, text, step)

    def finish(self) -> None:
        self.writer.flush()
        self.writer.close()

    def __enter__(self) -> ExperimentLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.finish()


def _config_markdown(config: Mapping[str, Any]) -> str:
    rows = "\n".join(f"| {k} | {v} |" for k, v in _flatten(config).items())
    return f"| key | value |\n|---|---|\n{rows}"

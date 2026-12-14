"""Same seed must give the same random numbers; a different seed must not."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from utils.seed import make_generator, seed_everything


def _draw() -> tuple[float, np.ndarray, torch.Tensor]:
    return random.random(), np.random.rand(5), torch.rand(5)


def test_same_seed_same_numbers() -> None:
    seed_everything(123)
    a = _draw()
    seed_everything(123)
    b = _draw()
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])
    assert torch.equal(a[2], b[2])


def test_different_seed_different_numbers() -> None:
    seed_everything(1)
    a = _draw()
    seed_everything(2)
    b = _draw()
    assert not torch.equal(a[2], b[2])


def test_returns_seed_and_sets_deterministic_flags() -> None:
    assert seed_everything(7, deterministic=True) == 7
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
    assert torch.are_deterministic_algorithms_enabled()


def test_generator_shuffle_is_reproducible() -> None:
    p1 = torch.randperm(10, generator=make_generator(42))
    p2 = torch.randperm(10, generator=make_generator(42))
    assert torch.equal(p1, p2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_same_seed_same_numbers_cuda() -> None:
    seed_everything(123)
    a = torch.rand(5, device="cuda")
    seed_everything(123)
    b = torch.rand(5, device="cuda")
    assert torch.equal(a, b)

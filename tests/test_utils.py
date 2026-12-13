"""Тесты общих утилит."""

import random

import pytest

from nir.utils import resolve_device, set_seed


def test_resolve_device_explicit():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("mps") == "mps"
    assert resolve_device("cuda") == "cuda"
    assert resolve_device("CPU") == "cpu"


def test_resolve_device_invalid():
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_resolve_device_auto_returns_valid_device():
    # В венве И-1 PyTorch не установлен → auto = cpu; в общем случае результат
    # обязан быть одним из допустимых устройств.
    assert resolve_device("auto") in {"cpu", "mps", "cuda"}


def test_set_seed_reproducible():
    set_seed(42)
    first = random.random()
    set_seed(42)
    second = random.random()
    assert first == second

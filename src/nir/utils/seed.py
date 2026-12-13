"""Фиксация генераторов случайных чисел для воспроизводимости."""

import random


def set_seed(seed: int) -> None:
    """Зафиксировать seed для random, numpy и torch (если эти библиотеки установлены)."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass

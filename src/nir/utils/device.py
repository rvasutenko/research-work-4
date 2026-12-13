"""Выбор устройства вычислений cpu / mps / cuda."""

VALID_DEVICES = ("cpu", "mps", "cuda")


def resolve_device(preference: str = "auto") -> str:
    """Определить устройство по предпочтению из конфига.

    - явное значение ``cpu`` / ``mps`` / ``cuda`` возвращается как есть;
    - ``auto`` выбирает cuda → mps → cpu, если установлен PyTorch, иначе cpu.
    """
    value = preference.lower()
    if value in VALID_DEVICES:
        return value
    if value != "auto":
        raise ValueError(
            f"Invalid device: {preference!r}. Expected one of {VALID_DEVICES} or 'auto'."
        )
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

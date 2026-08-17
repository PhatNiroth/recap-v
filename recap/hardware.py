from __future__ import annotations

import functools
import logging

log = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def cuda_device_count() -> int:
    """CUDA GPUs visible to CTranslate2, which is what faster-whisper runs on."""
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception as exc:  # missing driver, no ctranslate2, broken install
        log.debug("CUDA probe failed: %s", exc)
        return 0


def resolve_device(requested: str) -> str:
    """'auto' picks CUDA when it is actually usable; 'cuda' is honoured but warns if absent."""
    if requested == "auto":
        return "cuda" if cuda_device_count() else "cpu"
    if requested == "cuda" and not cuda_device_count():
        log.warning("--device cuda was requested but no CUDA device is visible; falling back to CPU")
        return "cpu"
    return requested


def resolve_compute_type(requested: str, device: str) -> str:
    if requested != "auto":
        return requested
    # float16 is the native tensor-core path on a 30-series card; int8 is the CPU default.
    return "float16" if device == "cuda" else "int8"


def resolve_whisper_model(requested: str, device: str) -> str:
    """A GPU can afford the accurate model; CPU cannot without a large time cost."""
    if requested != "auto":
        return requested
    return "large-v3" if device == "cuda" else "base"


def describe(device: str) -> str:
    if device != "cuda":
        return "CPU"
    count = cuda_device_count()
    return f"CUDA ({count} device{'s' if count != 1 else ''})"

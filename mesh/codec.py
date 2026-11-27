"""Tensor wire codec — safetensors only, never pickle.

Every payload in this system arrives from a machine we do not control. That
rules out ``torch.save``/``pickle``: a pickle payload is a program, and the
only thing standing between a stranger and code execution is a flag someone
will eventually flip.

safetensors is a flat, header-described tensor container. It cannot express
arbitrary objects, so there is nothing to execute.

Wire format
-----------
``encode()`` produces one safetensors blob. For int8 mode each tensor ``t`` is
stored as two entries::

    t              int8    quantised values
    t.__scale__    float32 one element, multiply after dequantising

The suffix is stripped on decode. Nothing else in the payload is trusted.
"""

from __future__ import annotations

import torch
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

SCALE_SUFFIX = ".__scale__"
MODES = ("none", "int8")

# Refuse absurd payloads before allocating. A LoRA adapter for a 7B model is
# tens of MB; 512 MB is far beyond anything legitimate.
MAX_PAYLOAD_BYTES = 512 * 1024 * 1024


class CodecError(ValueError):
    """Malformed or oversized payload."""


def _prep(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to("cpu").contiguous()


def encode(tensors: dict[str, torch.Tensor], mode: str = "int8") -> bytes:
    """Serialise a state dict or delta for the wire."""
    if mode not in MODES:
        raise CodecError(f"unknown mode {mode!r}; expected one of {MODES}")
    if not tensors:
        return st_save({})

    out: dict[str, torch.Tensor] = {}
    for name, t in tensors.items():
        if not isinstance(t, torch.Tensor):
            raise CodecError(f"{name!r} is not a tensor")
        t = _prep(t)
        if mode == "none":
            out[name] = (
                t.to(torch.float32)
                if t.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                else t
            )
        else:
            scale = float(t.float().abs().max()) / 127.0
            if scale <= 0.0:
                out[name] = torch.zeros_like(t, dtype=torch.int8)
                out[name + SCALE_SUFFIX] = torch.tensor([0.0], dtype=torch.float32)
            else:
                out[name] = (t.float() / scale).round().clamp(-127, 127).to(torch.int8)
                out[name + SCALE_SUFFIX] = torch.tensor([scale], dtype=torch.float32)
    return st_save(out)


def decode(blob: bytes, mode: str = "int8") -> dict[str, torch.Tensor]:
    """Inverse of :func:`encode`. Never executes anything from the payload."""
    if len(blob) > MAX_PAYLOAD_BYTES:
        raise CodecError(f"payload {len(blob)} bytes exceeds limit {MAX_PAYLOAD_BYTES}")
    if mode not in MODES:
        raise CodecError(f"unknown mode {mode!r}")
    try:
        raw = st_load(blob)
    except Exception as exc:  # safetensors raises its own types
        raise CodecError(f"not a valid safetensors payload: {exc}") from exc

    if mode == "none":
        return raw

    out: dict[str, torch.Tensor] = {}
    for name, t in raw.items():
        if name.endswith(SCALE_SUFFIX):
            continue
        scale = raw.get(name + SCALE_SUFFIX)
        if scale is None:
            raise CodecError(f"missing scale for {name!r}")
        if t.dtype != torch.int8:
            raise CodecError(f"{name!r} should be int8 in int8 mode, got {t.dtype}")
        out[name] = t.float() * float(scale.reshape(-1)[0])
    return out


def payload_size(tensors: dict[str, torch.Tensor], mode: str) -> int:
    """Wire size without actually serialising (for planning and logging)."""
    n = sum(t.numel() for t in tensors.values())
    if mode == "int8":
        return n + 4 * len(tensors) + 64 * len(tensors)  # int8 + scales + header
    return 4 * n + 64 * len(tensors)

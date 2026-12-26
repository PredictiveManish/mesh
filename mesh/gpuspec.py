"""Datasheet-verified dense peak TFLOPS lookup per GPU model and precision.

All Tensor Core figures are **dense** (without 2:4 structured sparsity) using
FP32 accumulation, matching standard PyTorch mixed-precision training.
Unknown GPUs always return ``None`` — never guess a peak number.
"""

from __future__ import annotations

# Dense BF16 peak TFLOPS (FP32 accumulate, no 2:4 sparsity).
# Turing GTX 16xx lacks native BF16 hardware, so it is absent here.
PEAK_BF16_TFLOPS: dict[str, float] = {
    "RTX 3050": 18.2,
    "RTX 3060": 25.5,
    "RTX 3070": 40.6,
    "RTX 4060 Ti": 44.1,
    "RTX 4060": 30.2,
    "RTX 4070 Ti": 80.2,
    "RTX 4070": 58.2,
    "RTX 4080": 97.5,
    "RTX 4090": 165.2,
    "A10G": 70.0,
    "A10": 125.0,
    "L4": 121.0,
    "A100": 312.0,
}

# Dense FP16 peak TFLOPS (FP32 accumulate on Tensor Cores; 2:1 CUDA rate on Turing GTX).
PEAK_FP16_TFLOPS: dict[str, float] = {
    "GTX 1650": 6.0,
    "GTX 1660": 10.1,
    **PEAK_BF16_TFLOPS,
}

# Standard FP32 peak TFLOPS.
PEAK_FP32_TFLOPS: dict[str, float] = {
    "GTX 1650": 3.0,
    "GTX 1660": 5.0,
    "RTX 3050": 9.1,
    "RTX 3060": 12.7,
    "RTX 3070": 20.3,
    "RTX 4060 Ti": 22.1,
    "RTX 4060": 15.1,
    "RTX 4070 Ti": 40.1,
    "RTX 4070": 29.1,
    "RTX 4080": 48.7,
    "RTX 4090": 82.6,
    "A10G": 31.2,
    "A10": 31.2,
    "L4": 30.3,
    "A100": 19.5,
}

_TABLES: dict[str, dict[str, float]] = {
    "bf16": PEAK_BF16_TFLOPS,
    "fp16": PEAK_FP16_TFLOPS,
    "fp32": PEAK_FP32_TFLOPS,
}


def peak_tflops(gpu_name: str, precision: str = "bf16") -> float | None:
    """Return dense theoretical peak TFLOPS for ``gpu_name`` and ``precision``, or ``None``."""
    if not gpu_name:
        return None
    table = _TABLES.get(precision.lower())
    if table is None:
        return None
    upper = gpu_name.upper()
    # Match longest substring first so e.g. "RTX 4060 Ti" precedes "RTX 4060"
    # and "A100" / "A10G" precede "A10".
    for key in sorted(table, key=len, reverse=True):
        if key.upper() in upper:
            return table[key]
    return None

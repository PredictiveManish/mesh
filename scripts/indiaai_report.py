#!/usr/bin/env python3
"""What can India's empanelled AI compute actually train?

Reads data/indiaai-empanelled-gpus.json (counts transcribed from the IndiaAI
Mission compute portal, cross-checked against the PDF's own totals) and runs
mesh's planner over it.

Honest scope
------------
* Counts come from the PDF.
* VRAM comes from vendor spec sheets, not the PDF. A100 is ambiguous.
* **Speed is not reported.** Per-SKU throughput is neither in the source nor
  measured here, so this report answers "what fits", not "how fast".
* The planner's 16 B/param and 80% VRAM-fill constants are unvalidated
  guesses — see docs/AUDIT.md §2.1. Every number below inherits that error.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mesh.planner import VRAM_FILL, bytes_per_param
from mesh.types import JobSpec

DATA = Path(__file__).resolve().parent.parent / "data" / "indiaai-empanelled-gpus.json"

MODELS = [
    ("Qwen2.5-0.5B", 0.5), ("Llama-3.2-1B", 1.2), ("Qwen2.5-3B", 3.0),
    ("Mistral-7B", 7.2), ("Llama-3.1-8B", 8.0), ("Qwen2.5-14B", 14.7),
    ("Qwen2.5-32B", 32.5), ("Llama-3.3-70B", 70.6),
]


def max_params(vram_gb: float, mode: str) -> float:
    job = JobSpec(train_mode="full" if mode == "full" else "lora")
    return vram_gb * 1e9 * VRAM_FILL / bytes_per_param(job)


def main() -> int:
    d = json.loads(DATA.read_text())
    totals, vram = d["totals"], d["vram_gb"]
    n = d["grand_total"]

    print(f"\n  {d['source']['title']}")
    print(f"  {d['source']['url']}   retrieved {d['source']['retrieved']}")
    print(f"  {n:,} accelerators across {len(d['bidders'])} bidders\n")

    print(f"  {'category':<14}{'count':>8}{'share':>8}{'VRAM':>8}"
          f"{'full FT':>10}{'QLoRA':>10}")
    print("  " + "-" * 58)
    for k, c in sorted(totals.items(), key=lambda kv: -kv[1]):
        if not c:
            continue
        print(f"  {k:<14}{c:>8,}{100*c/n:>7.1f}%{vram[k]:>7}G"
              f"{max_params(vram[k],'full')/1e9:>9.2f}B"
              f"{max_params(vram[k],'lora')/1e9:>9.2f}B")

    pooled = sum(totals[k] * vram[k] for k in totals)
    print(f"\n  pooled VRAM   {pooled/1000:,.1f} TB across {n:,} devices")
    print(f"  largest single device  {max(vram.values())} GB "
          f"({max(vram, key=vram.get)})")

    print(f"\n  {'model':<16}{'params':>8}{'full FT':>12}{'QLoRA':>12}")
    print("  " + "-" * 48)
    for name, p in MODELS:
        pf = sum(c for k, c in totals.items() if max_params(vram[k], "full") >= p * 1e9)
        pl = sum(c for k, c in totals.items() if max_params(vram[k], "lora") >= p * 1e9)
        print(f"  {name:<16}{p:>7.1f}B{pf:>12,}{pl:>12,}")

    print("\n  (devices able to hold the model as a single full replica;")
    print("   anything at 0 needs model parallelism, which mesh does not have yet)")

    # ---- what a model too big for any single device actually costs ----------
    # This is the answer to "then how was a 105B trained in India?".
    print("\n  Model-parallel cost for models that fit nowhere as one replica")
    print("  " + "-" * 62)
    print(f"  {'params':>8}{'states':>12}{'H100s (states only)':>22}{'at 70 GB usable':>18}")
    per_param = 2 + 2 + 8 + 4          # bf16 w, bf16 g, fp32 adam m+v, fp32 master
    for params_b in (14, 70, 105, 400):
        states_gb = params_b * 1e9 * per_param / 1e9
        gpus = states_gb / 70.0
        print(f"  {params_b:>7}B{states_gb:>11,.0f}G{gpus:>21.1f}{int(-(-gpus//1)):>18,}")
    print("\n  States = bf16 weights + bf16 gradients + fp32 Adam m,v + fp32 master.")
    print("  The GPU count is the *capacity* floor for sharding, not the number")
    print("  you would actually rent: throughput needs far more. Sarvam trained")
    print("  its 105B MoE on 4,096 H100s (Megatron-LM 6D parallelism, InfiniBand),")
    print("  which is ~170x the capacity floor because 12T tokens needs the")
    print("  parallelism for wall-clock, not for memory.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

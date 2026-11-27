#!/usr/bin/env python3
"""Fine-tune a real model with LoRA across two local processes.

    python scripts/lora_demo.py --model Qwen/Qwen2.5-0.5B
    python scripts/lora_demo.py --model Qwen/Qwen2.5-0.5B --rounds 10 --H 20

What this does
--------------
1. Tokenises the corpus once, with the model's own tokenizer.
2. Builds the model, extracts the LoRA adapter state, frees the model.
3. Starts a coordinator holding only adapter tensors.
4. Starts N worker processes, each loading its own copy of the base model and
   its own shard of the data.
5. Every H steps the workers exchange adapter *deltas* — int8-quantised,
   safetensors-encoded — and the coordinator applies an outer Nesterov step.

The base weights never move between machines. Only adapters do, which is why
the state on the wire is kilobytes rather than gigabytes.

Preflight
---------
Each worker loads a full copy of the base model, so you need roughly
``model_size + 2 GB`` of RAM per worker. The script refuses to start if the
machine cannot hold ``--workers`` copies, rather than OOM-killing halfway.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

# rough bf16 footprint in GB, plus ~2 GB of interpreter/torch overhead per worker
KNOWN = {
    "Qwen/Qwen2.5-0.5B": 1.0,
    "Qwen/Qwen2.5-0.5B-Instruct": 1.0,
    "meta-llama/Llama-3.2-1B": 2.5,
    "meta-llama/Llama-3.2-1B-Instruct": 2.5,
    "HuggingFaceTB/SmolLM2-135M": 0.3,
}
OVERHEAD_GB = 2.0


def available_gb() -> float:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data", default="sample", help="sample | path.txt | hf:<dataset>")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--H", type=int, default=20)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--outer-lr", type=float, default=0.7)
    ap.add_argument("--check", action="store_true", help="preflight only")
    args = ap.parse_args()

    size = KNOWN.get(args.model, 2.0)
    need = args.workers * (size + OVERHEAD_GB)
    have = available_gb()
    print(f"  model      {args.model}  (~{size:.1f} GB weights)")
    print(f"  workers    {args.workers}  ->  need ~{need:.1f} GB RAM, have {have:.1f} GB")

    if have and have < need:
        print(f"\n  REFUSING TO START: not enough RAM for {args.workers} copies of the base model.")
        print(f"  Need ~{need:.1f} GB, have {have:.1f} GB.")
        print("  Options: --workers 1, a smaller model, or a bigger machine.")
        print("  Note the coordinator itself needs almost nothing — it only")
        print("  holds adapter tensors — so the cost is per worker.")
        return 2
    if args.check:
        print("  preflight ok")
        return 0

    cmd = [
        sys.executable,
        "-m",
        "mesh.cli",
        "run",
        "--backend",
        "hf",
        "--model",
        args.model,
        "--data",
        args.data,
        "--workers",
        str(args.workers),
        "--rounds",
        str(args.rounds),
        "--H",
        str(args.H),
        "--seq-len",
        str(args.seq_len),
        "--lr",
        str(args.lr),
        "--outer-lr",
        str(args.outer_lr),
        "--microbatch",
        "1",
    ]
    print("  exec:", " ".join(cmd), "\n")
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())

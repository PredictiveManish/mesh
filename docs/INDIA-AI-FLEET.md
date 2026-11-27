# What India's empanelled AI compute can actually train

An analysis of the IndiaAI Mission compute portal's empanelled accelerator
list, run through mesh's planner. Reproduce with:

```bash
python scripts/indiaai_report.py
```

## Source and provenance

| | |
|---|---|
| Source | `compute.indiaai.gov.in/files/empanelled-gpus.pdf`, retrieved 2026-11-03 |
| Data in repo | `data/indiaai-empanelled-gpus.json` |
| Counts | transcribed from the PDF |
| VRAM | vendor specification sheets — **not** in the PDF |
| Speed | **not reported** — per-SKU throughput is neither in the source nor measured here |

The transcription is checked twice: every bidder row sums to its own printed
total, and the column totals sum to the PDF's printed grand total of **44,077**.
The parse fails loudly if either check breaks.

Two caveats before any number below is quoted:

1. **A100 is ambiguous.** The PDF lists one "A100" column with no memory
   variant. 80 GB is assumed; if the empanelled units are 40 GB, the A100 row
   halves.
2. **The planner's constants are unvalidated.** 16 bytes per parameter for full
   fine-tuning, 1.2 for QLoRA, 80% of VRAM usable. They have not been checked
   against a real device — see `docs/AUDIT.md` §2.1. Everything below inherits
   that error.

## The fleet

44,077 accelerators from 13 bidders, 4,532 TB of pooled VRAM.

| Category | Count | Share | VRAM | Full FT ceiling | QLoRA ceiling |
|---|---:|---:|---:|---:|---:|
| H100 | 15,876 | 36.0% | 80 GB | 4.00B | 53.3B |
| B200 | 8,192 | 18.6% | 180 GB | 9.00B | 120B |
| H200 | 7,916 | 18.0% | 141 GB | 7.05B | 94.0B |
| Trillium | 5,548 | 12.6% | 32 GB | 1.60B | 21.3B |
| L40S | 1,717 | 3.9% | 48 GB | 2.40B | 32.0B |
| L4 | 1,608 | 3.6% | 24 GB | 1.20B | 16.0B |
| Inferentia 2 | 800 | 1.8% | 32 GB | 1.60B | 21.3B |
| A100 | 676 | 1.5% | 80 GB | 4.00B | 53.3B |
| MI325X | 656 | 1.5% | 256 GB | 12.8B | 171B |
| MI300X | 440 | 1.0% | 192 GB | 9.60B | 128B |
| Trainium 1 | 400 | 0.9% | 32 GB | 1.60B | 21.3B |
| Gaudi 2 | 128 | 0.3% | 96 GB | 4.80B | 64.0B |
| Gaudi 3 | 120 | 0.3% | 128 GB | 6.40B | 85.3B |

Concentration is extreme: Yotta alone holds 17,408 of the 44,077 (39%), and
three bidders hold 30,928 (70%).

## The finding

**No single device in India's empanelled AI fleet can hold a 14B model as one
full-replica fine-tune.**

| Model | Params | Devices that can hold it *alone* (full) | (QLoRA) |
|---|---:|---:|---:|
| Qwen2.5-0.5B | 0.5B | 44,077 | 44,077 |
| Llama-3.2-1B | 1.2B | 44,077 | 44,077 |
| Qwen2.5-3B | 3.0B | 34,004 | 44,077 |
| Mistral-7B | 7.2B | 9,288 | 44,077 |
| Llama-3.1-8B | 8.0B | 9,288 | 44,077 |
| Qwen2.5-14B | 14.7B | **0** | 44,077 |
| Qwen2.5-32B | 32.5B | **0** | 34,004 |
| Llama-3.3-70B | 70.6B | **0** | 17,324 |

The largest single device in the country — an MI325X at 256 GB — caps at
12.8B parameters for a full fine-tune. 4,532 TB of pooled VRAM buys you a
12.8B per-device ceiling.

**Read the zeros carefully. They mean "no single device can hold it", not "this
cannot be trained in India".** Above 12.8B, training becomes a model-parallelism
problem: you shard the model across devices instead of replicating it. That is
a different technique, and it is not what this planner models.

## Then how was Sarvam's 105B trained in India?

It was — on this same fleet. That is not a contradiction, and the arithmetic
reconciles the two claims exactly.

Sarvam 105B is a 105B-parameter mixture-of-experts model (128 experts, ~9B
active per token, 128k context) trained from scratch on 12 trillion tokens
using **4,096 NVIDIA H100s at Yotta's Shakti cluster under the IndiaAI
Mission**, with Megatron-LM 6D parallelism over NVIDIA Quantum InfiniBand. It
is Apache-2.0 and public.

The cost of holding that model, per parameter:

| Component | Bytes/param |
|---|---:|
| bf16 weights | 2 |
| bf16 gradients | 2 |
| fp32 Adam m, v | 8 |
| fp32 master weights | 4 |
| **total** | **16** |

So 105B parameters need **1,680 GB** of training state. No device has that.
Sharded across H100s at ~70 GB usable per card, the *capacity floor* is 24 GPUs.
Sarvam used 4,096 — about 170× the floor — because 12 trillion tokens is a
throughput problem, not a memory problem.

`scripts/indiaai_report.py` prints this table:

```
  params      states   H100s (states only)
     14B        224G                  3.2
     70B      1,120G                 16.0
    105B      1,680G                 24.0
    400B      6,400G                 91.4
```

The 14B model that fits on no single device in India fits comfortably on **four
H100s**. The fleet does not lack capacity; mesh's planner simply answers the
one-device question, and that is the question that decides whether you can run
data-parallel training on hardware you already own.

## What this does not say

- Nothing about **speed**. H100 and Trillium are not comparable by count alone,
  and this report deliberately does not rank them.
- Nothing about **availability**. Empanelled is not the same as idle, or
  affordable, or allocated to you.
- Nothing about **model parallelism**. This planner assumes one full replica per
  device. Tensor, pipeline and expert parallelism change the answer completely
  — see the Sarvam section above. mesh has no pipeline support yet
  (`ROADMAP.md`, v0.4), so for anything above ~12.8B it is the wrong tool and
  says so.
- Nothing about **interconnect**. A 44,077-GPU fleet with slow links between
  pods is not one machine. Most of these will never be in the same job.
- Nothing about **prices**. The PDF carries no rates.

## Why this belongs in the repo

It is the planner's own claim applied to a public, checkable dataset: the
question "what can this fleet train" has a different answer from the one most
people assume, and the gap between pooled and per-device capacity is the whole
product. It is also the cheapest possible regression test for the planner — if
a constant changes and this table moves, something moved for a reason.

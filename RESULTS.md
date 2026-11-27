# Measured results

**Rules for this file.** Every number below came from a command in this repo,
run on the hardware stated. Nothing here is estimated, extrapolated or
"typical". If a result needs hardware we did not have, it is listed under
*needs human testing* instead of being invented.

**Environment for everything on this page:** 2 vCPU, 2,098 MB RAM, no GPU,
no swap, Python 3.12, PyTorch 2.15.0+cpu, transformers 5.x, peft 0.21.

---

## Phase 1 — real model path (LoRA over HuggingFace)

### What was run

A real `transformers` + `peft` LoRA fine-tune across **2 OS processes**, each
with its own shard of a real corpus, exchanging **adapter deltas only**.

```
mesh run --backend hf --workers 2 --rounds 12 --H 10 \
         --vocab 256 --seq-len 64 --lr 3e-3 --data sample
```

```
  model       local-llama-259v  (172,736 params, 8,192 adapter = 4.74% trainable)
  round   1  eval  5.2876  updates 2/2  rej 0    0.9s
  round   6  eval  5.2777  updates 2/2  rej 0    4.9s
  round  12  eval  5.2714  updates 2/2  rej 0    9.8s
  eval loss   5.2876  ->  5.2714
  rounds      12   wall 9.8s   state on wire 34 KB
  updates rejected by verifier: 0
```

| Measurement | Value |
|---|---|
| Trainable parameters | 8,192 of 172,736 (**4.74%**) |
| Adapter state on the wire | **34 KB** (int8 safetensors) |
| Full-model state, same system | 426 KB (toy backend, for scale) |
| Base weights moved between processes | **0 bytes** |
| Eval loss | 5.2876 → 5.2714 over 120 inner steps |
| Rejections of honest workers | 0 |

A longer-inner-step variant (`--H 40 --rounds 6`, 240 inner steps) reached
5.2825 → 5.2660.

### Honest interpretation — read this before quoting the numbers

**The drop is small (0.3%), and that is a property of the test model, not a
fault in the loop.** The model used here is a `LlamaForCausalLM` built from a
small config with **random weights**, because this machine cannot load a
pretrained checkpoint (see below). A randomly initialised 172k-parameter model
cannot learn English in 240 steps.

The control run proves the point: **continuous, single-process training on the
same corpus plateaus in the same place.**

```
  start eval 5.5593
  continuous  40 steps: eval 5.2277
  continuous 240 steps: eval 5.2143
```

So the distributed loop is not the bottleneck — model capacity is. What Phase 1
demonstrates is that the *plumbing* is correct end to end: real transformers,
real peft adapters, sharded real text, safetensors + int8 on the wire, an outer
DiLoCo step, and zero base-weight transfer.

It does **not** demonstrate that fine-tuning Qwen2.5-0.5B or Llama-3.2-1B
converges. That has not been run. See *needs human testing*.

### Corpus

`data/sample.txt` — 177 KB of *Pride and Prejudice* (Project Gutenberg,
public domain), tokenised with a byte-level BPE trained on the corpus itself
(259 tokens with `--vocab 256`). Chosen so the offline path needs no download
and is byte-for-byte reproducible.

---

## Legacy: toy protocol tests

`mesh/model.py` is a 108,288-parameter transformer over a 40-token vocabulary
and a synthetic corpus. **It is a CI fixture, not a language model.** These
runs test the protocol; they say nothing about real training.

### 1. Convergence, 4 workers

`mesh run --workers 4 --rounds 20 --H 10 --lr 3e-3`

```
  round  10  eval  2.1564  updates 4/4  rej 0
  round  15  eval  0.6499  updates 4/4  rej 0
  round  20  eval  0.1761  updates 4/4  rej 0
  eval loss   3.6786  ->  0.1761     wall 40.3s
```

### 2. Byzantine worker, large-norm attack

`mesh run --workers 4 --rounds 8 --byzantine 1 --byzantine-kind noise`

```
  [verify] REJECT w0: norm 26.5x the median (gate 3.0x)     x8 rounds
  eval loss   3.6517  ->  2.5975     rejected 8/8
```

Note: the reported loss is now averaged over **accepted** workers only. Before
that fix the attacker's self-reported loss was averaged in and made a healthy
run look like it was diverging (7.07 → 10.36). A rejected peer's loss is not
evidence of anything.

### 3. Churn

`mesh run --workers 4 --rounds 14 --churn-after 5`

```
  [churn] killed w0 after round 5
  eval loss   3.6786  ->  0.9231     dropped mid-run: w0
```

### 4. Honest workers were being rejected — a real bug, now fixed

While running the 2- and 4-worker loops the consensus-direction gate rejected
**honest** workers every round:

```
  [verify] REJECT w0: direction off consensus (cos -0.01)
  [verify] REJECT w1: direction off consensus (cos -0.00)
  round 6  eval 3.2361  updates 4/4  rej 3
```

Cause: on **non-IID shards**, two honest workers' updates are near-orthogonal
(cosine ≈ 0) — indistinguishable from a random-direction attacker by this
metric. The gate was measuring data heterogeneity, not malice.

The direction gate is now **off by default** and opt-in via `--direction-gate`.
Consequence, stated plainly: **the matched-magnitude attack from earlier
versions of this file is no longer detected by default.** The norm gate still
catches large-norm attacks. Proper verification is Phase 5.

---

## Needs human testing (not run here, and not claimed)

The machine this was developed on has 2 GB of RAM. `scripts/lora_demo.py`
refuses to start when RAM is short rather than OOM-killing halfway:

```
  model      Qwen/Qwen2.5-0.5B  (~1.0 GB weights)
  workers    2  ->  need ~6.0 GB RAM, have 2.1 GB
  REFUSING TO START
```

To be run on a machine with ≥8 GB per worker:

1. `python scripts/lora_demo.py --model Qwen/Qwen2.5-0.5B` — does a pretrained
   checkpoint actually fine-tune, and how far does eval loss fall?
2. Same for `meta-llama/Llama-3.2-1B` (gated; needs an HF token).
3. Whether the adapter merge back into the base model produces a usable
   checkpoint.
4. Two machines on different networks (everything here is `127.0.0.1`).
5. Planner constants against `nvidia-smi` on real cards — see
   `docs/AUDIT.md` §2.1 and §6.

# `mesh bench` — Measuring Real GPU Efficiency

`mesh plan` relies on three planner constants in `mesh/planner.py`:

- `MFU = 0.30` (model FLOPs utilisation)
- `VRAM_FILL = 0.80` (fraction of VRAM usable before activations)
- `DEVICE_BYTES_PER_PARAM = {"full": 16.0, "lora": 1.2}`

Until real machines are benchmarked, `MFU = 0.30` is an uncalibrated assumption.
`mesh bench` measures achieved training TFLOPS, effective MFU against dense
hardware peaks, precision speedups, and thermal throttling on real GPUs.

## Methodology

### 1. Model sizing

Small models measure kernel launch and memory latency rather than compute
saturation. On CUDA devices, `mesh bench` automatically picks a causal
transformer (`BenchTransformer`) sized to occupy roughly **60% of VRAM** with
optimizer states and activations, capped at **200M parameters** (override with
`--params`).

### 2. Timed region

1. Pre-build random token batches on the target device **before** timing starts.
2. Run **5 warmup steps** (discarded) to initialize CUDA, cuDNN autotuning, and
   GPU boost clocks.
3. Call `torch.cuda.synchronize()`, start `time.perf_counter()`, run the training
   steps (`forward`, `backward`, `AdamW.step`, `zero_grad(set_to_none=True)`),
   call `torch.cuda.synchronize()`, and stop the timer.

No batch generation, disk I/O, or logging occurs inside the timed loop.

### 3. The `6N` FLOPs approximation — and when it breaks down

`mesh bench` estimates training FLOPs per step using:

```text
FLOPs_per_step = 6 * N * tokens_per_step
achieved_TFLOPS = (FLOPs_per_step / elapsed_per_step) / 1e12
MFU = achieved_TFLOPS / peak_TFLOPS_dense
```

`6N` counts `2N` FLOPs per token in the forward pass (one multiply-add per
parameter) and `4N` in the backward pass (activation gradients + weight
gradients). **Where `6N` breaks down:**

- **Long sequences:** self-attention adds `O(L * S^2 * D)` FLOPs that are not
  proportional to `N`. At large context lengths (`S >= 4096`), `6N`
  underestimates true FLOPs and therefore slightly understates MFU.
- **Activation checkpointing:** recomputing activations during backward adds a
  second forward pass (`~8N` instead of `6N`). `mesh bench` does not enable
  activation checkpointing.
- **Small / embedding-heavy models:** embedding lookups are memory-bound rather
  than GEMM-bound.

### 4. Dense peak TFLOPS (no 2:4 sparsity)

`mesh/gpuspec.py` stores **dense** (without 2:4 structured sparsity) theoretical
peak TFLOPS with FP32 accumulation, verified against NVIDIA architecture
datasheets:

| GPU | FP32 Peak | Dense FP16 Peak | Dense BF16 Peak |
|---|---:|---:|---:|
| GTX 1650 | 3.0 | 6.0 | *unsupported* |
| GTX 1660 | 5.0 | 10.1 | *unsupported* |
| RTX 3050 | 9.1 | 18.2 | 18.2 |
| RTX 3060 (12GB) | 12.7 | 25.5 | 25.5 |
| RTX 3070 | 20.3 | 40.6 | 40.6 |
| RTX 4060 | 15.1 | 30.2 | 30.2 |
| RTX 4070 | 29.1 | 58.2 | 58.2 |
| RTX 4080 | 48.7 | 97.5 | 97.5 |
| RTX 4090 | 82.6 | 165.2 | 165.2 |
| A10G | 31.2 | 70.0 | 70.0 |
| L4 | 30.3 | 121.0 | 121.0 |
| A100 | 19.5 | 312.0 | 312.0 |

If a GPU model is not in `mesh/gpuspec.py`, `peak_tflops` and `mfu` are
reported as `null`. Mesh never invents a peak number.

### 5. Thermal throttling

Default GPU runs (`--steps 0`) sustain work for at least **60 seconds** and
>= 60 steps:

- `mfu_first`: steps `0..9` immediately after warmup
- `mfu_sustained`: steps `50+`
- `throttles`: `true` if `mfu_sustained < 0.85 * mfu_first` (more than 15% drop)

## What these numbers are NOT

- They are **single-machine synthetic-batch throughput** on one transformer size.
- They are **not** predictions of multi-node distributed training throughput,
  data-loading overhead, or WAN/LAN synchronisation cost.
- CPU runs exist only for CI and smoke testing; CPU results are explicitly
  labeled `NOT GPU data` with `mfu: null`.

## How to run and contribute a row

```bash
# Default sustained GPU run (60s+)
mesh bench

# Sweep supported precisions and batch sizes, appending to data/mfu-results.csv
mesh bench --sweep --csv data/mfu-results.csv

# Report to a coordinator fleet
mesh bench --report http://your-host:8080 --token YOUR_TOKEN
```

Do **not** append CPU-only runs to `data/mfu-results.csv`.

## Results so far

`data/mfu-results.csv` currently contains **0 measured GPU rows**. `planner.MFU`
(`0.30`) remains unchanged until at least three distinct GPUs have recorded
measurements in `data/mfu-results.csv`.

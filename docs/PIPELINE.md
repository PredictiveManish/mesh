# Pipeline parallelism in Mesh

Pipeline parallelism (`mesh run --pipeline`) splits a single causal transformer
into contiguous layer ranges across `S` stage processes. Each stage holds only
its own layers (plus token embeddings on stage 0 and the LM head on stage `S-1`);
no single process holds the full model.

## Design

### 1. Compute-balanced layer assignment (`assign_layers`)

Partitioning solely by VRAM bottlenecks the pipeline on whichever machine has
the lowest FLOPS-per-GB. `assign_layers()` assigns each layer greedily to the
stage with the lowest current `(layers + 1) / tflops_bf16` that still fits
within `vram_gb * VRAM_FILL` (`0.80`). If fewer than `n_layers` can be placed,
`plan_pipeline()` marks the plan `feasible=False`.

### 2. GPipe schedule and cost model

Each round processes `K` microbatches sequentially:

1. **Forward (`0 .. K-1`)**: stage `i` runs its layer slice and sends
   activations `(h, y)` downstream to stage `i+1` via `mesh.protocol.pack_state`
   (safetensors, length-bounded, never pickle).
2. **Backward (`K-1 .. 0`)**: stage `S-1` computes `loss / K`, backpropagates,
   and sends `inp.grad` upstream to stage `S-2`.
3. **Outer/local step**: once all `K` microbatches complete, each stage clips
   gradients and runs `AdamW.step()`.

The cost model accounts for the full `(K + S - 1)` GPipe step count:

- `bubble = (K + S - 1) / K`
- `round_s = (K + S - 1) * (compute_s + comm_s)`
- `comm_share = comm_s / (compute_s + comm_s)`

### 3. Self-advertised stage topology

Every stage opens a TCP listener before registering with `PipelineCoordinator`
and advertises its own reachable address via `mesh.net.resolve(bind, advertise)`
(defaulting to `lan_ip()` when bound to `0.0.0.0`). The coordinator hands stage
`i` the downstream endpoint `"{addrs[i+1]}:{ports[i+1]}"`.

## Cost-model predictions (example fleet)

All numbers below are what **the model predicts** from `plan_pipeline()` — they
are arithmetic estimates, not hardware measurements:

| Scenario | Fleet | Mode | Layers | `K` | Predicted bubble | Predicted outcome |
|---|---|---|---:|---:|---:|---|
| 0.5B full on 2x 8 GB | `2x 8 GB` | `full` | 24 | 8 | 1.12x | The model predicts 9 pipeline steps/round |
| 7B full on 2x 4 GB | `2x 4 GB` | `full` | 32 | 8 | — | Infeasible (0.80 * 4 GB < 3.5 GB/layer) |
| 7B LoRA on club fleet | `examples/club-fleet.json` | `lora` | 32 | 8 | — | The model predicts feasible fit across 10 nodes |

## Measured behaviour (CPU, two local processes)

- **Environment:** CPU-only PyTorch, `127.0.0.1`, `data/sample.txt` (ByteLevel BPE).
- **Reference run (2 vCPU reference machine, per task spec):** 300 rounds took
  ~25s with loss falling `6.44 -> 5.68` on `data/sample.txt`.
- **CI e2e test (`tests/test_pipeline_e2e.py`):** 2 stages, 4 layers, 40 rounds,
  2 microbatches; verifies loss falls across two OS processes.

## What has NOT been validated / limits

Do not treat this as a production distributed GPU runtime. The following have
**not** been tested or implemented:

- **No real GPU execution:** only tested across local CPU processes. Memory
  fragmentation, CUDA context overhead, and PCIe/host-to-device copies are
  unmeasured.
- **No checkpoint slicing:** HuggingFace pretrained weights cannot yet be
  sharded across stages; `StageModel` builds a fresh transformer slice.
- **No interleaved / 1F1B schedule:** uses synchronous GPipe only, so all `K`
  activations are retained in memory during the forward pass.
- **No compression on the activation wire:** activations and activation
  gradients cross stage boundaries uncompressed (`float32` safetensors).
- **No authentication or TLS:** stage and coordinator sockets are plaintext TCP
  with no identity verification; use only on a trusted LAN.

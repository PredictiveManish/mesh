# Changelog

## Unreleased

### Added
- `data/indiaai-empanelled-gpus.json` — the IndiaAI Mission empanelled
  accelerator list, transcribed and cross-checked against the PDF's own totals
  (every bidder row sums to its printed total; columns sum to 44,077).
- `scripts/indiaai_report.py` — runs the planner over that fleet.
- `docs/INDIA-AI-FLEET.md` — what the national fleet can actually train.
- `tests/test_indiaai_dataset.py` — keeps the transcription honest.
- Datacenter SKUs (H200, B200, L40S, L4, MI300X, MI325X, Gaudi 2/3, Trainium,
  Inferentia, Trillium) in the census card table, with VRAM and approximate
  vendor TFLOPS.

## 0.2.0 — Phase 1: real model path

### Added
- **LoRA fine-tuning of real HuggingFace models** (`--backend hf`), via
  transformers + peft. Only adapter tensors are trainable and only they are
  synchronised; base weights never leave the machine.
- `mesh/codec.py` — safetensors wire format with int8 quantisation. Replaces
  `torch.save`/pickle on every payload. Rejects oversized and malformed blobs.
- `mesh/backends.py` — pluggable `toy` and `hf` backends.
- `mesh/data.py` — corpus loading, offline BPE training, content-addressed
  sharding, token-manifest digests.
- `data/sample.txt` — public-domain corpus so the offline path is reproducible.
- `scripts/lora_demo.py` — real-model demo with a RAM preflight that refuses to
  start rather than OOM halfway.
- `docs/AUDIT.md` — the blunt pre-Phase-1 audit.
- 14 new tests (27 total): codec, HF backend, verifier regression.

### Changed
- **The coordinator no longer holds a model.** It holds tensors only, so it can
  sequence an adapter run without the memory to load the base model.
- Reported loss is averaged over **accepted** workers only. A rejected peer's
  self-reported loss is no longer mixed in.
- Synthetic demo nodes are tagged `synthetic=1` and cannot be confused with
  real telemetry.

### Fixed
- **Honest workers were rejected every round** by the consensus-direction gate
  on non-IID shards (cosine ≈ 0 between honest peers). The gate is now off by
  default and opt-in via `--direction-gate`. This means the matched-magnitude
  attack is no longer detected by default — see `RESULTS.md` §4.
- Shard assignment is by index, not registration order.

### Known gaps
- The HF path has not been run on a pretrained checkpoint (needs ≥8 GB RAM per
  worker). See `RESULTS.md` → *needs human testing*.
- Transport is still unauthenticated plaintext TCP. Phase 2.

## 0.1.0 — 2026-10-30

First public cut. Scope is deliberately narrow: **know what your fleet can
train**, and prove it with a real run.

### Added
- `mesh scan` — probe a machine or fleet and report the largest model it can
  actually train, in full precision and with QLoRA.
- `mesh plan` — placement, sync interval, throughput and ETA for a specific
  job on a specific fleet.
- `mesh up` — coordinator + dashboard in one command, with `--demo` for a
  synthetic fleet.
- `mesh agent` — the installable client: probes the device and heartbeats.
- `mesh serve` — HTTP API (`/api/v1/stats`, `/nodes`, `/capacity`, `/heartbeat`).
- Fleet dashboard: capacity ladder, geography, growth, hardware mix, inventory.
- Reference training runtime: DiLoCo outer loop, int8 pseudo-gradient
  compression, robust aggregation, churn-tolerant round barrier.
- Docker image and compose file.

### Known gaps
- No pipeline parallelism: a model must fit on one node.
- Coordinator is a single trusted server; no signed node identity.
- Verification is a gate (norm + consensus direction), not a proof.
- Transport is plain TCP with a shared-secret header.

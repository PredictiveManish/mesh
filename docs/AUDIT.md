# Audit — 2026-10-30

> ## Status update — 2026-11-28
>
> This document is the audit as written on 30 October, before any of the work
> it recommended. Several findings have since been fixed; the rest still stand.
> Read this box first, then the body as history.
>
> **Fixed since:**
> - **Pickle is gone.** §"Payloads are pickle" no longer applies. Every payload
>   goes through `mesh/codec.py` (safetensors), with a 256 MB payload ceiling and
>   header/length checks. `tests/test_codec.py` and `tests/test_hardening.py`
>   pin it.
> - **`mesh/seed.py` is gone**, along with `mesh up --demo`. §2.3's warning
>   about synthetic rows polluting the registry no longer applies because the
>   mechanism is removed. The dashboard's built `index.html` still contains a
>   baked synthetic snapshot as an offline fallback — strip that when the
>   dashboard is reworked.
> - **The HTTP API is authenticated** (`X-Mesh-Token`) and bounded
>   (`MAX_BODY_BYTES`, `MAX_LIMIT`). This was already true on 30 October; the
>   audit was imprecise about which surface it meant.
> - **Frame lengths are checked before allocation** (`_check_lengths`,
>   `MAX_PAYLOAD`), so a peer can no longer announce a 4 GB payload.
>
> **Still true, and still the priority:**
> - The training ring on the coordinator socket is **unauthenticated and
>   unencrypted**. There is no `--token` on `mesh run`; the flag only exists on
>   `serve`, `agent` and `up`, where it guards the HTTP API. Do not expose the
>   coordinator port.
> - The planner's constants (16 B/param, 1.2 for LoRA, 80% VRAM fill, 30% MFU)
>   remain unvalidated against real hardware.
> - The verification gates remain unmeasured on non-IID data, and the
>   consensus-direction gate is off by default because it rejected honest nodes.
> - Fleet management (`mesh up` + `mesh agent` + registry) and the training
>   runtime (`mesh run`) are still separate systems. Registering a machine does
>   not make it a training worker.


Written before any Phase 1 work, as instructed. This is the state of `v0.1.0`
as it stands in this repository. It is deliberately unkind.

**Verdict: a working design study with one genuinely useful component (the
planner) and one component that has never touched a real model, a real GPU or
a real network (the training runtime). It is not yet credible as a training
tool. It is close to credible as a capacity planner.**

---

## 1. What actually works

These are verified by tests in this repo and were run in a 2 vCPU / 2 GB /
no-GPU container.

| Component | Evidence | Confidence |
|---|---|---|
| `mesh scan` / `mesh plan` arithmetic | `tests/test_smoke.py`, `mesh scan --fleet 100` | high — but see §2.1 on the constants |
| Fleet registry + aggregation (SQLite) | `tests/test_telemetry.py::test_registry_aggregates_correctly` | high |
| HTTP ingest API, auth gate | `tests/test_telemetry.py::test_api_requires_token_for_writes` | medium — see §4 |
| Device telemetry + opt-in location | `tests/test_telemetry.py` (3 privacy tests) | high |
| Dashboard renders and polls the API | manual, headless Chromium | high |
| DiLoCo outer loop, int8 codec, gates | `tests/test_smoke.py`, RESULTS.md §1–4 | **only on the toy model** |

## 2. What is fake, synthetic or unverified

### 2.1 The planner's constants are guesses

`mesh/planner.py` hard-codes four numbers that every answer depends on:

```
DEVICE_BYTES_PER_PARAM = {"full": 16.0, "lora": 1.2}
VRAM_FILL = 0.80
MFU = 0.30
```

None has been checked against a real device. `16.0` is the textbook
mixed-precision AdamW figure and is probably right to ±10%. `1.2` for QLoRA is
a rough amortisation. `0.80` fill ignores fragmentation and the CUDA context
(~300–500 MB, which matters enormously on a 4 GB card). `MFU = 0.30` is a
guess for small models on consumer silicon.

The consequence: on a 4 GB card the planner may say a model fits when the CUDA
context alone will OOM it. **This is the single most damaging inaccuracy in the
product**, because the whole pitch is "we tell you what fits".

`_auto_microbatch()` is worse — `per_sample = params * seq_len * 0.02` is
dimensionally meaningless. It happens to produce plausible numbers and has no
derivation.

### 2.2 Every training number was produced by a toy

`mesh/model.py` is a 108,288-parameter transformer over a 40-token vocabulary,
trained on an arithmetic-progression corpus generated in `make_corpus()`. It is
not a language model; it is a lookup task with a loss curve.

Everything in RESULTS.md — convergence, Byzantine rejection, churn survival —
is real *for that model*. None of it says anything about a transformer with a
real tokenizer, real data, or GPU kernels.

The reported throughputs (300–7,800 tok/s) are on 2 vCPUs. They are not
throughput measurements in any meaningful sense.

### 2.3 The dashboard is populated with synthetic nodes

`mesh/seed.py` fabricates 240 nodes with plausible GPU names, cities and
timestamps. `dashboard/snapshot.json` and the landing-page screenshot are both
generated from it. The numbers on the marketing page (240 installs, 150
online, 2.0 TB) are **invented**.

Worse, `mesh up --demo` writes those synthetic nodes into the same registry
real agents write to (`mesh/cli.py:279`). A demo run against a live coordinator
pollutes real telemetry, and nothing marks a row as synthetic. **This must be
fixed before anyone runs this in public.**

### 2.4 The Byzantine results prove less than they appear to

The two attacks in RESULTS.md are a large-norm random vector and a
same-norm random vector. Both are trivially detectable: random directions have
cosine ≈ 0 against consensus, and honest workers sit near +0.99.

No honest-node false-positive rate has been measured. `RobustAggregator` uses
`norm_tau=3.0` and `cos_min=0.10` — both invented. On **non-IID shards**, two
honest workers can legitimately point in quite different directions, and this
gate would reject them. That is a correctness bug waiting for real data, and
it is exactly the failure mode Phase 5 exists to measure.

### 2.5 "Churn tolerance" is a timeout

The coordinator waits `timeout` seconds for every registered worker, then drops
whoever did not answer (`mesh/coordinator.py`, round loop). That is not fault
tolerance, it is a deadline. There is no quorum, no rejoin path, and no
persistence.

### 2.6 Nothing has ever run over a real network

All runs are `127.0.0.1`. There is no NAT traversal, no retry, no resumable
transfer, no compression negotiation, no backpressure. The claim that this
works "over the internet" is a design intention, not a measurement.

## 3. What breaks at scale

| Threshold | What breaks | Why |
|---|---|---|
| ~4 nodes | Round time set by the slowest node | fixed barrier, no straggler policy |
| ~8 nodes | Coordinator RAM grows linearly | holds the full model **plus** every worker's decompressed update (`got = {…}`) |
| ~16 nodes | Payload fan-out dominates | coordinator serialises full state N times per round; no delta broadcast |
| ~50 nodes | Registration-order sharding breaks | `shard = len(self.conns) - 1` — a rejoin silently reshuffles everyone's data |
| any restart | Run is lost | no checkpointing in the coordinator at all |
| 1 slow node | Everyone waits | no quorum, no async |

At 100 nodes the coordinator would be holding ~100 decompressed copies of the
model in RAM simultaneously. For a 1B model at int8 that is 100 GB.

## 4. Security posture

Blunt: **do not expose this to a network you do not control.**

1. **Training transport is unauthenticated plaintext TCP.** `mesh/coordinator.py`
   accepts any `register` message with any `node_id`. No TLS, no token, no
   identity. Anyone who can reach the port can join a run and send updates.
2. **The HTTP API's token is a shared secret in a header**, and it defaults to
   empty (`--token ""`), which disables the check entirely.
3. **Payloads are pickle.** `mesh/protocol.py` uses `torch.save`/`torch.load`
   for state and deltas. `weights_only=True` is set, which blocks arbitrary
   code execution, but this is still the wrong format: it is opaque, unversioned
   and unsafe by default if anyone ever flips that flag.
4. **No size limits.** `mesh/server.py` reads `Content-Length` bytes into
   memory with no cap. A single request can OOM the coordinator.
5. **No rate limiting.** Registration and heartbeat are unbounded.
6. **No body schema validation** beyond the presence of `node_id`.

## 5. Claim-by-claim audit

| Where | Claim | Reality |
|---|---|---|
| README | "Then train across them over the internet, when it fits" | never run off localhost |
| README | status table marks the training loop "works" | works on a 108k toy model only |
| README | "DiLoCo training loop … churn-tolerant barrier" | a timeout, not fault tolerance |
| RESULTS.md | all four sections | real, but only for the toy |
| Landing page | dashboard screenshot with 240 nodes | synthetic data |
| `mesh scan --fleet 100` | "8 of 100 can hold a 7B" | arithmetic on a synthetic fleet with guessed constants |
| `docs/COMMUNITY.md` | "the planner's memory model is a set of constants" | correct — this is the one honest doc |

## 6. Must be tested on real hardware (cannot be done here)

1. Planner constants against `nvidia-smi` on: 4 GB (1650), 6 GB (3060 laptop),
   8 GB (4060), 16 GB (4090 laptop), 24 GB (3090/4090 desktop).
   Specifically: does a model the planner calls "fits" actually load?
2. Real HF model fine-tuning: does a LoRA adapter train, sync and merge?
3. Two machines on different networks, behind NAT, real latency.
4. Windows: driver resets, sleep/wake, WDDM memory behaviour.
5. Sustained thermal behaviour on a laptop (the 0.80 fill and 0.30 MFU assume
   a machine that does not throttle).

## 7. Phase order and why

Phase 1 (real model path) first, because everything downstream is unfalsifiable
until the runtime touches a real model. A Byzantine experiment on a toy proves
nothing about a Byzantine experiment on a real adapter.

Phase 2 (transport) second, because a real model makes payloads large enough
that the current design's flaws become visible rather than theoretical.

Phases 3–6 as instructed.

---

## Immediate fixes taken in Phase 1

- Synthetic demo rows are now tagged and cannot be silently mixed with real
  telemetry.
- Pickle is replaced with safetensors on the training path.
- The toy model is retained only as a CI fixture and labelled as such.

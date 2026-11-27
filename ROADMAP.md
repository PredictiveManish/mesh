# Roadmap

Ordered by what unblocks adoption, not by what is interesting to build. Nothing
here is a promise; it is a queue, and it changes when a real user needs
something else.

## v0.1 — shipped

`mesh scan`, `mesh plan`, `mesh up`, `mesh agent`, the fleet registry, the
dashboard, and a reference DiLoCo training runtime. The planner and the census
are the parts that work today.

## v0.2 — make it a real tool

**A HuggingFace path.** Fine-tune a real model with LoRA, not the toy
transformer. This is the single biggest gap: right now the runtime proves the
idea but cannot do anyone's actual work. Everything else waits behind it.

- `mesh train --model Qwen/Qwen2.5-3B --method lora --data ./my-data`
- dataset streaming and sharding that survives nodes joining late
- checkpoint format that a normal `transformers` load can read

## v0.3 — make it deployable

- **Signed node identity** — Ed25519 per install, so a node cannot claim a
  GPU it does not have and a coordinator knows who it is talking to.
- **WAN transport** — QUIC with hole-punching and relay fallback, replacing
  raw TCP. Nobody can run this across two networks without it.
- **TLS and token rotation** in the coordinator.

## v0.4 — make it scale past one node

- **Pipeline parallelism.** The only way to train a model larger than the
  biggest single GPU. Until this exists, the fleet ceiling is the largest card
  in the room, and the planner will keep telling people that.

## Research, unscheduled

- **Verification that costs less than it protects.** Recompute sampling with a
  measured false-positive rate, and loss-impact scoring on held-out shards.
  The current gates are cheap and defeatable.
- **Asynchronous outer steps** so a slow node cannot set the round time.

## Explicitly not planned

- A hosted service, an account system, or a paid tier.
- A token, a chain, or any incentive mechanism.
- Training our own models. This is infrastructure.
- A GUI for Windows that we do not maintain. If someone wants it, it should be
  its own repository with its own maintainer.

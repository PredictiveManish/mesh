# Mesh

**Turn independently owned computers into a shared AI compute network.**

Mesh is an open-source project exploring how multiple heterogeneous computers can contribute their GPU resources to shared AI workloads.

Imagine a research team with ten people. Each person has a different laptop, a different GPU and a different amount of available VRAM. Instead of treating every machine as an isolated resource, Mesh aims to connect them into a distributed compute environment.

The long-term goal is to make distributed AI training and inference accessible using the hardware people already own — over local networks and eventually the public internet.

**Current focus:** GPU discovery, heterogeneous capacity planning, fleet management and distributed training experiments.

`Python` · `PyTorch` · `Apache-2.0` · `v0.1.0`

---

## The idea

Most people working on AI have access to limited hardware.

One person might have a laptop with 4 GB VRAM. Another has 6 GB. Someone else has 8 GB.

Individually, these machines have strict limits. Together, they represent a larger pool of potentially useful compute.

For example:

| Machine | Available GPU memory |
|---|---:|
| Laptop A | 4 GB |
| Laptop B | 6 GB |
| Laptop C | 8 GB |
| Laptop D | 4 GB |
| Laptop E | 8 GB |
| **Combined nominal VRAM** | **30 GB** |

But 30 GB of distributed VRAM is not automatically equivalent to one 30 GB GPU.

The machines have different compute capabilities, memory architectures and network connections. Some workloads can be distributed easily; others require frequent communication between machines.

Mesh is being built to understand these constraints, schedule workloads intelligently and progressively enable distributed execution.

## What Mesh aims to become

The long-term vision is a peer-to-peer distributed GPU runtime.

A group of contributors should be able to connect their computers, make their available compute resources discoverable and participate in shared AI workloads.

The system should eventually support:

- **Distributed inference:** Route independent inference requests across available GPUs.
- **Model parallelism:** Split a model across multiple machines when it cannot fit on a single GPU.
- **Distributed training:** Train models using compute contributed by multiple participants.
- **Heterogeneous scheduling:** Account for different GPUs, VRAM capacities, bandwidth and compute performance.
- **Peer-to-peer communication:** Exchange model partitions, activations, gradients and other required data between machines.
- **Fault tolerance:** Handle workers disconnecting, restarting or becoming unavailable.
- **Resource ownership:** Let contributors control when and how much of their hardware is available.

The ambition is to make this work across different networks, not just computers connected to the same Wi-Fi.

This is a long-term direction, not a claim that all these capabilities are already implemented.

---

## Why this is difficult

Adding the VRAM of multiple machines is not the same as combining their memory into one GPU.

Consider a model that requires 12 GB of memory when a single laptop has only 4 GB.

There are different ways to distribute computation:

| Approach | What happens | Main limitation |
|---|---|---|
| Independent workload distribution | Different machines execute different requests or tasks | Does not combine memory for one model |
| Data parallelism | Each worker maintains a model replica and processes different data | Each worker generally needs to hold its model |
| Model / pipeline parallelism | Different machines hold different parts of one model | Requires communication of intermediate activations |
| Distributed training | Workers exchange model updates or gradients | Synchronization and network overhead |

For Mesh, model parallelism is especially important because it is one of the mechanisms that could allow a model larger than any individual GPU's memory to execute across multiple machines.

However, communication latency, network bandwidth, synchronization and worker reliability become major constraints.

The objective is not simply to connect as many GPUs as possible. It is to determine which workloads can actually benefit from the available machines.

---

## What works today

Mesh currently contains a working prototype with several components.

| Component | Current status |
|---|---|
| GPU and hardware census | Implemented |
| Heterogeneous GPU capacity planner | Implemented |
| Placement, throughput and ETA estimation | Implemented |
| `mesh scan` | Implemented |
| `mesh plan` | Implemented |
| `mesh up` dashboard | Implemented |
| `mesh agent` registration and heartbeat | Implemented |
| Fleet registry and HTTP API | Implemented |
| DiLoCo reference training loop | Implemented for small experimental workloads |
| int8 update compression | Implemented |
| Worker churn handling | Experimentally demonstrated |
| Basic update verification gates | Experimentally demonstrated |
| Pipeline parallelism | Implemented, tested on CPU across two processes; not yet run on two physical GPUs |
| Production peer-to-peer WAN transport | Not implemented |
| Signed node identity and production-grade trust | Not implemented |

The capacity planner and hardware census are the most dependable parts of the current project.

The distributed training runtime is an experimental reference implementation, not a production GPU cluster runtime.

**`mesh run` starts its workers as local subprocesses on the machine you type it on.** Four workers means four processes on one computer, not four computers. A machine registered with `mesh agent` is a fleet member; it is not yet a training worker. Model-parallel execution across physical machines is not implemented.

---

## Capacity planning

A central problem with heterogeneous GPU fleets is that total VRAM can be misleading.

Consider a hypothetical fleet of 100 machines:

- 4 GB, 6 GB, 8 GB and 16 GB consumer GPUs.
- 646 GB of combined nominal VRAM.

A model that requires more memory than an individual worker can provide cannot automatically run through ordinary data parallelism.

For example, in the current planning scenario:

| Model | Nodes that fit |
|---|---:|
| Qwen2.5-0.5B | 100 / 100 |
| Llama-3.2-1B | 100 / 100 |
| Qwen2.5-3B | 60 / 100 |
| Mistral-7B | 8 / 100 |
| Llama-3.1-8B | 8 / 100 |

These are planning estimates for a hypothetical hardware distribution, not measurements from an actual 100-machine deployment.

Mesh attempts to answer:

- What can each machine actually run?
- Which machines are suitable for a particular workload?
- How much compute is available?
- How frequently should workers synchronize?
- What is the estimated execution time?

The planner is designed to expose the limitations of a fleet before a team commits to a training run.

---

## Getting started

### Installation

```bash
pipx install mesh-train
```

Or:

```bash
pip install mesh-train
```

### Scan your machine

```bash
mesh scan
```

### Plan a workload

```bash
mesh plan --params 7.2 --mode lora --tokens 2
```

### Start the coordinator and dashboard

```bash
mesh up
```

The dashboard is available at:

```text
http://localhost:8080
```

### Register a worker

```bash
mesh agent --server http://your-host:8080 --location Bengaluru --consent-location
```

The agent displays the information it intends to share before sharing it and sends periodic heartbeats.

For network-exposed deployments, configure authentication and review the security documentation before connecting machines.

---

## How the current architecture works

```text
                 MESH CLIENT
                      |
             CLI / Python Interface
                      |
                      v
              CAPACITY PLANNER
                      |
             Placement and ETA
                      |
          +-----------+-----------+
          |                       |
          v                       v
     FLEET REGISTRY          TRAINING RUNTIME
          |                       |
          v                       v
      DASHBOARD              DiLoCo Loop
                                  |
                           Local Computation
                                  |
                           Update Compression
                                  |
                            Synchronization
```

The current implementation consists of:

**Census**

Collects hardware information such as GPU memory, measured throughput, RAM, disk and network characteristics.

**Planner**

Estimates workload feasibility, placement, throughput, synchronization intervals and execution time.

**Registry**

Maintains worker registration, heartbeat information and fleet state.

**Runtime**

Provides an experimental DiLoCo-based training loop with local optimization steps and periodic synchronization.

**Dashboard**

Displays registered machines, GPU inventory, capacity distribution and fleet information.

---

## Experimental results

The current training experiments demonstrate basic distributed-training behaviour across independent worker processes.

Environment:

- 2 vCPU
- 2 GB RAM
- CPU-only PyTorch
- 108,288-parameter transformer
- 4 worker processes
- Separate data shards

Example convergence experiment:

```text
round   0  loss 3.9196
round   5  loss 3.2234
round  10  loss 2.9220
round  15  loss 1.4430
round  20  loss 0.5693
round  26  loss 0.1833

wall time: 25.5 seconds
```

Additional experiments demonstrate:

- Rejection of a large-magnitude noisy worker update.
- Rejection of a matched-magnitude update with a disagreement in direction.
- Continued training after a worker is terminated.
- Approximately 3.8x smaller update payloads through int8 compression, with measured error on the experimental model.

**Important:** These results are CPU-based experiments on a small synthetic model. They do not establish multi-GPU performance, internet-scale throughput, or production-grade Byzantine fault tolerance.

More details: [RESULTS.md](RESULTS.md)

---

## Roadmap

The roadmap is organized around proving progressively harder capabilities.

### Phase 1 — Hardware discovery and capacity planning

- [x] GPU census
- [x] Heterogeneous capacity estimation
- [x] Fleet registration
- [x] Basic dashboard
- [x] Workload planning

### Phase 2 — Distributed execution on controlled networks

- [x] Experimental multi-worker training loop
- [x] Update compression
- [x] Basic worker churn handling
- [ ] Two physical machines connected over the same LAN
- [ ] Real GPU-to-GPU distributed execution
- [ ] Benchmark communication overhead
- [ ] Validate scheduling across different GPU architectures

### Phase 3 — Model parallelism

- [ ] Partition a model across multiple GPUs
- [ ] Pipeline-parallel inference
- [ ] Activation transfer between machines
- [ ] Memory-aware stage placement
- [ ] Benchmark models that cannot fit on an individual worker

### Phase 4 — Internet-connected compute

- [ ] Peer discovery
- [ ] Secure node identity and enrollment
- [ ] NAT traversal
- [ ] QUIC-based transport
- [ ] Relay fallback
- [ ] Bandwidth-aware scheduling
- [ ] Worker recovery and checkpointing across networks

### Phase 5 — Shared research compute network

- [ ] Distributed training across heterogeneous machines
- [ ] More robust update verification
- [ ] Dynamic resource allocation
- [ ] Contributor-controlled resource availability
- [ ] Multi-team workloads
- [ ] Public contributor network experiments

The roadmap is aspirational. Items are not considered complete until they are implemented and supported by reproducible tests or measurements.

---

## Design principles

**1. Use existing hardware**

Mesh should make useful compute available from machines people already own instead of requiring everyone to purchase dedicated GPUs.

**2. Heterogeneity is normal**

Different GPUs, memory capacities, operating systems and network conditions should be expected rather than treated as exceptional cases.

**3. Measure before scheduling**

A theoretical GPU specification is not enough. Scheduling should account for measured performance and communication costs.

**4. Contributors remain in control**

A machine owner should decide when to participate, what resources to expose and when to disconnect.

**5. Security is part of the architecture**

A distributed network of independently owned computers cannot safely trust arbitrary nodes. Identity, authentication, workload isolation, update verification and data handling need to be designed into the system.

**6. Reproducible engineering over impressive claims**

Performance claims should include hardware, model, workload, network conditions, measurements and limitations.

---

## Security and privacy

Mesh is an experimental project and should not be treated as a production-ready public compute network.

A distributed execution system introduces risks involving:

- Untrusted workers and coordinators.
- Malicious or incorrect model updates.
- Arbitrary workload execution.
- Network exposure and unauthorized registration.
- Data and model-weight leakage.
- Hardware resource consumption.

The current prototype includes basic safeguards such as bounded message sizes, telemetry limits, dashboard escaping and configurable authentication.

These measures do not replace production-grade transport encryption, peer identity, sandboxing, authorization, attestation or a complete security review.


Privacy details and telemetry behaviour are documented in the repository.

---

## Who might use Mesh?

The long-term project is aimed at:

- Research groups sharing available GPU resources.
- University labs with heterogeneous hardware.
- Independent researchers collaborating on AI projects.
- Small teams that cannot afford dedicated GPU infrastructure.
- Organisations looking to use idle workstation capacity.

The first practical use cases should be controlled research groups and trusted contributors. A public, permissionless compute network requires additional security, verification and operational work.

---

## Contributing

Mesh is an early-stage open-source project. Contributions that help validate its assumptions are especially valuable.

Useful contributions include:

- Testing GPU discovery on different hardware.
- Reporting capacity estimation errors.
- Running benchmarks on different GPUs.
- Testing multiple physical workers on a LAN.
- Investigating pipeline parallelism.
- Improving scheduling and fault recovery.
- Reviewing networking and security architecture.

When reporting benchmark results, include the hardware, software versions, model, workload and network conditions.

---

## Long-term vision

The long-term ambition is simple:

**Your GPU should not have to work alone.**

If a group of researchers has ten computers, Mesh should eventually let them connect those machines and contribute their available GPU resources to a shared AI workload.

Not by pretending that distributed VRAM is one physical GPU, but by intelligently partitioning models, scheduling computation and moving the required data between machines.

The project starts with capacity discovery and planning. The next challenge is reliable distributed execution. The eventual goal is a practical, internet-connected compute network built from independently owned hardware.

---

## Licence

Apache-2.0

The project is open source and welcomes contributions.
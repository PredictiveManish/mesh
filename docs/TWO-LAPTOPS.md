# Running Pipeline Parallelism Across Two Laptops

This runbook walks through splitting one `mesh run --pipeline` job across two
machines on the same local network (LAN).

> **Warning:** Stage and coordinator sockets have **no authentication and no
> TLS**. Only run this on a trusted private LAN or VPN.

## Prerequisites

1. Both laptops are on the same LAN / subnet and can reach each other by IP.
2. Both have `mesh` installed (`pip install -e .` or `pipx install mesh-train`)
   on the same commit.
3. Find each machine's LAN IP:

```bash
mesh ip
```

Ensure inbound TCP connections are allowed in your OS firewall for Python /
the coordinator port (default ephemeral, or pass `--port 9000` on Laptop 1)
and the ephemeral stage listener port on Laptop 2.

## Step 1 — Start the coordinator + stage 0 on Laptop 1

Run with `--stages 2` and `--local-stages 1`:

```bash
mesh run --pipeline --stages 2 --local-stages 1 \
  --port 9000 --rounds 40 --microbatches 2 --layers 4 \
  --vocab 512 --seq-len 128 --lr 3e-4
```

What happens:
- `PipelineCoordinator` binds to `0.0.0.0:9000`.
- Stage `0` starts locally on Laptop 1 and registers with the coordinator.
- Mesh prints a paste-ready command for the remote machine, for example:

```text
  remote stage 1:  mesh stage --coordinator 192.168.1.42:9000 --stage 1
```

If `mesh ip` picks the wrong network interface (e.g. a VPN or Docker bridge),
pass `--advertise <your-lan-ip>` explicitly on Laptop 1.

## Step 2 — Start stage 1 on Laptop 2

Paste the printed command on Laptop 2:

```bash
mesh stage --coordinator 192.168.1.42:9000 --stage 1
```

If Laptop 2 also has multiple interfaces, pass `--advertise <laptop2-lan-ip>`.
Laptop 2 does **not** need a local copy of `data/sample.txt`; stage 0 loads the
corpus and sends target token IDs alongside forward activations.

## Step 3 — Observe training

Once stage 1 registers, Laptop 1 prints round-by-round loss updates:

```text
  round   1  loss  6.4400    0.3s
  round   5  loss  6.2100    1.1s
  ...
```

When all rounds finish, the coordinator sends `stop` and both processes exit
cleanly.

## Troubleshooting

- **Timeout waiting for stage 1:** Verify Laptop 2 can reach
  `<laptop1-ip>:9000` (`nc -zv <ip> 9000` or `Test-NetConnection`) and check
  Windows Defender Firewall / `ufw`.
- **Stage 0 hangs connecting downstream:** Laptop 2 advertised an unreachable
  IP (e.g. `127.0.0.1` or a virtual NIC). Re-run `mesh stage` with
  `--advertise <laptop2-lan-ip>`.
- **Wrong `--bind`:** Keep `--bind 0.0.0.0` (the default) for multi-machine
  runs; only use `--bind 127.0.0.1` when running all stages on one machine.

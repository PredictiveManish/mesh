"""Control plane: registry, round barrier, aggregation.

The coordinator holds **only tensors** — no model, no tokenizer, no dataset.
That is deliberate: it means a coordinator can sequence a 7B LoRA run without
the memory to load a 7B model, and it keeps the trust boundary small.

Known limits (see docs/AUDIT.md): the barrier is a deadline, not a quorum;
there is no checkpointing yet; membership is unauthenticated.
"""

from __future__ import annotations

import asyncio
import time


from . import protocol as P
from .types import NodeProfile
from .verify import RobustAggregator


class Conn:
    def __init__(self, node_id: str, profile: NodeProfile, reader, writer):
        self.node_id = node_id
        self.profile = profile
        self.reader = reader
        self.writer = writer
        self.alive = True
        self.round = -1
        self.update: dict | None = None
        self.loss: float | None = None
        self.info: dict = {}

    async def close(self) -> None:
        self.alive = False
        try:
            self.writer.close()
        except Exception:
            pass


class Coordinator:
    def __init__(
        self,
        initial_state: dict,
        host: str = "127.0.0.1",
        port: int = 0,
        rounds: int = 20,
        H: int = 12,
        compression: str = "int8",
        lr: float = 1.0,
        beta: float = 0.9,
        timeout: float = 30.0,
        verbose: bool = True,
        expect: int = 0,
        direction_gate: bool = False,
    ):
        self.host, self.port = host, port
        self.rounds, self.H = rounds, H
        self.compression = compression
        self.outer = P.OuterOptimizer(initial_state, lr=lr, beta=beta)
        self.state = {k: v.clone() for k, v in initial_state.items()}
        self.timeout = timeout
        self.verbose = verbose
        self.expect = expect

        self.agg = RobustAggregator(direction_gate=direction_gate)
        self.conns: dict[str, Conn] = {}
        self.server: asyncio.AbstractServer | None = None
        self.history: list[dict] = []

    # ---------------------------------------------------------------- server
    async def start(self) -> int:
        self.server = await asyncio.start_server(self._handle, self.host, self.port, limit=2**26)
        self.port = self.server.sockets[0].getsockname()[1]
        return self.port

    async def _handle(self, reader, writer) -> None:
        try:
            header, _ = await P.arecv(reader)
            if header.get("type") != "register":
                await P.asend(writer, {"type": "error", "msg": "expected register"})
                return
            node_id = str(header["node_id"])[:64]
            profile = NodeProfile.from_dict(header.get("profile", {"node_id": node_id}))
            conn = Conn(node_id, profile, reader, writer)
            conn.info = header.get("describe", {})
            self.conns[node_id] = conn
            await P.asend(
                writer,
                {
                    "type": "welcome",
                    "H": self.H,
                    "compression": self.compression,
                    "rounds": self.rounds,
                },
            )
            while conn.alive:
                h, payload = await P.arecv(reader)
                if h.get("type") == "update":
                    conn.update = P.decompress(payload, self.compression)
                    conn.loss = h.get("loss")
                    conn.round = int(h["round"])
                elif h.get("type") == "bye":
                    break
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        except Exception as exc:  # pragma: no cover
            if self.verbose:
                print(f"  [coord] connection error: {exc!r}")
        finally:
            for c in self.conns.values():
                if c.reader is reader:
                    await c.close()

    async def wait_for_workers(self, n: int, timeout: float = 120.0) -> None:
        t0 = time.time()
        while len(self.conns) < n:
            if time.time() - t0 > timeout:
                raise TimeoutError(f"only {len(self.conns)}/{n} workers registered")
            await asyncio.sleep(0.02)

    # ------------------------------------------------------------------- run
    async def run(self) -> dict:
        live = [c for c in self.conns.values() if c.alive]
        payload = P.pack_state(self.state)
        t_start = time.time()
        dropped: list[str] = []
        rejected_total = 0

        if self.verbose:
            print(
                f"  round   0  (start)  {len(live)} worker(s)  state {len(payload) / 1024:.0f} KB"
            )

        for r in range(self.rounds):
            live = [c for c in self.conns.values() if c.alive]
            if not live:
                if self.verbose:
                    print("  no live workers left; stopping")
                break

            for c in live:
                c.update, c.round, c.loss = None, -1, None
            for c in live:
                try:
                    await P.asend(c.writer, {"type": "round", "round": r}, payload)
                except Exception:
                    await c.close()

            pending = {c.node_id for c in live}
            deadline = time.time() + self.timeout
            while pending and time.time() < deadline:
                for c in live:
                    if not c.alive or (c.round == r and c.update is not None):
                        pending.discard(c.node_id)
                if not pending:
                    break
                await asyncio.sleep(0.004)

            got = {
                c.node_id: c.update
                for c in live
                if c.round == r and c.update is not None and c.alive
            }
            for c in live:
                if c.node_id in pending or not c.alive:
                    if c.alive and self.verbose:
                        print(
                            f"  [churn] {c.node_id} missed round {r}; dropping it from this round"
                        )
                    await c.close()
                    if c.node_id not in dropped:
                        dropped.append(c.node_id)

            if not got:
                if self.verbose:
                    print("  no updates received; stopping")
                break

            delta_avg, verdicts = self.agg.aggregate(got)
            rejected = [v for v in verdicts if not v.accepted]
            # Only trust the self-reported loss of workers whose update we
            # accepted. A rejected peer can report any number it likes, and
            # averaging it in makes the metric meaningless.
            accepted_ids = {v.node_id for v in verdicts if v.accepted}
            losses = [
                c.loss
                for c in live
                if c.node_id in accepted_ids and c.loss is not None and c.round == r
            ]
            rejected_total += len(rejected)
            if rejected and self.verbose:
                for v in rejected:
                    print(f"  [verify] REJECT {v.node_id}: {v.reason}")

            self.state = self.outer.step(self.state, delta_avg)
            payload = P.pack_state(self.state)

            elapsed = time.time() - t_start
            mean_loss = sum(losses) / len(losses) if losses else float("nan")
            self.history.append(
                {
                    "round": r,
                    "loss": mean_loss,
                    "n": len(got),
                    "rejected": len(rejected),
                    "t": elapsed,
                }
            )
            if self.verbose:
                print(
                    f"  round {r + 1:3d}  eval {mean_loss:7.4f}  "
                    f"updates {len(got)}/{len(live)}  rej {len(rejected)}  "
                    f"{elapsed:5.1f}s"
                )

        wall = time.time() - t_start
        for c in list(self.conns.values()):
            if c.alive:
                try:
                    await P.asend(c.writer, {"type": "stop"})
                except Exception:
                    pass
                await c.close()
        if self.server:
            self.server.close()

        return {
            "loss_start": self.history[0]["loss"] if self.history else float("nan"),
            "loss_end": self.history[-1]["loss"] if self.history else float("nan"),
            "rounds": len(self.history),
            "wall_s": wall,
            "dropped": dropped,
            "rejected": rejected_total,
            "history": self.history,
            "state_bytes": len(payload),
        }

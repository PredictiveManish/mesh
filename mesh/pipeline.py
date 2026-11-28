"""Pipeline parallelism: compute-balanced layer assignment, GPipe cost model, and runtime."""

from __future__ import annotations

import argparse
import asyncio
import socket
from dataclasses import dataclass, field
import time
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D
from . import model as M
from . import protocol as P
from .net import resolve
from .planner import DEVICE_BYTES_PER_PARAM, VRAM_FILL, effective_tflops
from .types import NodeProfile


def assign_layers(
    n_layers: int,
    nodes: list[NodeProfile],
    total_params: float = 0.0,
    bpp: float = 16.0,
) -> list[tuple[int, int]]:
    """Assign contiguous layer ranges by compute capacity with VRAM as a hard cap."""
    if n_layers <= 0 or not nodes:
        return [(0, 0) for _ in nodes]

    per_layer_gb = (total_params / n_layers) * bpp / 1e9 if total_params > 0 else 0.0
    counts = [0] * len(nodes)
    for _ in range(n_layers):
        best = None
        for i, n in enumerate(nodes):
            if (counts[i] + 1) * per_layer_gb > n.vram_gb * VRAM_FILL:
                continue
            load = (counts[i] + 1) / max(n.tflops_bf16, 1e-6)
            if best is None or load < best[0]:
                best = (load, i)
        if best is None:
            break
        counts[best[1]] += 1

    ranges: list[tuple[int, int]] = []
    cur = 0
    for c in counts:
        ranges.append((cur, cur + c))
        cur += c
    return ranges


@dataclass
class StagePlan:
    stage: int
    node_id: str
    lo: int
    hi: int
    vram_gb: float
    tflops_bf16: float
    params: float
    compute_s: float


@dataclass
class PipelinePlan:
    feasible: bool
    stages: list[StagePlan] = field(default_factory=list)
    ranges: list[tuple[int, int]] = field(default_factory=list)
    n_layers: int = 0
    params: float = 0.0
    mode: str = "full"
    microbatches: int = 1
    microbatch: int = 1
    seq_len: int = 128
    d_model: int = 64
    link_mbps: float = 0.0
    compute_s: float = 0.0
    comm_s: float = 0.0
    comm_share: float = 0.0
    bubble: float = 1.0
    round_s: float = 0.0
    expected_tps: float = 0.0
    eta_hours: float = 0.0
    notes: list[str] = field(default_factory=list)


def plan_pipeline(
    nodes: list[NodeProfile],
    params: float,
    n_layers: int,
    d_model: int,
    seq_len: int,
    microbatch: int,
    link_mbps: float = 0.0,
    *,
    mode: str = "full",
    rounds: int = 8,
    target_tokens: float = 0.0,
) -> PipelinePlan:
    """Compute a GPipe stage placement and cost-model estimate."""
    if not nodes or n_layers <= 0:
        return PipelinePlan(feasible=False, n_layers=n_layers, params=params, mode=mode)

    bpp = DEVICE_BYTES_PER_PARAM.get(mode, 16.0)
    ranges = assign_layers(n_layers, nodes, total_params=params, bpp=bpp)
    placed = sum(hi - lo for lo, hi in ranges)
    active = [(n, lo, hi) for n, (lo, hi) in zip(nodes, ranges) if hi > lo]

    if placed < n_layers or not active:
        return PipelinePlan(
            feasible=False,
            ranges=ranges,
            n_layers=n_layers,
            params=params,
            mode=mode,
            microbatches=max(int(rounds), 1),
            microbatch=microbatch,
            seq_len=seq_len,
            d_model=d_model,
            link_mbps=link_mbps,
            notes=[
                f"infeasible: placed {placed}/{n_layers} layers in {mode} mode ({bpp:.1f} B/param)"
            ],
        )

    bw = link_mbps
    if bw <= 0:
        uplinks = [n.uplink_mbps for n, _, _ in active if n.uplink_mbps > 0]
        downlinks = [n.downlink_mbps for n, _, _ in active if n.downlink_mbps > 0]
        bw = min(uplinks + downlinks) if (uplinks or downlinks) else 100.0

    tokens_per_mb = microbatch * seq_len
    stage_plans: list[StagePlan] = []
    for idx, (node, lo, hi) in enumerate(active):
        stage_params = params * ((hi - lo) / n_layers)
        stage_compute = (6.0 * stage_params * tokens_per_mb) / (effective_tflops(node) * 1e12)
        stage_plans.append(
            StagePlan(
                stage=idx,
                node_id=node.node_id,
                lo=lo,
                hi=hi,
                vram_gb=node.vram_gb,
                tflops_bf16=node.tflops_bf16,
                params=stage_params,
                compute_s=stage_compute,
            )
        )

    S = len(stage_plans)
    K = max(int(rounds), 1)
    compute_s = max(s.compute_s for s in stage_plans)

    # One forward activation + one backward gradient tensor per microbatch hop (bf16 = 2 B/elem).
    if S > 1:
        hop_bytes = 2.0 * microbatch * seq_len * d_model * 2.0
        comm_s = (hop_bytes * 8.0) / (max(bw, 1e-6) * 1e6)
    else:
        comm_s = 0.0

    bubble = (K + S - 1) / K
    round_s = (K + S - 1) * (compute_s + comm_s)
    comm_share = comm_s / max(compute_s + comm_s, 1e-12)
    tokens_per_round = K * tokens_per_mb
    expected_tps = tokens_per_round / round_s if round_s > 0 else 0.0
    eta_hours = (
        (target_tokens / expected_tps / 3600.0) if (target_tokens > 0 and expected_tps > 0) else 0.0
    )

    return PipelinePlan(
        feasible=True,
        stages=stage_plans,
        ranges=ranges,
        n_layers=n_layers,
        params=params,
        mode=mode,
        microbatches=K,
        microbatch=microbatch,
        seq_len=seq_len,
        d_model=d_model,
        link_mbps=bw,
        compute_s=compute_s,
        comm_s=comm_s,
        comm_share=comm_share,
        bubble=bubble,
        round_s=round_s,
        expected_tps=expected_tps,
        eta_hours=eta_hours,
        notes=[
            f"cost-model prediction (GPipe K={K}, S={S}, bubble={bubble:.2f}x); "
            f"not a hardware measurement"
        ],
    )


def render_pipeline(p: PipelinePlan) -> str:
    """Format a PipelinePlan for CLI output."""
    out = [""]
    if not p.feasible:
        out.append(
            f"  INFEASIBLE pipeline plan  ({p.params / 1e9:.2f}B params, {p.mode}, {p.n_layers} layers)"
        )
        for note in p.notes:
            out.append(f"  note: {note}")
        out.append("")
        return "\n".join(out)

    out.append(
        f"  pipeline     {len(p.stages)} stages  {p.n_layers} layers  "
        f"({p.params / 1e9:.2f}B params, {p.mode})"
    )
    out.append(
        f"  microbatches K={p.microbatches}  mb={p.microbatch}  seq={p.seq_len}  link={p.link_mbps:.0f} Mbps"
    )
    out.append(f"  bubble       {p.bubble:.2f}x  ((K+S-1)/K)")
    out.append(
        f"  round time   {p.round_s:.3f} s  (compute {p.compute_s * 1000:.1f} ms + comm {p.comm_s * 1000:.1f} ms per step)"
    )
    out.append(f"  comm share   {p.comm_share * 100:.1f}%")
    out.append(f"  throughput   {p.expected_tps:,.0f} tokens/s (predicted)")
    if p.eta_hours > 0:
        out.append(f"  eta          {p.eta_hours:,.1f} h ({p.eta_hours / 24:,.1f} days)")
    out.append("")
    out.append(
        f"  {'stage':>5}  {'node':<16} {'layers':<10} {'vram':>7} {'tflops':>8} {'step ms':>9}"
    )
    out.append("  " + "-" * 62)
    for s in p.stages:
        out.append(
            f"  {s.stage:>5}  {s.node_id:<16} {s.lo:>2}-{s.hi:<7} "
            f"{s.vram_gb:6.1f}G {s.tflops_bf16:8.1f} {s.compute_s * 1000:9.2f}"
        )
    for note in p.notes:
        out.append(f"  note: {note}")
    out.append("")
    return "\n".join(out)


def _effective_vocab(corpus: str, vocab: int) -> int:
    if corpus == "synthetic":
        return max(M.VOCAB, vocab or M.VOCAB)
    # ByteLevel BPE has 256 byte symbols + 3 special tokens = 259 minimum.
    return max(259, vocab or 259)


def _build_corpus(corpus: str, data_spec: str, vocab: int) -> tuple[torch.Tensor, int]:
    """Tokenize the corpus without importing transformers (uses core `tokenizers` pkg)."""
    if corpus == "synthetic":
        tokens = M.make_corpus(60_000, seed=0)
        return tokens, M.VOCAB

    text = D.load_text(data_spec)
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    target_vocab = _effective_vocab(corpus, vocab)
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=target_vocab,
        special_tokens=["<unk>", "<eos>", "<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tk.train_from_iterator([text], trainer=trainer)
    ids = torch.tensor(tk.encode(text).ids, dtype=torch.long)
    return ids, max(target_vocab, tk.get_vocab_size())


class StageModel(nn.Module):
    """A contiguous layer slice of a causal transformer language model."""

    def __init__(
        self,
        lo: int,
        hi: int,
        n_layers: int,
        vocab: int,
        seq_len: int,
        d_model: int = 64,
        heads: int = 4,
    ):
        super().__init__()
        self.lo = lo
        self.hi = hi
        self.is_first = lo == 0
        self.is_last = hi == n_layers

        if self.is_first:
            self.tok = nn.Embedding(vocab, d_model)
            self.pos = nn.Embedding(seq_len, d_model)

        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=heads,
                    dim_feedforward=4 * d_model,
                    dropout=0.0,
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(hi - lo)
            ]
        )

        if self.is_last:
            self.ln = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_first:
            b, t = x.shape
            pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
            h = self.tok(x) + self.pos(pos)
        else:
            h = x
            t = h.shape[1]

        mask = nn.Transformer.generate_square_subsequent_mask(t, device=h.device)
        for layer in self.layers:
            h = layer(h, src_mask=mask, is_causal=True)

        if self.is_last:
            return self.head(self.ln(h))
        return h


def _split_layers(n_layers: int, stages: int) -> list[tuple[int, int]]:
    return [((n_layers * i) // stages, (n_layers * (i + 1)) // stages) for i in range(stages)]


class PipelineCoordinator:
    """Coordinates stage registration, downstream topology, and GPipe round tracking."""

    def __init__(
        self,
        stages: int = 2,
        rounds: int = 20,
        microbatches: int = 2,
        *,
        n_layers: int = 4,
        vocab: int = 256,
        seq_len: int = 64,
        d_model: int = 64,
        microbatch: int = 2,
        lr: float = 1e-3,
        corpus: str = "text",
        data: str = "sample",
        host: str = "0.0.0.0",
        port: int = 0,
        timeout: float = 120.0,
        verbose: bool = True,
    ):
        self.stages = stages
        self.rounds = rounds
        self.microbatches = microbatches
        self.n_layers = n_layers
        self.vocab = _effective_vocab(corpus, vocab) if corpus == "text" else M.VOCAB
        self.seq_len = seq_len
        self.d_model = d_model
        self.microbatch = microbatch
        self.lr = lr
        self.corpus = corpus
        self.data = data
        self.host = host
        self.port = port
        self.timeout = timeout
        self.verbose = verbose

        self.server: asyncio.AbstractServer | None = None
        self.conns: dict[int, tuple[asyncio.StreamReader, asyncio.StreamWriter]] = {}
        self.addrs: dict[int, str] = {}
        self.ports: dict[int, int] = {}
        self.history: list[dict] = []
        self._round_done: dict[int, dict[int, float | None]] = {}

    async def start(self) -> int:
        self.server = await asyncio.start_server(self._handle, self.host, self.port, limit=2**26)
        self.port = self.server.sockets[0].getsockname()[1]
        return self.port

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        stage_idx: int | None = None
        try:
            header, _ = await P.arecv(reader)
            if header.get("type") != "register":
                await P.asend(writer, {"type": "error", "msg": "expected register"})
                return
            stage_idx = int(header["stage"])
            self.addrs[stage_idx] = str(header["advertise"])
            self.ports[stage_idx] = int(header["listen_port"])
            self.conns[stage_idx] = (reader, writer)

            while True:
                h, _ = await P.arecv(reader)
                kind = h.get("type")
                if kind == "round_done":
                    r = int(h["round"])
                    self._round_done.setdefault(r, {})[stage_idx] = h.get("loss")
                elif kind == "bye":
                    break
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def wait_for_stages(self, timeout: float | None = None) -> None:
        limit = self.timeout if timeout is None else timeout
        t0 = time.time()
        expected = set(range(self.stages))
        while set(self.conns) != expected:
            if time.time() - t0 > limit:
                raise TimeoutError(
                    f"only {len(self.conns)}/{self.stages} stages registered: {sorted(self.conns)}"
                )
            await asyncio.sleep(0.02)

    async def run(self) -> dict:
        t_start = time.time()
        ranges = _split_layers(self.n_layers, self.stages)
        for i in range(self.stages):
            _, writer = self.conns[i]
            lo, hi = ranges[i]
            down = f"{self.addrs[i + 1]}:{self.ports[i + 1]}" if i + 1 < self.stages else ""
            await P.asend(
                writer,
                {
                    "type": "start",
                    "stage": i,
                    "stages": self.stages,
                    "lo": lo,
                    "hi": hi,
                    "n_layers": self.n_layers,
                    "vocab": self.vocab,
                    "seq_len": self.seq_len,
                    "d_model": self.d_model,
                    "microbatch": self.microbatch,
                    "microbatches": self.microbatches,
                    "rounds": self.rounds,
                    "lr": self.lr,
                    "corpus": self.corpus,
                    "data": self.data,
                    "downstream": down,
                },
            )

        last_stage = self.stages - 1
        for r in range(self.rounds):
            deadline = time.time() + self.timeout
            while len(self._round_done.get(r, {})) < self.stages:
                if time.time() > deadline:
                    raise TimeoutError(f"timed out waiting for pipeline round {r}")
                await asyncio.sleep(0.005)
            loss_val = self._round_done[r].get(last_stage)
            loss = float(loss_val) if loss_val is not None else float("nan")
            elapsed = time.time() - t_start
            self.history.append({"round": r, "loss": loss, "t": elapsed})
            if self.verbose and (r == 0 or (r + 1) % 5 == 0 or r + 1 == self.rounds):
                print(f"  round {r + 1:3d}  loss {loss:7.4f}  {elapsed:5.1f}s", flush=True)

        wall = time.time() - t_start
        for _, writer in self.conns.values():
            try:
                await P.asend(writer, {"type": "stop"})
                writer.close()
            except Exception:
                pass
        if self.server:
            self.server.close()

        return {
            "history": self.history,
            "loss_start": self.history[0]["loss"] if self.history else float("nan"),
            "loss_end": self.history[-1]["loss"] if self.history else float("nan"),
            "rounds": len(self.history),
            "wall_s": wall,
        }


def run_stage(args) -> int:
    """Execute one pipeline stage process."""
    torch.set_num_threads(1)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    if getattr(args, "coordinator", ""):
        coord_host, coord_port_str = args.coordinator.rsplit(":", 1)
        coord_port = int(coord_port_str)
    else:
        coord_host, coord_port = args.host, int(args.port)

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((args.bind, 0))
    listener.listen(4)

    ctrl = socket.create_connection((coord_host, coord_port), timeout=120)
    ctrl.settimeout(600)

    up_sock: socket.socket | None = None
    down_sock: socket.socket | None = None
    try:
        P.send_msg(
            ctrl,
            {
                "type": "register",
                "stage": args.stage,
                "listen_port": listener.getsockname()[1],
                "advertise": resolve(args.bind, args.advertise),
            },
        )

        cfg, _ = P.recv_msg(ctrl)
        if cfg.get("type") != "start":
            print(f"[stage {args.stage}] unexpected message: {cfg}", file=sys.stderr)
            return 1

        stage = int(cfg["stage"])
        stages = int(cfg["stages"])
        lo = int(cfg["lo"])
        hi = int(cfg["hi"])
        n_layers = int(cfg["n_layers"])
        vocab = int(cfg["vocab"])
        seq_len = int(cfg["seq_len"])
        d_model = int(cfg["d_model"])
        microbatch = int(cfg["microbatch"])
        microbatches = int(cfg["microbatches"])
        rounds = int(cfg["rounds"])
        lr = float(cfg["lr"])
        corpus_kind = str(cfg["corpus"])
        data_spec = getattr(args, "data", "") or str(cfg["data"])
        downstream = str(cfg["downstream"])

        tokens = None
        if stage == 0:
            tokens, vocab = _build_corpus(corpus_kind, data_spec, vocab)

        torch.manual_seed(100 + stage)
        model = StageModel(lo, hi, n_layers, vocab, seq_len, d_model=d_model)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        gen = torch.Generator().manual_seed(42)

        # Topological handshake avoids connect/accept deadlocks across any stage count.
        if stage > 0:
            up_sock, _ = listener.accept()
            up_sock.settimeout(600)
        if downstream:
            dh, dp = downstream.rsplit(":", 1)
            down_sock = socket.create_connection((dh, int(dp)), timeout=120)
            down_sock.settimeout(600)

        print(
            f"[stage {stage}/{stages}] layers {lo}..{hi}  "
            f"params={sum(p.numel() for p in model.parameters()):,}  "
            f"down={downstream or 'none'}",
            flush=True,
        )

        model.train()
        for r in range(rounds):
            saved: list = []
            round_loss = 0.0

            # Forward pass over K microbatches
            for mb in range(microbatches):
                if stage == 0:
                    assert tokens is not None
                    x, y = D.batch(tokens, microbatch, seq_len, gen)
                    out = model(x)
                    if stages == 1:
                        loss = F.cross_entropy(out.reshape(-1, vocab), y.reshape(-1))
                        round_loss += float(loss.detach())
                        saved.append(loss)
                    else:
                        saved.append(out)
                        assert down_sock is not None
                        P.send_msg(
                            down_sock,
                            {"type": "fwd", "mb": mb},
                            P.pack_state({"h": out.detach(), "y": y.to(torch.float32)}),
                        )
                else:
                    assert up_sock is not None
                    hdr, blob = P.recv_msg(up_sock)
                    if hdr.get("type") != "fwd":
                        raise RuntimeError(f"stage {stage} expected fwd, got {hdr}")
                    tensors = P.unpack_state(blob)
                    inp = tensors["h"].detach().requires_grad_(True)
                    out = model(inp)
                    if stage == stages - 1:
                        y_target = tensors["y"].long()
                        loss = F.cross_entropy(out.reshape(-1, vocab), y_target.reshape(-1))
                        round_loss += float(loss.detach())
                        saved.append((inp, loss))
                    else:
                        saved.append((inp, out))
                        assert down_sock is not None
                        P.send_msg(
                            down_sock,
                            {"type": "fwd", "mb": mb},
                            P.pack_state({"h": out.detach(), "y": tensors["y"]}),
                        )

            # Backward pass in reverse microbatch order (GPipe)
            for mb in range(microbatches - 1, -1, -1):
                if stages == 1:
                    loss = saved[mb]
                    (loss / microbatches).backward()
                elif stage == stages - 1:
                    inp, loss = saved[mb]
                    (loss / microbatches).backward()
                    assert up_sock is not None and inp.grad is not None
                    P.send_msg(
                        up_sock,
                        {"type": "bwd", "mb": mb},
                        P.pack_state({"g": inp.grad.detach()}),
                    )
                else:
                    assert down_sock is not None
                    hdr, blob = P.recv_msg(down_sock)
                    if hdr.get("type") != "bwd":
                        raise RuntimeError(f"stage {stage} expected bwd, got {hdr}")
                    grad = P.unpack_state(blob)["g"]
                    if stage == 0:
                        out = saved[mb]
                        out.backward(grad)
                    else:
                        inp, out = saved[mb]
                        out.backward(grad)
                        assert up_sock is not None and inp.grad is not None
                        P.send_msg(
                            up_sock,
                            {"type": "bwd", "mb": mb},
                            P.pack_state({"g": inp.grad.detach()}),
                        )

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

            msg: dict = {"type": "round_done", "round": r}
            if stage == stages - 1:
                msg["loss"] = round_loss / max(microbatches, 1)
            P.send_msg(ctrl, msg)

        # Wait for coordinator stop acknowledgement before closing.
        try:
            P.recv_msg(ctrl)
        except Exception:
            pass
        try:
            P.send_msg(ctrl, {"type": "bye"})
        except Exception:
            pass
        return 0
    finally:
        for sock in (up_sock, down_sock, ctrl, listener):
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mesh.stage")
    ap.add_argument("--coordinator", default="", help="host:port of coordinator")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--advertise", default=None)
    ap.add_argument("--data", default="sample")
    return run_stage(ap.parse_args(argv))

"""One participant. Trains locally, talks rarely."""

from __future__ import annotations

import argparse
import socket
import sys
import torch

from . import protocol as P
from .backends import build as build_backend
from .census import probe_local


def attack(delta: dict, kind: str, scale: float = 5.0) -> dict:
    """What a dishonest worker might send. Test fixture, not a feature."""
    flat = torch.cat([v.reshape(-1).float() for v in delta.values()])
    real = float(flat.norm())
    if kind == "noise":
        return {
            k: torch.randn_like(v, dtype=torch.float32) * (real * scale / max(v.numel(), 1) ** 0.5)
            for k, v in delta.items()
        }
    if kind == "subtle":
        rand = torch.cat(
            [torch.randn_like(v, dtype=torch.float32).reshape(-1) for v in delta.values()]
        )
        f = real / (float(rand.norm()) + 1e-12)
        out, i = {}, 0
        for k, v in delta.items():
            n = v.numel()
            out[k] = (rand[i : i + n] * f).reshape(v.shape)
            i += n
        return out
    raise ValueError(kind)


def make_backend(args, shard_index: int, shard_count: int):
    if args.backend == "toy":
        return build_backend(
            "toy",
            shard_index=shard_index,
            shard_count=shard_count,
            microbatch=args.microbatch,
            lr=args.lr,
        )
    from . import data as D

    tokens, _meta = D.load_tokens(args.tokens)
    return build_backend(
        "hf",
        model_name=args.model or None,
        tokens=tokens,
        shard_index=shard_index,
        shard_count=shard_count,
        seq_len=args.seq_len,
        microbatch=args.microbatch,
        lr=args.lr,
        lora_r=args.lora_r,
        local_vocab=args.vocab or 0,
        dtype=args.dtype,
    )


def run(args) -> int:
    torch.set_num_threads(1)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    # Everything expensive happens before the handshake: a worker that
    # registers and then spends 40 seconds loading a model looks like a
    # straggler and gets dropped for it.
    backend = make_backend(args, args.shard_index, args.shard_count)
    desc = backend.describe()

    profile = probe_local(args.worker_id)
    sock = socket.create_connection((args.host, args.port), timeout=120)
    sock.settimeout(600)
    # NOTE: the ring is not authenticated. The coordinator reads node_id,
    # profile and describe, and ignores anything else. Do not treat this as a
    # security boundary until the coordinator validates an identity.
    P.send_msg(
        sock,
        {
            "type": "register",
            "node_id": args.worker_id,
            "profile": profile.to_dict(),
            "describe": desc,
        },
    )
    header, _ = P.recv_msg(sock)
    if header.get("type") != "welcome":
        print(f"[{args.worker_id}] handshake failed: {header}", file=sys.stderr)
        return 1

    H = int(header["H"])
    print(
        f"[{args.worker_id}] up  shard {args.shard_index}/{args.shard_count}  "
        f"backend={desc['backend']}  params={desc.get('params', 0):,}  "
        f"adapter={desc.get('adapter_params', '-')}  H={H}",
        flush=True,
    )

    while True:
        header, payload = P.recv_msg(sock)
        kind = header.get("type")
        if kind == "stop":
            break
        if kind != "round":
            continue
        r = int(header["round"])
        state = P.unpack_state(payload)

        delta = backend.local_delta(state, H, args.lr, seed=r)
        if args.byzantine:
            delta = attack(delta, args.byzantine, args.attack_scale)

        new_state = {k: state[k] - delta[k] for k in state}
        loss = backend.eval_loss(new_state)

        P.send_msg(
            sock,
            {"type": "update", "round": r, "loss": loss},
            P.compress(delta, header.get("compression", "int8")),
        )

    P.send_msg(sock, {"type": "bye"})
    sock.close()
    print(f"[{args.worker_id}] done", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mesh.worker")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--worker-id", default="worker-0")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--backend", default="toy", choices=["toy", "hf"])
    ap.add_argument("--model", default="")
    ap.add_argument("--tokens", default="")
    ap.add_argument("--vocab", type=int, default=0)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--microbatch", type=int, default=1)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--byzantine", default="", choices=["", "noise", "subtle"])
    ap.add_argument("--attack-scale", type=float, default=5.0)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

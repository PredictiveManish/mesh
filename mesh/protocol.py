"""Wire framing and the DiLoCo outer optimiser.

Payloads are safetensors blobs produced by :mod:`mesh.codec`. Nothing here
deserialises a pickle.
"""
from __future__ import annotations

import json
import struct

import torch

from .codec import decode as codec_decode
from .codec import encode as codec_encode

HEADER = struct.Struct("!II")     # (header length, payload length)
MAX_HEADER = 64 * 1024
MAX_PAYLOAD = 256 * 1024 * 1024   # 256 MB; a peer must never get to ask for more


def _check_lengths(header_len: int, payload_len: int) -> None:
    """Reject a frame before allocating anything for it.

    The announced lengths come from the network. Without this a peer can claim
    a 4 GB payload and have us try to read it.
    """
    if not 0 < header_len <= MAX_HEADER:
        raise ValueError(f"invalid header length: {header_len}")
    if not 0 <= payload_len <= MAX_PAYLOAD:
        raise ValueError(f"invalid payload length: {payload_len}")


def unpack_header(frame: bytes) -> tuple[dict, int, int]:
    """Split a packed frame into (header, header_len, payload_len)."""
    if len(frame) < HEADER.size:
        raise ValueError("incomplete frame header")
    hl, pl = HEADER.unpack(frame[:HEADER.size])
    _check_lengths(hl, pl)
    end = HEADER.size + hl
    if len(frame) < end:
        raise ValueError("incomplete message header")
    return json.loads(frame[HEADER.size:end]), hl, pl


# ---------------------------------------------------------------- framing
def pack_msg(header: dict, payload: bytes = b"") -> bytes:
    h = json.dumps(header).encode()
    _check_lengths(len(h), len(payload))
    return HEADER.pack(len(h), len(payload)) + h + payload


def send_msg(sock, header: dict, payload: bytes = b"") -> None:
    sock.sendall(pack_msg(header, payload))


def _recv_exact(sock, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return buf


def recv_msg(sock) -> tuple[dict, bytes]:
    hl, pl = HEADER.unpack(_recv_exact(sock, 8))
    _check_lengths(hl, pl)
    header = json.loads(_recv_exact(sock, hl))
    payload = _recv_exact(sock, pl) if pl else b""
    return header, payload


async def asend(writer, header: dict, payload: bytes = b"") -> None:
    writer.write(pack_msg(header, payload))
    await writer.drain()


async def arecv(reader) -> tuple[dict, bytes]:
    head = await reader.readexactly(8)
    hl, pl = HEADER.unpack(head)
    _check_lengths(hl, pl)
    header = json.loads(await reader.readexactly(hl))
    payload = await reader.readexactly(pl) if pl else b""
    return header, payload


# ------------------------------------------------------------ tensor codec
def pack_state(state: dict) -> bytes:
    return codec_encode(state, "none")


def unpack_state(blob: bytes) -> dict:
    return codec_decode(blob, "none")


def compress(delta: dict, mode: str = "int8") -> bytes:
    return codec_encode(delta, mode)


def decompress(blob: bytes, mode: str = "int8") -> dict:
    return codec_decode(blob, mode)


# ------------------------------------------------------------ outer optimiser
class OuterOptimizer:
    """Nesterov momentum over pseudo-gradients (DiLoCo's outer loop).

    ``delta = theta_start - theta_local``, so lr=1 with no momentum is federated
    averaging. Momentum is what makes it an optimiser rather than a blender.
    """

    def __init__(self, state: dict, lr: float = 1.0, beta: float = 0.9):
        self.lr, self.beta = lr, beta
        self.momentum = {k: torch.zeros_like(v) for k, v in state.items()}

    def step(self, state: dict, delta_avg: dict) -> dict:
        out = {}
        for k, v in state.items():
            if k not in delta_avg:
                out[k] = v
                continue
            m = self.beta * self.momentum[k] + delta_avg[k]
            self.momentum[k] = m
            out[k] = v - self.lr * (delta_avg[k] + self.beta * m)
        return out

"""LAN address helpers for multi-machine pipeline runs."""

from __future__ import annotations

import socket


def lan_ip() -> str:
    """Best-effort outbound LAN IP without sending any packet."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        return ip or "127.0.0.1"
    except OSError:
        return "127.0.0.1"
    finally:
        try:
            s.close()
        except OSError:
            pass


def resolve(bind: str, advertise: str | None = None) -> str:
    """Resolve the address a stage or coordinator advertises to peers."""
    if advertise and advertise.lower() != "auto":
        return advertise
    if bind and bind not in ("0.0.0.0", "::"):
        return bind
    return lan_ip()

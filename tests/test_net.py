"""Tests for LAN address resolution helpers."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mesh.net import lan_ip, resolve


def test_lan_ip_is_a_string():
    ip = lan_ip()
    assert isinstance(ip, str) and ip


def test_resolve_prefers_explicit():
    assert resolve("0.0.0.0", "10.0.0.5") == "10.0.0.5"


def test_resolve_auto_falls_back():
    assert resolve("0.0.0.0", None) == resolve("0.0.0.0", "auto")


def test_resolve_preserves_specific_bind_when_auto():
    assert resolve("127.0.0.1", None) == "127.0.0.1"
    assert resolve("127.0.0.1", "auto") == "127.0.0.1"

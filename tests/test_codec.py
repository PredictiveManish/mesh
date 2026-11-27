"""The wire format must be safetensors, never pickle."""

import pickle
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from mesh.codec import MAX_PAYLOAD_BYTES, CodecError, decode, encode


def test_roundtrip_is_lossless_in_none_mode():
    sd = {"a": torch.randn(8, 4), "b": torch.randn(3)}
    back = decode(encode(sd, "none"), "none")
    assert set(back) == set(sd)
    for k in sd:
        assert torch.allclose(back[k], sd[k])


def test_int8_is_smaller_and_close():
    sd = {"w": torch.randn(1024)}
    raw, q = encode(sd, "none"), encode(sd, "int8")
    assert len(q) < len(raw) / 2
    err = (decode(q, "int8")["w"] - sd["w"]).abs().max().item()
    assert err < 0.05


def test_payload_is_not_pickle():
    blob = encode({"a": torch.randn(4)}, "none")
    # pickle protocol 2+ starts with \x80; safetensors starts with a length header
    assert not blob.startswith(b"\x80")
    with pytest.raises(CodecError):
        decode(pickle.dumps({"a": 1}), "none")


def test_rejects_garbage_and_oversize():
    with pytest.raises(CodecError):
        decode(b"\x00" * 64, "none")
    with pytest.raises(CodecError):
        decode(b"x" * (MAX_PAYLOAD_BYTES + 1), "none")


def test_int8_without_scale_is_rejected():
    """A payload missing its scale tensor must not silently decode."""
    from safetensors.torch import save as st_save

    blob = st_save({"w": torch.zeros(4, dtype=torch.int8)})
    with pytest.raises(CodecError):
        decode(blob, "int8")


def test_empty_state_is_valid():
    assert decode(encode({}, "int8"), "int8") == {}

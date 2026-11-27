"""The real HF/peft code path, exercised offline with a locally built model.

This proves the plumbing: transformers + peft + LoRA + adapter-only state.
It does NOT prove that a pretrained checkpoint trains well — that needs a
machine with enough RAM to load one. See docs/AUDIT.md §6.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")


from mesh import data as D
from mesh.backends import HFBackend


@pytest.fixture(scope="module")
def stack():
    text = D.load_text("sample")[:20000]
    tok = D.train_tokenizer(text, 256)
    ids = D.tokenize_with(text, tok)
    return ids, tok.vocab_size


def test_adapter_is_a_small_fraction_of_the_model(stack):
    ids, vocab = stack
    be = HFBackend(
        local_vocab=vocab,
        tokens=ids,
        shard_index=0,
        shard_count=2,
        seq_len=32,
        microbatch=1,
        lora_r=4,
    )
    d = be.describe()
    assert d["backend"] == "hf"
    assert 0 < d["adapter_share"] < 0.10, d
    # only adapter tensors are trainable
    assert all(p.requires_grad for p in be.model.parameters() if p.requires_grad)
    n_train = sum(p.numel() for p in be.model.parameters() if p.requires_grad)
    assert n_train == d["adapter_params"]


def test_state_and_delta_have_adapter_shapes_only(stack):
    ids, vocab = stack
    be = HFBackend(
        local_vocab=vocab,
        tokens=ids,
        shard_index=0,
        shard_count=1,
        seq_len=32,
        microbatch=1,
        lora_r=4,
    )
    state = be.initial_state()
    assert state and all(t.is_floating_point() for t in state.values())
    delta = be.local_delta(state, steps=2, lr=1e-3, seed=0)
    assert set(delta) == set(state)
    for k in state:
        assert delta[k].shape == state[k].shape


def test_shards_are_disjoint_and_stable(stack):
    ids, _ = stack
    a = D.shard(ids, 0, 2)
    b = D.shard(ids, 1, 2)
    assert a.numel() and b.numel()
    assert a[-1].item() != b[0].item()
    # same index -> same slice regardless of call order
    assert torch.equal(D.shard(ids, 1, 2), b)


def test_eval_loss_is_finite_and_reproducible(stack):
    ids, vocab = stack
    be = HFBackend(
        local_vocab=vocab,
        tokens=ids,
        shard_index=0,
        shard_count=1,
        seq_len=32,
        microbatch=1,
        lora_r=4,
    )
    state = be.initial_state()
    a = be.eval_loss(state)
    b = be.eval_loss(state)
    assert a == pytest.approx(b)
    assert 0 < a < 20

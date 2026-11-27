"""Training backends.

A backend owns a model and a slice of data and knows three things: its initial
trainable state, how to take ``H`` local steps from a given state, and how to
score a state on held-out data.

Two backends ship:

``toy``
    A 108k-parameter transformer over a synthetic corpus. Fast enough for CI,
    and *not* a language model. Every number it produces is a protocol test.

``hf``
    A real HuggingFace causal LM with LoRA adapters. Only the adapter tensors
    are trainable and only they are ever sent over the wire.
"""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F

from . import data as D
from . import model as M


class Backend(Protocol):
    name: str

    def initial_state(self) -> dict[str, torch.Tensor]: ...
    def local_delta(self, state: dict, steps: int, lr: float, seed: int) -> dict: ...
    def eval_loss(self, state: dict) -> float: ...
    def param_count(self) -> int: ...
    def describe(self) -> dict: ...


# --------------------------------------------------------------------- toy
class ToyBackend:
    """CI fixture. Synthetic corpus, 108k parameters, no tokenizer."""

    name = "toy"

    def __init__(
        self,
        shard_index: int = 0,
        shard_count: int = 1,
        microbatch: int = 4,
        seq_len: int = M.SEQ_LEN,
        lr: float = 1e-3,
    ):
        self.model = M.build()
        self.microbatch, self.seq_len = microbatch, seq_len
        self.lr = lr
        corpus = M.make_corpus()
        train = corpus[: int(len(corpus) * 0.95)]
        self.data = M.shard(train, shard_index, max(shard_count, 1))
        self.gen = torch.Generator().manual_seed(1000 + shard_index)

    def initial_state(self):
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def local_delta(self, state, steps, lr, seed):
        self.model.load_state_dict(state)
        before = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr or self.lr, weight_decay=0.01)
        self.model.train()
        for _ in range(steps):
            x, y = M.batch(self.data, self.microbatch, self.seq_len, self.gen)
            loss = F.cross_entropy(self.model(x).reshape(-1, M.VOCAB), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
        after = self.model.state_dict()
        return {k: (before[k] - after[k]).detach().float() for k in before}

    @torch.no_grad()
    def eval_loss(self, state):
        self.model.load_state_dict(state)
        self.model.eval()
        x, y = M.batch(self.data[-4096:], 8, self.seq_len, torch.Generator().manual_seed(1234))
        loss = F.cross_entropy(self.model(x).reshape(-1, M.VOCAB), y.reshape(-1))
        return float(loss)

    def param_count(self):
        return M.n_params(self.model)

    def describe(self):
        return {
            "backend": "toy",
            "params": self.param_count(),
            "note": "synthetic corpus, 40-token vocab — protocol test only",
        }


# ---------------------------------------------------------------------- hf
DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def _infer_targets(model) -> list[str]:
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    hit = [t for t in DEFAULT_TARGETS if t in names]
    return hit or ["c_attn", "c_proj"]  # GPT-2 style fallback


def build_local_lm(vocab_size: int, hidden: int = 64, layers: int = 2, heads: int = 4):
    """A real ``transformers`` model with a small config, built without a download.

    Used by the test suite so the HF code path is exercised offline. Random
    weights — it proves the plumbing, not model quality.
    """
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=hidden * 4,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        max_position_embeddings=512,
    )
    return LlamaForCausalLM(cfg)


class HFBackend:
    """LoRA fine-tuning of a real causal LM. Only adapters move."""

    name = "hf"

    def __init__(
        self,
        model_name: str | None = None,
        tokens: torch.Tensor | None = None,
        shard_index: int = 0,
        shard_count: int = 1,
        seq_len: int = 128,
        microbatch: int = 1,
        lr: float = 2e-4,
        lora_r: int = 8,
        lora_alpha: int = 16,
        local_vocab: int = 0,
        dtype: str = "float32",
    ):
        from peft import LoraConfig, get_peft_model

        self.seq_len, self.microbatch, self.lr = seq_len, microbatch, lr

        if local_vocab:
            base = build_local_lm(local_vocab)
            self.model_id = f"local-llama-{local_vocab}v"
        else:
            from transformers import AutoModelForCausalLM

            dt = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[
                dtype
            ]
            base = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=dt, low_cpu_mem_usage=True
            )
            self.model_id = model_name

        targets = _infer_targets(base)
        self.model = get_peft_model(
            base,
            LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                bias="none",
                target_modules=targets,
                task_type="CAUSAL_LM",
            ),
        )
        self.targets = targets

        if tokens is None:
            raise ValueError("HFBackend needs token ids; pass tokens=")
        # last 5% of the shard is held out for eval
        shard = D.shard(tokens, shard_index, max(shard_count, 1))
        cut = max(int(shard.numel() * 0.95), self.seq_len * 4)
        self.train_ids = shard[:cut]
        self.val_ids = shard[cut:] if shard.numel() - cut > self.seq_len * 2 else shard[:cut]
        self.gen = torch.Generator().manual_seed(2000 + shard_index)

    # -- state ---------------------------------------------------------
    def initial_state(self):
        from peft import get_peft_model_state_dict

        return {
            k: v.detach().clone().float() for k, v in get_peft_model_state_dict(self.model).items()
        }

    def _set_state(self, state):
        from peft import set_peft_model_state_dict

        missing = set_peft_model_state_dict(self.model, {k: v.clone() for k, v in state.items()})
        if getattr(missing, "unexpected_keys", None):
            raise ValueError(f"unexpected adapter keys: {missing.unexpected_keys[:3]}")

    # -- training ------------------------------------------------------
    def local_delta(self, state, steps, lr, seed):
        self._set_state(state)
        before = {k: v.detach().clone() for k, v in self.initial_state().items()}
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr or self.lr)
        self.model.train()
        for _ in range(steps):
            x, y = D.batch(self.train_ids, self.microbatch, self.seq_len, self.gen)
            out = self.model(input_ids=x, attention_mask=torch.ones_like(x))
            logits = out.logits[:, :-1, :].reshape(-1, out.logits.size(-1))
            loss = F.cross_entropy(logits, y[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        after = self.initial_state()
        return {k: (before[k] - after[k]).detach() for k in before}

    @torch.no_grad()
    def eval_loss(self, state):
        self._set_state(state)
        self.model.eval()
        total, n = 0.0, 0
        gen = torch.Generator().manual_seed(4242)
        for _ in range(4):
            x, y = D.batch(self.val_ids, 1, self.seq_len, gen)
            out = self.model(input_ids=x, attention_mask=torch.ones_like(x))
            logits = out.logits[:, :-1, :].reshape(-1, out.logits.size(-1))
            total += float(F.cross_entropy(logits, y[:, 1:].reshape(-1)))
            n += 1
        return total / max(n, 1)

    # -- metadata ------------------------------------------------------
    def param_count(self):
        return sum(p.numel() for p in self.model.parameters())

    def adapter_param_count(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def describe(self):
        base = self.param_count()
        ada = self.adapter_param_count()
        return {
            "backend": "hf",
            "model": self.model_id,
            "params": base,
            "adapter_params": ada,
            "adapter_share": round(ada / max(base, 1), 5),
            "targets": self.targets,
            "seq_len": self.seq_len,
        }


def build(kind: str, **kw) -> Backend:
    if kind == "toy":
        return ToyBackend(
            **{
                k: v
                for k, v in kw.items()
                if k in ("shard_index", "shard_count", "microbatch", "seq_len", "lr")
            }
        )
    if kind == "hf":
        return HFBackend(**kw)
    raise ValueError(f"unknown backend {kind!r}")

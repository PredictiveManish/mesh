"""Corpora, tokenisation and sharding.

Two things matter here and they are easy to get wrong:

* **Shards are content-addressed by index, not by arrival order.** Worker ``i``
  always gets slice ``i`` of ``n``, so a node that rejoins mid-run resumes on
  the same data instead of silently taking someone else's.
* **Tokenisation happens once, in the launcher.** Every worker loading its own
  tokenizer and re-encoding the corpus would multiply memory by the node count.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample.txt"


def load_text(spec: str) -> str:
    """``sample`` | ``path/to/file.txt`` | ``hf:<dataset>[:config[:split]]``."""
    if spec in ("sample", "", None):
        return SAMPLE.read_text(encoding="utf-8", errors="ignore")

    if spec.startswith("hf:"):
        from datasets import load_dataset

        parts = spec[3:].split(":")
        name = parts[0]
        cfg = parts[1] if len(parts) > 1 and parts[1] else None
        split = parts[2] if len(parts) > 2 else "train"
        ds = load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
        col = "text" if "text" in ds.column_names else ds.column_names[0]
        return "\n".join(str(x) for x in ds[col])

    path = Path(spec)
    if not path.exists():
        raise FileNotFoundError(f"no such corpus: {spec}")
    return path.read_text(encoding="utf-8", errors="ignore")


def train_tokenizer(text: str, vocab_size: int = 2048):
    """Train a byte-level BPE on the corpus itself.

    Done so the offline path needs no download. For real runs, pass the model's
    own tokenizer instead — see ``tokenize_with``.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<unk>", "<eos>", "<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tk.train_from_iterator([text], trainer=trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", eos_token="<eos>", pad_token="<pad>")


def tokenize_with(text: str, tokenizer, seq_len: int = 128) -> torch.Tensor:
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    return ids.to(torch.long)


def save_tokens(ids: torch.Tensor, path: str | Path) -> str:
    """Persist token ids plus a digest, so a worker can verify what it loaded."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ids, path.with_suffix(".pt"))          # local file, not a wire payload
    digest = hashlib.sha256(ids.numpy().tobytes()).hexdigest()[:16]
    meta = {"tokens": int(ids.numel()), "sha256_16": digest, "path": str(path.with_suffix(".pt"))}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return digest


def load_tokens(path: str | Path) -> tuple[torch.Tensor, dict]:
    path = Path(path)
    ids = torch.load(path.with_suffix(".pt"), weights_only=True)
    meta = json.loads(path.with_suffix(".json").read_text())
    digest = hashlib.sha256(ids.numpy().tobytes()).hexdigest()[:16]
    if digest != meta.get("sha256_16"):
        raise ValueError(f"token file {path} does not match its manifest")
    return ids, meta


def shard(tokens: torch.Tensor, index: int, count: int) -> torch.Tensor:
    """Contiguous slice by index. Independent of who joined when."""
    n = tokens.numel()
    lo = (n * index) // count
    hi = (n * (index + 1)) // count
    return tokens[lo:hi]


def batch(data: torch.Tensor, bs: int, seq: int, gen: torch.Generator):
    if data.numel() < seq + 2:
        raise ValueError(f"shard too small ({data.numel()} tokens) for seq={seq}")
    ix = torch.randint(0, data.numel() - seq - 1, (bs,), generator=gen)
    x = torch.stack([data[i:i + seq] for i in ix])
    y = torch.stack([data[i + 1:i + seq + 1] for i in ix])
    return x, y

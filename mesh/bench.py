"""Single-machine training efficiency benchmark (`mesh bench`).

Measures achieved training TFLOPS and Model FLOPs Utilisation (MFU) using a
transformer sized to saturate the local GPU without OOMing.
"""

from __future__ import annotations

import csv
import json
import platform
import socket
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gpuspec import peak_tflops
from .telemetry import node_identity, probe

CSV_COLUMNS = [
    "timestamp",
    "gpu_name",
    "vram_gb",
    "params",
    "seq_len",
    "batch",
    "precision",
    "steps",
    "achieved_tflops",
    "peak_tflops",
    "mfu",
    "mfu_first",
    "mfu_sustained",
    "throttles",
    "torch_version",
    "cuda_version",
    "hostname",
]

MAX_AUTO_PARAMS = 200_000_000
VRAM_BUDGET_FRAC = 0.60
THROTTLE_DROP_FRAC = 0.15


def estimate_flops(params: float, tokens: float) -> float:
    """Standard 6 * N * tokens training FLOPs estimate (2N fwd + 4N bwd)."""
    return 6.0 * float(params) * float(tokens)


def compute_mfu(achieved_tflops: float, peak_tflops_val: float | None = None, **kw) -> float | None:
    """Ratio of achieved TFLOPS to dense peak TFLOPS, or None if peak is unknown."""
    # Accept both `peak_tflops_val` positionally and `peak_tflops=` by keyword.
    if "peak_tflops" in kw:
        peak_tflops_val = kw.pop("peak_tflops")
    if kw:
        raise TypeError(f"unexpected keyword arguments: {sorted(kw)}")
    if peak_tflops_val is None or peak_tflops_val <= 0:
        return None
    return float(achieved_tflops) / float(peak_tflops_val)


def _pick_architecture(target_params: int, seq_len: int, vocab: int = 2048) -> tuple[int, int, int]:
    """Pick (d_model, n_layers, n_heads) close to ``target_params``."""
    best = (128, 2, 4)
    best_diff = float("inf")
    for d_model in (128, 192, 256, 384, 512, 768, 1024):
        heads = max(4, d_model // 64)
        per_layer = 12 * d_model * d_model
        embed = (vocab + seq_len) * d_model + vocab * d_model
        for n_layers in range(2, 25):
            est = embed + n_layers * per_layer
            diff = abs(est - target_params)
            if diff < best_diff:
                best_diff = diff
                best = (d_model, n_layers, heads)
    return best


def auto_target_params(vram_gb: float, batch: int, seq_len: int) -> int:
    """Largest model fitting ~60% of VRAM with activations, capped at 200M."""
    if vram_gb <= 0:
        return 1_000_000
    budget_bytes = vram_gb * 1e9 * VRAM_BUDGET_FRAC
    # Reserve rough activation headroom (~12 * B * S * D * L bytes, approximated conservatively).
    act_reserve = batch * seq_len * 200_000
    weight_budget = max(budget_bytes - act_reserve, budget_bytes * 0.5)
    # 16 B/param covers fp32 master/Adam states + weights + gradients.
    est = int(weight_budget / 16.0)
    return max(1_000_000, min(MAX_AUTO_PARAMS, est))


class BenchTransformer(nn.Module):
    """Pre-norm causal transformer used solely to exercise GEMM + attention throughput."""

    def __init__(self, vocab: int, seq_len: int, d_model: int, n_layers: int, n_heads: int):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b, t = x.shape
        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        h = self.tok(x) + self.pos(pos)
        h = self.blocks(h, mask=self.mask[:t, :t], is_causal=True)
        logits = self.head(self.ln(h))
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


@dataclass
class BenchResult:
    timestamp: str
    gpu_name: str
    vram_gb: float
    params: int
    seq_len: int
    batch: int
    precision: str
    steps: int
    achieved_tflops: float
    peak_tflops: float | None
    mfu: float | None
    mfu_first: float | None
    mfu_sustained: float | None
    throttles: bool
    torch_version: str
    cuda_version: str
    hostname: str
    tokens_per_s: float = 0.0
    step_ms: float = 0.0
    is_gpu: bool = False

    def to_csv_row(self) -> dict[str, Any]:
        return {col: getattr(self, col) for col in CSV_COLUMNS}


def supported_precisions(use_cuda: bool) -> list[str]:
    if not use_cuda:
        return ["fp32"]
    out = ["fp32", "fp16"]
    if torch.cuda.is_bf16_supported():
        out.insert(1, "bf16")
    return out


def default_precision(use_cuda: bool) -> str:
    if not use_cuda:
        return "fp32"
    return "bf16" if torch.cuda.is_bf16_supported() else "fp16"


def _sync(use_cuda: bool) -> None:
    if use_cuda:
        torch.cuda.synchronize()


def run_single_bench(
    *,
    params_override: int = 0,
    seq_len: int = 0,
    batch: int = 0,
    steps: int = 0,
    min_seconds: float = 60.0,
    precision: str = "auto",
) -> BenchResult:
    """Run one timed training benchmark on CUDA (if available) or CPU."""
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    if use_cuda:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_gb = round(props.total_memory / 1e9, 2)
        cuda_ver = torch.version.cuda or ""
        seq = seq_len or 512
        bs = batch or 8
        prec = default_precision(True) if precision == "auto" else precision
        target_params = params_override or auto_target_params(vram_gb, bs, seq)
    else:
        gpu_name = "CPU (not a GPU)"
        vram_gb = 0.0
        cuda_ver = ""
        seq = seq_len or 128
        bs = batch or 2
        prec = "fp32" if precision == "auto" else precision
        target_params = params_override or 1_000_000

    vocab = 2048
    d_model, n_layers, n_heads = _pick_architecture(target_params, seq, vocab=vocab)
    model = BenchTransformer(vocab, seq, d_model, n_layers, n_heads).to(device)
    actual_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(prec)
    use_amp = use_cuda and amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and prec == "fp16"))

    # Pre-build batches outside the timed region.
    pool_size = 8
    batches = [
        (
            torch.randint(0, vocab, (bs, seq), device=device),
            torch.randint(0, vocab, (bs, seq), device=device),
        )
        for _ in range(pool_size)
    ]

    def _one_step(idx: int) -> None:
        x, y = batches[idx % pool_size]
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = model(x, y)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        else:
            loss = model(x, y)
            loss.backward()
            opt.step()
        opt.zero_grad(set_to_none=True)

    model.train()
    # Warmup: 5 discarded steps for CUDA context, autotuning, and clock ramp.
    for i in range(5):
        _one_step(i)
    _sync(use_cuda)

    tokens_per_step = bs * seq
    flops_per_step = estimate_flops(actual_params, tokens_per_step)
    peak = peak_tflops(gpu_name, prec) if use_cuda else None

    t_10: float | None = None
    t_50: float | None = None
    sustained_mode = use_cuda and steps <= 0
    target_steps = steps if steps > 0 else (60 if use_cuda else 10)

    _sync(use_cuda)
    t0 = time.perf_counter()
    step = 0
    while True:
        _one_step(step)
        step += 1
        if step == 10:
            _sync(use_cuda)
            t_10 = time.perf_counter()
        elif step == 50:
            _sync(use_cuda)
            t_50 = time.perf_counter()

        if sustained_mode:
            if step >= 60 and (time.perf_counter() - t0) >= min_seconds:
                break
        elif step >= target_steps:
            break

    _sync(use_cuda)
    t_end = time.perf_counter()

    elapsed = max(t_end - t0, 1e-9)
    elapsed_per_step = elapsed / step
    achieved_tflops = (flops_per_step / elapsed_per_step) / 1e12
    mfu = compute_mfu(achieved_tflops, peak)

    mfu_first: float | None = None
    if t_10 is not None and peak is not None:
        first_tflops = (flops_per_step / max((t_10 - t0) / 10.0, 1e-9)) / 1e12
        mfu_first = compute_mfu(first_tflops, peak)

    mfu_sustained: float | None = None
    if t_50 is not None and step > 50 and peak is not None:
        sust_tflops = (flops_per_step / max((t_end - t_50) / (step - 50), 1e-9)) / 1e12
        mfu_sustained = compute_mfu(sust_tflops, peak)

    throttles = bool(
        mfu_first is not None
        and mfu_sustained is not None
        and mfu_sustained < mfu_first * (1.0 - THROTTLE_DROP_FRAC)
    )

    return BenchResult(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        params=actual_params,
        seq_len=seq,
        batch=bs,
        precision=prec,
        steps=step,
        achieved_tflops=round(achieved_tflops, 3),
        peak_tflops=peak,
        mfu=round(mfu, 4) if mfu is not None else None,
        mfu_first=round(mfu_first, 4) if mfu_first is not None else None,
        mfu_sustained=round(mfu_sustained, 4) if mfu_sustained is not None else None,
        throttles=throttles,
        torch_version=torch.__version__,
        cuda_version=cuda_ver,
        hostname=socket.gethostname() if use_cuda else platform.node() or "cpu",
        tokens_per_s=round((step * tokens_per_step) / elapsed, 1),
        step_ms=round(elapsed_per_step * 1000.0, 2),
        is_gpu=use_cuda,
    )


def run_sweep(
    *,
    params_override: int = 0,
    seq_len: int = 0,
    batch: int = 0,
    steps: int = 0,
    min_seconds: float = 60.0,
) -> list[BenchResult]:
    """Sweep supported precisions and batch sizes on this device."""
    use_cuda = torch.cuda.is_available()
    precisions = supported_precisions(use_cuda)
    if batch > 0:
        batches = [batch]
    elif use_cuda:
        batches = [1, 4, 8]
    else:
        batches = [1, 2]

    results: list[BenchResult] = []
    for prec in precisions:
        for bs in batches:
            try:
                res = run_single_bench(
                    params_override=params_override,
                    seq_len=seq_len,
                    batch=bs,
                    steps=steps,
                    min_seconds=min_seconds,
                    precision=prec,
                )
                results.append(res)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                break
    return results


def render_result(res: BenchResult) -> str:
    """Format a single BenchResult as a readable table."""
    lines: list[str] = [""]
    if not res.is_gpu:
        lines.append("  NOTE: No CUDA device found — running on CPU. This result is NOT GPU data.")
        lines.append("")
    lines.append(f"  Device         {res.gpu_name}")
    if res.is_gpu:
        lines.append(f"  VRAM           {res.vram_gb:.1f} GB")
    lines.append(
        f"  Model          {res.params / 1e6:.1f}M params, seq {res.seq_len}, batch {res.batch}"
    )
    lines.append(f"  Precision      {res.precision}  ({res.steps} steps)")
    lines.append("")
    lines.append(f"  achieved       {res.achieved_tflops:.2f} TFLOPS")
    peak_str = f"{res.peak_tflops:.1f} TFLOPS" if res.peak_tflops is not None else "null (unknown)"
    mfu_str = f"{res.mfu * 100:.1f}%" if res.mfu is not None else "null"
    lines.append(f"  peak (dense)   {peak_str}")
    lines.append(f"  MFU            {mfu_str}")
    if res.mfu_sustained is not None:
        throt = "yes" if res.throttles else "no"
        lines.append(f"  sustained MFU  {res.mfu_sustained * 100:.1f}%   (throttling: {throt})")
    lines.append("")
    lines.append(f"  tokens/s       {res.tokens_per_s:,.0f}")
    lines.append(f"  step time      {res.step_ms:.1f} ms")
    lines.append("")
    return "\n".join(lines)


def render_sweep(results: list[BenchResult]) -> str:
    """Format a precision/batch sweep table."""
    if not results:
        return "\n  No sweep configurations completed.\n"
    out = [""]
    if not results[0].is_gpu:
        out.append("  NOTE: No CUDA device found — running on CPU. This result is NOT GPU data.")
        out.append("")
    out.append(f"  Device: {results[0].gpu_name}  ({results[0].params / 1e6:.1f}M params)")
    out.append(
        f"  {'prec':<6} {'batch':>5} {'TFLOPS':>8} {'peak':>8} {'MFU':>8} {'tok/s':>10} {'ms/step':>9}"
    )
    out.append("  " + "-" * 58)
    for r in results:
        pk = f"{r.peak_tflops:.1f}" if r.peak_tflops is not None else "null"
        mfu = f"{r.mfu * 100:.1f}%" if r.mfu is not None else "null"
        out.append(
            f"  {r.precision:<6} {r.batch:5d} {r.achieved_tflops:8.2f} {pk:>8} "
            f"{mfu:>8} {r.tokens_per_s:10,.0f} {r.step_ms:9.1f}"
        )
    out.append("")
    return "\n".join(out)


def append_csv(path: str | Path, results: list[BenchResult]) -> None:
    """Append benchmark rows to a CSV file, writing the header if empty/new."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_header = not p.exists() or p.stat().st_size == 0
    with p.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        for r in results:
            writer.writerow(r.to_csv_row())


def report_results(
    server: str, token: str, results: list[BenchResult], timeout: float = 10.0
) -> dict:
    """POST benchmark results to an existing coordinator `/api/v1/nodes` endpoint."""
    rep = probe(location="off", consent_location=False).to_dict()
    rep["node_id"] = node_identity()
    if results:
        best = max(results, key=lambda r: r.achieved_tflops)
        rep["tflops_measured"] = best.achieved_tflops
        rep["extra"]["bench"] = [r.to_csv_row() for r in results]
        rep["bench"] = [r.to_csv_row() for r in results]

    url = f"{server.rstrip('/')}/api/v1/nodes"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Mesh-Token"] = token
    req = urllib.request.Request(
        url, data=json.dumps(rep).encode("utf-8"), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def run_cli(args) -> int:
    """Entry point for `mesh bench`."""
    if not getattr(args, "sweep", False) and args.precision not in (
        "auto",
        *supported_precisions(torch.cuda.is_available()),
    ):
        print(
            f"  precision {args.precision!r} is not supported on this device",
            flush=True,
        )
        return 1

    if getattr(args, "sweep", False):
        results = run_sweep(
            params_override=int(args.params),
            seq_len=args.seq_len,
            batch=args.batch,
            steps=args.steps,
            min_seconds=args.duration,
        )
        print(render_sweep(results))
    else:
        res = run_single_bench(
            params_override=int(args.params),
            seq_len=args.seq_len,
            batch=args.batch,
            steps=args.steps,
            min_seconds=args.duration,
            precision=args.precision,
        )
        results = [res]
        print(render_result(res))

    if getattr(args, "json", ""):
        Path(args.json).write_text(
            json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
        )
        print(f"  wrote json to {args.json}")

    if getattr(args, "csv", ""):
        append_csv(args.csv, results)
        print(f"  appended {len(results)} row(s) to {args.csv}")

    if getattr(args, "report", ""):
        try:
            resp = report_results(args.report, args.token, results)
            print(f"  reported to {args.report} (fleet_size={resp.get('fleet_size')})")
        except Exception as exc:
            print(f"  failed to report to {args.report}: {exc}")
            return 1

    return 0

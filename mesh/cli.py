"""Command line: census, plan, run."""

from __future__ import annotations

import argparse
from pathlib import Path
import asyncio
import json
import os
import subprocess
import sys
import time

from .census import load_fleet, probe_local, save_fleet, synthetic_fleet
from .planner import plan, render
from .types import JobSpec

DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"

BAR = "=" * 72


#  census
def cmd_census(args) -> int:
    if args.fleet:
        nodes = synthetic_fleet(args.fleet, seed=args.seed)
        if args.out:
            save_fleet(nodes, args.out)
    elif args.file:
        nodes = load_fleet(args.file)
    else:
        nodes = [probe_local()]

    print(f"\n  {len(nodes)} node(s)\n")
    print(f"  {'node':<16} {'kind':<4} {'vram':>8} {'tflops':>8} {'up/down Mbps':>18}")
    print("  " + "-" * 60)
    for n in nodes[: args.show]:
        print("  " + n.summary())
    if len(nodes) > args.show:
        print(f"  ... {len(nodes) - args.show} more")

    tiers: dict[float, int] = {}
    for n in nodes:
        tiers[n.vram_gb] = tiers.get(n.vram_gb, 0) + 1
    print("\n  memory tiers: " + "  ".join(f"{int(k)}GB x{v}" for k, v in sorted(tiers.items())))
    total = sum(n.vram_gb for n in nodes)
    print(f"  pooled VRAM: {total:,.0f} GB")
    print(f"  pooled peak: {sum(n.tflops_bf16 for n in nodes):,.0f} TFLOPS (nameplate)\n")
    if args.out:
        print(f"  written to {args.out}\n")
    return 0


# -- plan
def cmd_plan(args) -> int:
    nodes = load_fleet(args.file) if args.file else synthetic_fleet(args.fleet, seed=args.seed)
    if getattr(args, "pipeline", False):
        from .pipeline import plan_pipeline, render_pipeline

        params = args.params * 1e9
        d_model = args.d_model or max(
            64, int(round((params / (12.0 * max(args.layers, 1))) ** 0.5 / 64.0) * 64)
        )
        p = plan_pipeline(
            nodes,
            params,
            args.layers,
            d_model,
            args.seq_len,
            args.microbatch or 1,
            mode=args.mode,
            rounds=args.microbatches,
            target_tokens=args.tokens * 1e9,
        )
        print(BAR)
        print(f"  FLEET: {len(nodes)} nodes, {sum(n.vram_gb for n in nodes):,.0f} GB pooled")
        print(render_pipeline(p))
        if args.json:
            print(
                json.dumps(
                    {
                        "feasible": p.feasible,
                        "stages": len(p.stages),
                        "bubble": p.bubble,
                        "round_s": p.round_s,
                        "expected_tps": p.expected_tps,
                        "comm_share": p.comm_share,
                        "eta_hours": p.eta_hours,
                    },
                    indent=2,
                )
            )
        return 0

    job = JobSpec(
        model=args.model,
        params=args.params * 1e9,
        target_tokens=args.tokens * 1e9,
        compression=args.compression,
        train_mode=args.mode,
        sync_every=args.sync_every,
        seq_len=args.seq_len,
        microbatch=args.microbatch,
    )
    p = plan(job, nodes, max_replicas=args.max_replicas)
    print(BAR)
    print(f"  FLEET: {len(nodes)} nodes, {sum(n.vram_gb for n in nodes):,.0f} GB pooled")
    print(render(p, job, nodes))
    if args.json:
        print(
            json.dumps(
                {
                    "replicas": p.replica_count,
                    "sync_every": p.sync_every,
                    "expected_tps": p.expected_tps,
                    "round_seconds": p.round_seconds,
                    "rounds": p.rounds,
                    "eta_hours": p.eta_hours,
                    "bottleneck": p.bottleneck,
                    "excluded": len(p.excluded),
                },
                indent=2,
            )
        )
    return 0


# --- run
def _prepare_tokens(args) -> tuple[str, int]:
    """Tokenise the corpus once, in the launcher, and hand workers a file path."""
    from pathlib import Path as _P

    from . import data as D

    text = D.load_text(args.data)
    if args.model:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model)
    else:
        tok = D.train_tokenizer(text, args.vocab or 512)
    ids = D.tokenize_with(text, tok)
    work = _P(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    path = work / "tokens"
    digest = D.save_tokens(ids, path)
    print(
        f"  corpus      {args.data}  ->  {ids.numel():,} tokens  "
        f"vocab {tok.vocab_size}  sha {digest}"
    )
    return str(path), int(tok.vocab_size)


def _initial_state(args, tokens_path: str | None, vocab: int):
    """Build the trainable state once, then free the model.

    The coordinator never holds a model — only the adapter tensors — so this
    build is transient on purpose.
    """
    import gc

    from . import data as D
    from .backends import build as build_backend

    if args.backend == "toy":
        be = build_backend("toy", shard_index=0, shard_count=1, microbatch=args.microbatch)
    else:
        toks, _ = D.load_tokens(tokens_path)
        be = build_backend(
            "hf",
            model_name=args.model or None,
            tokens=toks,
            shard_index=0,
            shard_count=1,
            seq_len=args.seq_len,
            microbatch=args.microbatch,
            lora_r=args.lora_r,
            local_vocab=vocab if not args.model else 0,
            dtype=args.dtype,
        )
    state = be.initial_state()
    info = be.describe()
    del be
    gc.collect()
    return state, info


async def _churn(coord, procs, at_round: int) -> None:
    while len(coord.history) < at_round:
        await asyncio.sleep(0.02)
    victim = procs[0]
    if victim.poll() is None:
        victim.terminate()
        print(f"\n  [churn] killed w0 after round {len(coord.history)}\n", flush=True)


async def _run_async(args) -> dict:
    from .coordinator import Coordinator

    tokens_path, vocab = (None, 0)
    if args.backend == "hf":
        tokens_path, vocab = _prepare_tokens(args)

    initial, info = _initial_state(args, tokens_path, vocab)
    coord = Coordinator(
        initial,
        port=args.port,
        rounds=args.rounds,
        H=args.H,
        compression=args.compression,
        timeout=args.timeout,
        verbose=not args.quiet,
        direction_gate=args.direction_gate,
        lr=args.outer_lr,
        beta=args.outer_beta,
    )
    port = await coord.start()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root, OMP_NUM_THREADS="1")

    if not args.quiet:
        print(BAR)
        print(
            f"  {args.workers} workers   H={args.H}   rounds={args.rounds}   "
            f"backend={info['backend']}   compression={args.compression}"
        )
        if info["backend"] == "hf":
            print(
                f"  model       {info['model']}  ({info['params']:,} params, "
                f"{info['adapter_params']:,} adapter = "
                f"{100 * info['adapter_share']:.2f}% trainable)"
            )
            print("  NOTE        adapters only are synchronised; base weights stay local")
        if args.byzantine:
            print(f"  attack: {args.byzantine} worker(s) sending '{args.byzantine_kind}'")
        if args.churn_after:
            print(f"  churn: kill w0 after round {args.churn_after}")
        print(BAR)

    procs = []
    for i in range(args.workers):
        byz = args.byzantine_kind if i < args.byzantine else ""
        cmd = [
            sys.executable,
            "-m",
            "mesh.worker",
            "--port",
            str(port),
            "--worker-id",
            f"w{i}",
            "--shard-index",
            str(i),
            "--shard-count",
            str(args.workers),
            "--backend",
            args.backend,
            "--lr",
            str(args.lr),
            "--microbatch",
            str(args.microbatch),
            "--seq-len",
            str(args.seq_len),
            "--lora-r",
            str(args.lora_r),
            "--byzantine",
            byz,
        ]
        if args.backend == "hf":
            cmd += ["--tokens", str(tokens_path), "--vocab", str(vocab), "--dtype", args.dtype]
            if args.model:
                cmd += ["--model", args.model]
        procs.append(
            subprocess.Popen(
                cmd,
                env=env,
                cwd=root,
                stdout=None if not args.quiet else subprocess.DEVNULL,
                stderr=None if not args.quiet else subprocess.DEVNULL,
            )
        )

    try:
        await coord.wait_for_workers(args.workers)
        task = (
            asyncio.create_task(_churn(coord, procs, args.churn_after))
            if args.churn_after
            else None
        )
        result = await coord.run()
        if task:
            task.cancel()
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except Exception:
                p.kill()
    result["info"] = info
    return result


async def _run_pipeline_async(args) -> dict:
    from .net import resolve
    from .pipeline import PipelineCoordinator

    stages = args.stages
    local_stages = stages if args.local_stages is None else max(0, min(args.local_stages, stages))
    coord = PipelineCoordinator(
        stages=stages,
        rounds=args.rounds,
        microbatches=args.microbatches,
        n_layers=args.layers,
        vocab=args.vocab,
        seq_len=args.seq_len,
        microbatch=args.microbatch,
        lr=args.lr,
        corpus=args.corpus,
        data=args.data,
        host=args.bind,
        port=args.port,
        timeout=args.timeout,
        verbose=not args.quiet,
    )
    port = await coord.start()

    coord_addr = resolve(args.bind, args.advertise)
    local_coord_host = "127.0.0.1" if args.bind in ("0.0.0.0", "::", "") else args.bind
    stage_bind = "127.0.0.1" if (local_stages == stages and args.bind == "0.0.0.0") else args.bind

    if not args.quiet:
        print(BAR)
        print(
            f"  pipeline  stages={stages} (local={local_stages})  layers={args.layers}  "
            f"microbatches={args.microbatches}  rounds={args.rounds}  corpus={args.corpus}"
        )
        print(BAR)

    for i in range(local_stages, stages):
        print(
            f"  remote stage {i}:  mesh stage --coordinator {coord_addr}:{port} --stage {i}",
            flush=True,
        )

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root, OMP_NUM_THREADS="1")
    procs = []
    for i in range(local_stages):
        cmd = [
            sys.executable,
            "-m",
            "mesh.cli",
            "stage",
            "--coordinator",
            f"{local_coord_host}:{port}",
            "--stage",
            str(i),
            "--bind",
            stage_bind,
            "--data",
            args.data,
        ]
        if args.advertise:
            cmd += ["--advertise", args.advertise]
        procs.append(
            subprocess.Popen(
                cmd,
                env=env,
                cwd=root,
                stdout=None if not args.quiet else subprocess.DEVNULL,
                stderr=None if not args.quiet else subprocess.DEVNULL,
            )
        )

    try:
        await coord.wait_for_stages(timeout=args.timeout)
        return await coord.run()
    finally:
        if coord.server:
            coord.server.close()
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except Exception:
                p.kill()


def cmd_run(args) -> int:
    if getattr(args, "pipeline", False):
        result = asyncio.run(_run_pipeline_async(args))
        print(BAR)
        print(f"  loss        {result['loss_start']:.4f}  ->  {result['loss_end']:.4f}")
        print(f"  rounds      {result['rounds']}   wall {result['wall_s']:.1f}s")
        print(BAR)
        return 0

    result = asyncio.run(_run_async(args))
    print(BAR)
    print(f"  eval loss   {result['loss_start']:.4f}  ->  {result['loss_end']:.4f}")
    print(
        f"  rounds      {result['rounds']}   wall {result['wall_s']:.1f}s   "
        f"state on wire {result['state_bytes'] / 1024:.0f} KB"
    )
    if result["dropped"]:
        print(f"  dropped mid-run: {', '.join(result['dropped'])}")
    print(f"  updates rejected by verifier: {result['rejected']}")
    print(BAR)
    return 0


def cmd_stage(args) -> int:
    from .pipeline import run_stage

    return run_stage(args)


def cmd_ip(args) -> int:
    from .net import lan_ip

    print(lan_ip())
    return 0


def cmd_bench(args) -> int:
    from .bench import run_cli

    return run_cli(args)


# --- serve / agent
def cmd_serve(args) -> int:
    from .server import serve

    serve(
        db=args.db,
        host=args.host,
        port=args.port,
        token=args.token,
        dashboard=args.dashboard or None,
        verbose=args.verbose,
    )
    return 0


def cmd_agent(args) -> int:
    from . import agent

    return agent.run(args)


# What `mesh scan` reports against. Sizes are parameter counts in billions;
# they are a menu of common open models, not a claim that each one was tested.
MODEL_CATALOGUE = [
    ("Qwen2.5-0.5B", 0.5),
    ("Llama-3.2-1B", 1.2),
    ("TinyLlama-1.1B", 1.1),
    ("Qwen2.5-3B", 3.0),
    ("Llama-3.2-3B", 3.2),
    ("Phi-3-mini", 3.8),
    ("Mistral-7B", 7.2),
    ("Llama-3.1-8B", 8.0),
    ("Qwen2.5-14B", 14.7),
    ("Qwen2.5-32B", 32.5),
    ("Llama-3.3-70B", 70.6),
]


def _bar(ok, width=0):
    return "yes" if ok else "—"


def cmd_scan(args) -> int:
    """What can this machine (or this fleet) actually train?"""
    from .planner import max_params_on

    if args.fleet:
        nodes = synthetic_fleet(args.fleet, seed=args.seed)
        title = f"Simulated fleet · {len(nodes)} nodes"
    elif args.file:
        nodes = load_fleet(args.file)
        title = f"Fleet from {args.file} · {len(nodes)} nodes"
    else:
        nodes = [probe_local("this-machine")]
        title = "This machine"

    print()
    print("  " + title)
    print("  " + "-" * 62)
    for n in nodes[:1] if len(nodes) == 1 else []:
        print(
            f"  {n.kind.upper()}  {n.vram_gb:.1f} GB VRAM  ·  "
            f"{n.tflops_bf16:.0f} TFLOPS  ·  {n.uplink_mbps:.0f} Mbps up"
        )
        print(f"  host: {n.host}")
    if len(nodes) > 1:
        vram = sorted({n.vram_gb for n in nodes if n.vram_gb})
        print("  tiers: " + "  ".join(f"{int(v)}GB" for v in vram))
        print(f"  pooled VRAM: {sum(n.vram_gb for n in nodes):,.0f} GB")

    full_max = max(max_params_on(n, JobSpec(train_mode="full")) for n in nodes)
    lora_max = max(max_params_on(n, JobSpec(train_mode="lora")) for n in nodes)

    if full_max <= 0:
        print()
        print("  No GPU detected on this machine, so there is no VRAM budget to")
        print("  plan against. mesh sizes models by device memory, not system RAM.")
        print("  Try a simulated fleet instead:   mesh scan --fleet 100")
        print()
        return 0

    print()
    print(f"  Full fine-tune       up to {full_max / 1e9:5.2f}B params per node")
    print(f"  QLoRA fine-tune      up to {lora_max / 1e9:5.2f}B params per node")
    print()
    print(f"  {'model':<20}{'params':>8}{'full':>8}{'QLoRA':>8}{'nodes that fit':>16}")
    print("  " + "-" * 60)
    for name, params in MODEL_CATALOGUE:
        p = params * 1e9
        n_full = sum(1 for n in nodes if max_params_on(n, JobSpec(train_mode="full")) >= p)
        n_lora = sum(1 for n in nodes if max_params_on(n, JobSpec(train_mode="lora")) >= p)
        if n_lora == 0:
            continue
        print(
            f"  {name:<20}{params:>7.1f}B{_bar(n_full):>8}{_bar(n_lora):>8}"
            f"{n_lora:>10} / {len(nodes):<4}"
        )

    best_full = max(
        (m for m in MODEL_CATALOGUE if m[1] * 1e9 <= full_max), default=None, key=lambda m: m[1]
    )
    best_lora = max(
        (m for m in MODEL_CATALOGUE if m[1] * 1e9 <= lora_max), default=None, key=lambda m: m[1]
    )
    print()
    if best_full:
        print(f"  Largest full fine-tune that fits:  {best_full[0]}")
    else:
        print("  Largest full fine-tune that fits:  none — use QLoRA or a smaller model")
    if best_lora:
        print(f"  Largest QLoRA fine-tune that fits: {best_lora[0]}")
    print()
    print("  Next:  mesh plan --params <B> --mode full|lora    (throughput + ETA)")
    print("         mesh up                                  (dashboard)")
    print()
    return 0


# -- up
def cmd_up(args) -> int:
    """One command: coordinator + dashboard, optionally seeded with a demo fleet."""
    import threading, webbrowser
    from http.server import ThreadingHTTPServer
    from .registry import Registry
    from .server import make_handler

    if not args.token and args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"  WARNING: binding {args.host} with no --token. Anyone who can\n"
            f"           reach this port can register a node and post telemetry.\n"
            f"           Set --token or MESH_TOKEN.\n",
            file=sys.stderr,
        )

    reg = Registry(args.db)
    handler = make_handler(
        reg, args.token, Path(args.dashboard) if args.dashboard else DASHBOARD_PATH
    )
    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    url = f"http://localhost:{port}/"
    print()
    print("  mesh is running")
    print(f"  dashboard   {url}")
    print(f"  api         {url}api/v1/stats")
    print(f"  registry    {args.db}  ({reg.count()} nodes)")
    print()
    print(f"  install a real machine with:  mesh agent --server http://<this-host>:{port}")
    print("  Ctrl-C to stop")
    print()
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("  stopped")
        httpd.shutdown()
    return 0


# main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mesh", description="mesh prototype")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("census", help="probe a machine or generate a fleet")
    c.add_argument("--fleet", type=int, default=0)
    c.add_argument("--file", default="")
    c.add_argument("--out", default="")
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--show", type=int, default=12)
    c.set_defaults(func=cmd_census)

    p = sub.add_parser("plan", help="capacity plan for a job on a fleet")
    p.add_argument("--file", default="")
    p.add_argument("--fleet", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--model", default="demo")
    p.add_argument("--params", type=float, default=0.5, help="billions")
    p.add_argument("--tokens", type=float, default=20.0, help="billions")
    p.add_argument("--mode", default="full", choices=["full", "lora"])
    p.add_argument("--compression", default="int8", choices=["none", "int8", "topk"])
    p.add_argument("--sync-every", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--microbatch", type=int, default=0)
    p.add_argument("--microbatches", type=int, default=8)
    p.add_argument("--max-replicas", type=int, default=0)
    p.add_argument("--pipeline", action="store_true")
    p.add_argument("--layers", type=int, default=24)
    p.add_argument("--d-model", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_plan)

    r = sub.add_parser("run", help="run a real distributed training round-trip")
    r.add_argument("--workers", type=int, default=4)
    # No --token here on purpose: the coordinator socket does not authenticate
    # workers. Adding a flag that looks like it does would be worse than none.
    r.add_argument("--rounds", type=int, default=20)
    r.add_argument("--H", type=int, default=12, help="inner steps per round")
    r.add_argument("--microbatch", type=int, default=4)
    r.add_argument("--microbatches", type=int, default=2)
    r.add_argument("--compression", default="int8", choices=["none", "int8"])
    r.add_argument("--lr", type=float, default=1e-3, help="inner AdamW lr")
    r.add_argument("--backend", default="toy", choices=["toy", "hf"])
    r.add_argument("--model", default="", help="HF model id; omit to build a local test model")
    r.add_argument("--data", default="sample", help="sample | path.txt | hf:<dataset>")
    r.add_argument("--vocab", type=int, default=512)
    r.add_argument("--seq-len", type=int, default=128)
    r.add_argument("--lora-r", type=int, default=8)
    r.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    r.add_argument("--workdir", default=".mesh-work")
    r.add_argument("--outer-lr", type=float, default=1.0, help="DiLoCo outer step size")
    r.add_argument("--outer-beta", type=float, default=0.9, help="outer Nesterov momentum")
    r.add_argument(
        "--direction-gate",
        action="store_true",
        help="enable the consensus-direction gate (rejects honest nodes on sharded data)",
    )
    r.add_argument("--port", type=int, default=0)
    r.add_argument("--timeout", type=float, default=30.0)
    r.add_argument("--byzantine", type=int, default=0)
    r.add_argument("--byzantine-kind", default="noise", choices=["noise", "subtle"])
    r.add_argument("--churn-after", type=int, default=0)
    r.add_argument("--quiet", action="store_true")
    r.add_argument("--pipeline", action="store_true")
    r.add_argument("--stages", type=int, default=2)
    r.add_argument("--local-stages", type=int, default=None)
    r.add_argument("--layers", type=int, default=4)
    r.add_argument("--bind", default="0.0.0.0")
    r.add_argument("--advertise", default=None)
    r.add_argument("--corpus", default="text", choices=["text", "synthetic"])
    r.set_defaults(func=cmd_run)

    st = sub.add_parser("stage", help="run a single pipeline stage")
    st.add_argument("--coordinator", default="", help="host:port of pipeline coordinator")
    st.add_argument("--host", default="127.0.0.1")
    st.add_argument("--port", type=int, default=0)
    st.add_argument("--stage", type=int, required=True)
    st.add_argument("--bind", default="0.0.0.0")
    st.add_argument("--advertise", default=None)
    st.add_argument("--data", default="sample")
    st.set_defaults(func=cmd_stage)

    ip_p = sub.add_parser("ip", help="print this machine's LAN IP address")
    ip_p.set_defaults(func=cmd_ip)

    b = sub.add_parser("bench", help="measure real GPU (or CPU) training throughput and MFU")
    b.add_argument("--params", type=float, default=0, help="parameter budget override")
    b.add_argument("--seq-len", type=int, default=0)
    b.add_argument("--batch", type=int, default=0)
    b.add_argument("--steps", type=int, default=0, help="timed steps (0 = 60s sustained on GPU)")
    b.add_argument("--duration", type=float, default=60.0, help="minimum seconds when --steps 0")
    b.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    b.add_argument("--sweep", action="store_true", help="sweep precisions and batch sizes")
    b.add_argument("--json", default="", help="write JSON results to path")
    b.add_argument("--csv", default="", help="append CSV row(s) to path")
    b.add_argument("--report", default="", help="POST result to coordinator URL")
    b.add_argument("--token", default="", help="X-Mesh-Token for --report")
    b.set_defaults(func=cmd_bench)

    s = sub.add_parser("serve", help="run the coordinator API + dashboard")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--db", default="mesh_fleet.db")
    s.add_argument("--token", default="")
    s.add_argument("--dashboard", default="")
    s.add_argument("--verbose", action="store_true")
    s.set_defaults(func=cmd_serve)

    a = sub.add_parser("agent", help="install this machine into the fleet")
    a.add_argument("--server", default="http://localhost:8080")
    a.add_argument("--token", default="")
    a.add_argument("--interval", type=float, default=30.0)
    a.add_argument("--location", default="off", help="off | auto | City")
    a.add_argument("--consent-location", action="store_true")
    a.set_defaults(func=cmd_agent)

    sc = sub.add_parser("scan", help="what can this machine or fleet actually train?")
    sc.add_argument("--fleet", type=int, default=0)
    sc.add_argument("--file", default="")
    sc.add_argument("--seed", type=int, default=7)
    sc.set_defaults(func=cmd_scan)

    u = sub.add_parser("up", help="start the coordinator and dashboard in one command")
    u.add_argument("--host", default="127.0.0.1")
    u.add_argument("--port", type=int, default=8080)
    u.add_argument("--db", default="mesh_fleet.db")
    u.add_argument("--token", default="")
    u.add_argument("--dashboard", default="")
    u.add_argument("--no-browser", action="store_true")
    u.set_defaults(func=cmd_up)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

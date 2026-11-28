"""End-to-end multi-process pipeline-parallel training tests."""

import asyncio
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from mesh.cli import main
from mesh.pipeline import PipelineCoordinator


async def _run_two_stages(n: int, layers: int, rounds: int, mb: int) -> dict:
    coord = PipelineCoordinator(
        n,
        rounds,
        mb,
        n_layers=layers,
        vocab=256,
        seq_len=64,
        lr=1e-3,
        host="127.0.0.1",
        verbose=False,
    )
    port = await coord.start()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root, OMP_NUM_THREADS="1")

    procs = []
    for i in range(n):
        cmd = [
            sys.executable,
            "-m",
            "mesh.cli",
            "stage",
            "--coordinator",
            f"127.0.0.1:{port}",
            "--stage",
            str(i),
            "--bind",
            "127.0.0.1",
        ]
        procs.append(
            subprocess.Popen(
                cmd,
                env=env,
                cwd=root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        )

    try:
        await coord.wait_for_stages(timeout=60.0)
        return await coord.run()
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except Exception:
                p.kill()


@pytest.mark.slow
def test_two_stages_train_on_real_text():
    """One model, split across two processes, loss falls.

    This is the only test that proves gradients actually flow backwards
    through a network boundary. Everything else tests arithmetic.
    """
    n, layers, rounds, mb = 2, 4, 40, 2
    result = asyncio.run(_run_two_stages(n, layers, rounds, mb))
    first, last = result["history"][0]["loss"], result["history"][-1]["loss"]
    assert last < first - 0.05, f"loss did not fall: {first} -> {last}"
    assert not torch.isnan(torch.tensor(last))


@pytest.mark.slow
def test_pipeline_runs_on_one_machine_too():
    """--local-stages N must still work: it is the CI path."""
    rc = main(
        [
            "run",
            "--pipeline",
            "--stages",
            "2",
            "--local-stages",
            "2",
            "--rounds",
            "8",
            "--microbatches",
            "2",
            "--layers",
            "4",
            "--vocab",
            "256",
            "--seq-len",
            "64",
            "--lr",
            "1e-3",
            "--bind",
            "127.0.0.1",
            "--quiet",
        ]
    )
    assert rc == 0


@pytest.mark.slow
def test_split_run_prints_the_remote_command(capsys):
    """--local-stages 1 must print a paste-ready `mesh stage ...` line
    containing the coordinator's reachable address and port."""
    with pytest.raises(TimeoutError):
        main(
            [
                "run",
                "--pipeline",
                "--stages",
                "2",
                "--local-stages",
                "1",
                "--rounds",
                "2",
                "--microbatches",
                "1",
                "--layers",
                "4",
                "--vocab",
                "256",
                "--bind",
                "127.0.0.1",
                "--timeout",
                "0.6",
            ]
        )
    out = capsys.readouterr().out
    assert "mesh stage" in out
    assert "--coordinator 127.0.0.1:" in out
    assert "--stage 1" in out

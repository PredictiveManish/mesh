"""Unit and CLI tests for `mesh bench` and `mesh.gpuspec`."""

import csv
import json
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from mesh.bench import (
    CSV_COLUMNS,
    BenchResult,
    append_csv,
    compute_mfu,
    estimate_flops,
    report_results,
    run_single_bench,
)
from mesh.cli import main
from mesh.gpuspec import PEAK_BF16_TFLOPS, PEAK_FP16_TFLOPS, PEAK_FP32_TFLOPS, peak_tflops
from mesh.registry import Registry
from mesh.server import make_handler


def test_flops_arithmetic():
    """6N x tokens. A wrong constant here makes every MFU number meaningless."""
    assert estimate_flops(params=1e9, tokens=1000) == 6e12


def test_unknown_gpu_reports_null_mfu_not_a_guess():
    """An unknown card must produce achieved TFLOPS and mfu=None.
    Inventing a peak number is how a benchmark table becomes worthless."""
    assert peak_tflops("Some Unreleased Card 9000") is None
    assert compute_mfu(achieved_tflops=24.0, peak_tflops=None) is None


def test_mfu_is_ratio_of_achieved_to_peak():
    assert abs(compute_mfu(achieved_tflops=24.0, peak_tflops=60.0) - 0.4) < 1e-9


def test_known_gpu_lookup_matches_substrings():
    assert peak_tflops("NVIDIA GeForce RTX 4090", "bf16") == PEAK_BF16_TFLOPS["RTX 4090"]
    assert peak_tflops("NVIDIA GeForce RTX 4060 Laptop GPU", "bf16") == PEAK_BF16_TFLOPS["RTX 4060"]
    assert peak_tflops("NVIDIA GeForce GTX 1650", "fp16") == PEAK_FP16_TFLOPS["GTX 1650"]
    assert peak_tflops("NVIDIA GeForce GTX 1650", "fp32") == PEAK_FP32_TFLOPS["GTX 1650"]
    # Turing GTX 16xx has no native BF16 hardware.
    assert peak_tflops("NVIDIA GeForce GTX 1650", "bf16") is None
    # A10G must not match A10 or A100.
    assert peak_tflops("NVIDIA A10G", "bf16") == PEAK_BF16_TFLOPS["A10G"]


def test_csv_row_has_every_documented_column(tmp_path):
    """The CSV is the deliverable; a missing column breaks every merge."""
    expected = [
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
    assert CSV_COLUMNS == expected

    res = BenchResult(
        timestamp="2026-11-29T00:00:00Z",
        gpu_name="Test GPU",
        vram_gb=8.0,
        params=1_000_000,
        seq_len=128,
        batch=2,
        precision="bf16",
        steps=10,
        achieved_tflops=12.0,
        peak_tflops=30.0,
        mfu=0.4,
        mfu_first=0.41,
        mfu_sustained=0.39,
        throttles=False,
        torch_version="2.0",
        cuda_version="12.0",
        hostname="host",
    )
    csv_path = tmp_path / "mfu.csv"
    append_csv(csv_path, [res])
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert list(rows[0].keys()) == expected


def test_committed_csv_header_matches_schema():
    csv_path = Path(__file__).resolve().parent.parent / "data" / "mfu-results.csv"
    if not csv_path.exists():
        pytest.skip("data/mfu-results.csv is not present (gitignored)")
    header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header == CSV_COLUMNS


def test_bench_runs_on_cpu_and_says_so(capsys, monkeypatch, tmp_path):
    """On a machine with no CUDA the command must still complete, and must
    label the result as CPU rather than pretending it is GPU data."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out_json = tmp_path / "cpu.json"
    rc = main(["bench", "--steps", "3", "--params", "200000", "--json", str(out_json)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "No CUDA device found" in out
    assert "NOT GPU data" in out

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data) == 1
    assert data[0]["is_gpu"] is False
    assert data[0]["peak_tflops"] is None
    assert data[0]["mfu"] is None
    assert data[0]["achieved_tflops"] > 0


def test_report_posts_to_fleet_api(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    reg = Registry(tmp_path / "fleet.db")
    handler = make_handler(reg, "secret-token", Path("/nonexistent"))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    time.sleep(0.05)
    try:
        res = run_single_bench(params_override=200_000, seq_len=32, batch=1, steps=2)
        resp = report_results(f"http://127.0.0.1:{port}", "secret-token", [res])
        assert resp["ok"] is True
        assert reg.count() == 1
        row = reg.recent(1)[0]
        assert row["tflops_measured"] == pytest.approx(res.achieved_tflops)
    finally:
        httpd.shutdown()

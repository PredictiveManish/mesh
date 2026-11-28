"""Unit tests for pipeline layer assignment and GPipe cost model."""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from mesh.census import load_fleet
from mesh.pipeline import StageModel, assign_layers, plan_pipeline, render_pipeline
from mesh.types import NodeProfile


def fleet(vrams: list[float], tflops: float = 60.0, uplink: float = 1000.0) -> list[NodeProfile]:
    return [
        NodeProfile(
            node_id=f"n{i}",
            vram_gb=float(v),
            tflops_bf16=tflops,
            uplink_mbps=uplink,
            downlink_mbps=uplink,
            kind="gpu",
        )
        for i, v in enumerate(vrams)
    ]


def test_round_time_counts_the_bubble():
    """GPipe is (K + S - 1) steps, not K. Getting this wrong made every
    published number 8x optimistic."""
    p = plan_pipeline(fleet([8, 8]), 0.5e9, 24, 1280, 128, 2, 1000.0, mode="full", rounds=8)
    steps = p.round_s / (p.compute_s + p.comm_s)
    assert abs(steps - (8 + 2 - 1)) < 0.01  # 9, not 8 and not 1


def test_more_microbatches_reduces_the_bubble():
    a = plan_pipeline(fleet([8, 8]), 0.5e9, 24, 1280, 128, 2, 1000.0, rounds=4)
    b = plan_pipeline(fleet([8, 8]), 0.5e9, 24, 1280, 128, 2, 1000.0, rounds=32)
    assert b.bubble < a.bubble


def test_all_layers_are_placed_or_the_plan_is_infeasible():
    """A partial placement used to report feasible=True with empty stages."""
    p = plan_pipeline(fleet([4, 4]), 7e9, 32, 4096, 2048, 1, 1000.0, mode="full")
    assert not p.feasible


def test_faster_cards_get_more_layers():
    slow = NodeProfile(node_id="a", vram_gb=16, tflops_bf16=10.0, uplink_mbps=500.0, kind="gpu")
    fast = NodeProfile(node_id="b", vram_gb=16, tflops_bf16=60.0, uplink_mbps=500.0, kind="gpu")
    r = assign_layers(32, [slow, fast], total_params=7e9, bpp=1.2)
    assert (r[1][1] - r[1][0]) > (r[0][1] - r[0][0])


def test_comm_share_grows_as_the_link_slows():
    fast = plan_pipeline(fleet([8, 8]), 0.5e9, 24, 1280, 128, 2, 1000.0)
    slow = plan_pipeline(fleet([8, 8]), 0.5e9, 24, 1280, 128, 2, 20.0)
    assert slow.comm_share > fast.comm_share


def test_assign_layers_respects_vram_hard_cap():
    small = NodeProfile(node_id="small", vram_gb=4.0, tflops_bf16=100.0, kind="gpu")
    big = NodeProfile(node_id="big", vram_gb=24.0, tflops_bf16=50.0, kind="gpu")
    r = assign_layers(4, [small, big], total_params=1e9, bpp=16.0)
    # 1B * 16 / 4 = 4 GB/layer; 4 GB * 0.80 = 3.2 GB -> small holds 0 layers.
    # 24 GB * 0.80 = 19.2 GB >= 16 GB -> big holds all 4 layers.
    assert r[0] == (0, 0)
    assert r[1] == (0, 4)


def test_assign_layers_ranges_are_contiguous_and_complete():
    nodes = fleet([8, 8, 8])
    r = assign_layers(12, nodes, total_params=0.5e9, bpp=16.0)
    assert r[0][0] == 0
    assert r[-1][1] == 12
    for (lo0, hi0), (lo1, hi1) in zip(r, r[1:]):
        assert hi0 == lo1
        assert lo0 <= hi0 and lo1 <= hi1


def test_single_stage_has_zero_comm_and_unit_bubble():
    p = plan_pipeline(fleet([16]), 0.5e9, 24, 1280, 128, 2, 100.0, mode="full", rounds=8)
    assert p.feasible
    assert p.comm_s == 0.0
    assert p.comm_share == 0.0
    assert p.bubble == 1.0


def test_club_fleet_fits_7b_lora_but_not_full():
    club = Path(__file__).resolve().parent.parent / "examples" / "club-fleet.json"
    nodes = load_fleet(str(club))
    full_plan = plan_pipeline(nodes, 7e9, 32, 4096, 1024, 1, mode="full", rounds=8)
    lora_plan = plan_pipeline(nodes, 7e9, 32, 4096, 1024, 1, mode="lora", rounds=8)
    assert not full_plan.feasible
    assert lora_plan.feasible
    assert sum(s.hi - s.lo for s in lora_plan.stages) == 32


def test_render_pipeline_reports_infeasible_clearly():
    p = plan_pipeline(fleet([4, 4]), 7e9, 32, 4096, 2048, 1, 1000.0, mode="full")
    txt = render_pipeline(p)
    assert "INFEASIBLE" in txt


def test_stage_model_holds_only_its_own_layers():
    s0 = StageModel(0, 2, 4, vocab=128, seq_len=32, d_model=32, heads=2)
    s1 = StageModel(2, 4, 4, vocab=128, seq_len=32, d_model=32, heads=2)
    full = StageModel(0, 4, 4, vocab=128, seq_len=32, d_model=32, heads=2)

    assert s0.is_first and not s0.is_last
    assert not s1.is_first and s1.is_last
    assert len(s0.layers) == 2 and len(s1.layers) == 2

    p0 = sum(p.numel() for p in s0.parameters())
    p1 = sum(p.numel() for p in s1.parameters())
    pf = sum(p.numel() for p in full.parameters())
    assert p0 < pf and p1 < pf
    assert p0 + p1 == pf

    x = torch.randint(0, 128, (2, 16))
    h = s0(x)
    assert h.shape == (2, 16, 32)
    logits = s1(h)
    assert logits.shape == (2, 16, 128)

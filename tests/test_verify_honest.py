"""Regression: honest workers on different data must not be rejected.

Found while running the real 2- and 4-worker loops: with the consensus-
direction gate enabled, honest workers on non-IID shards sit at cosine ~0
against each other and were rejected every round. The gate is therefore off
by default. These tests pin that behaviour.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from mesh.verify import RobustAggregator


def _orthogonal_pair(scale=1.0):
    a = {"w": torch.zeros(64)}
    b = {"w": torch.zeros(64)}
    a["w"][0] = scale
    b["w"][1] = scale
    return a, b


def test_default_aggregator_accepts_honest_non_iid_workers():
    a, b = _orthogonal_pair()
    _, verdicts = RobustAggregator().aggregate({"w0": a, "w1": b})
    assert all(v.accepted for v in verdicts), [v.reason for v in verdicts]


def test_direction_gate_off_by_default():
    assert RobustAggregator().direction_gate is False


def test_norm_gate_still_rejects_a_huge_update():
    a, b = _orthogonal_pair()
    evil = {"w": torch.zeros(64)}
    evil["w"][2] = 50.0
    _, verdicts = RobustAggregator().aggregate({"w0": a, "w1": b, "evil": evil})
    by_id = {v.node_id: v for v in verdicts}
    assert by_id["evil"].accepted is False
    assert "norm" in by_id["evil"].reason


def test_direction_gate_opt_in_still_catches_a_random_direction():
    torch.manual_seed(0)
    honest = {"w": torch.ones(256)}
    noisy = {"w": torch.randn(256) * 0.01}
    agg = RobustAggregator(direction_gate=True, min_peers_for_direction=2)
    _, verdicts = agg.aggregate(
        {
            "a": honest,
            "b": {k: v * 1.01 for k, v in honest.items()},
            "c": {k: v * 0.99 for k, v in honest.items()},
            "evil": noisy,
        }
    )
    by_id = {v.node_id: v for v in verdicts}
    assert by_id["evil"].accepted is False

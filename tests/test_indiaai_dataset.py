"""The IndiaAI dataset must stay internally consistent.

The numbers in docs/INDIA-AI-FLEET.md are only as good as this file. If a
transcription edit breaks the arithmetic, this fails before the doc does.
"""
import json
import sys, os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA = Path(__file__).resolve().parent.parent / "data" / "indiaai-empanelled-gpus.json"


def load():
    return json.loads(DATA.read_text())


def test_every_bidder_row_sums_to_its_total():
    d = load()
    for b in d["bidders"]:
        assert sum(b["counts"].values()) == b["total"], b["name"]


def test_column_totals_match_the_pdf_grand_total():
    d = load()
    assert sum(d["totals"].values()) == d["grand_total"] == 44_077


def test_totals_are_consistent_with_bidders():
    d = load()
    for cat in d["totals"]:
        assert d["totals"][cat] == sum(b["counts"].get(cat, 0) for b in d["bidders"])


def test_every_category_has_a_vram_entry():
    d = load()
    assert set(d["totals"]) == set(d["vram_gb"])


def test_provenance_is_recorded():
    d = load()
    assert d["source"]["url"].endswith(".pdf")
    assert "not" in d["provenance"]["vram_gb"].lower() or "NOT" in d["provenance"]["vram_gb"]

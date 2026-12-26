"""Every CLI subcommand must actually run, not just parse.

`MODEL_CATALOGUE` was deleted by a cleanup patch and `mesh scan` raised
NameError only when executed. `--help` never touches the function body, so a
parser test would not have caught it either.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from mesh.cli import main


@pytest.mark.parametrize(
    "argv",
    [
        ["scan", "--fleet", "4"],
        ["plan", "--fleet", "4", "--params", "0.5", "--tokens", "0.1"],
        ["plan", "--pipeline", "--fleet", "4", "--params", "0.5", "--layers", "8"],
        ["census", "--fleet", "2"],
        ["ip"],
        ["bench", "--steps", "3", "--params", "1000000"],
        [
            "run",
            "--pipeline",
            "--stages",
            "2",
            "--rounds",
            "2",
            "--microbatches",
            "1",
            "--layers",
            "4",
            "--vocab",
            "256",
        ],
    ],
)
def test_command_runs(argv, capsys):
    assert main(argv) == 0
    assert capsys.readouterr().out.strip(), "command produced no output"

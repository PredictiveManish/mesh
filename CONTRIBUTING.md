# Contributing

Thanks for looking. This is a small project with one maintainer, so the fastest
way to get a change merged is to keep it narrow and show your working.

## The most useful thing you can do (no code)

Run `mesh scan` on your machine and open a **Hardware report** issue with the
output.

The planner's memory model is a handful of constants — 16 bytes per parameter
for full fine-tuning, 1.2 for QLoRA, 80% of VRAM usable. Real hardware either
confirms them or breaks them, and right now the project has been tested on very
few machines. A scan from an unusual card (a 12 GB 3060, a 24 GB 3090, an M3
Max, a workstation Quadro) is worth more than most pull requests.

If the planner told you a model would fit and it did not, that is a bug report
worth filing on its own.

## Setting up

```bash
git clone https://github.com/PredictiveManish/mesh
cd mesh
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest tests/ -q
```

No GPU is required for anything except the training runtime. The planner, the
census, the registry and the dashboard all run on CPU.

## What to work on

- [`ROADMAP.md`](ROADMAP.md) — the order things are planned in, and why.
- Issues labelled `good first issue` are scoped to be finishable in an evening.
- Anything that makes the planner's numbers match reality better is welcome
  without asking first.

If you are planning something larger than a bug fix, open an issue before you
write the code. It is much easier to agree on a design than to review 800 lines
that took a weekend.

## House rules

- **Keep the dependency list short.** Every dependency is a reason for someone
  not to install this. `torch` is already a hard one; the dashboard is stdlib
  plus the browser, and it should stay that way.
- **Measure, don't assert.** If you change a number, a default or an algorithm,
  show the before and after. A `mesh scan` output or a benchmark run is enough.
- **Say what does not work.** Comments and docs that admit a limitation are
  more valuable than ones that sound confident.
- **No CLA.** Contributions are accepted under the same Apache-2.0 licence as
  the project. Sign off your commits (`git commit -s`) to certify you wrote
  what you are contributing — that is the Developer Certificate of Origin, and
  it is all the paperwork there is.

## Style

- Python 3.10+, standard library first, type hints on public functions.
- Run `pytest tests/ -q` before opening a PR. CI runs the same suite on 3.10,
  3.11 and 3.12.
- Keep functions small enough to read on one screen.
- No formatter is enforced yet; match the file you are editing.

## Review

One maintainer, so expect a few days rather than a few hours. If a PR sits for
more than a week, comment on it — that is a nudge, not a nuisance.

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

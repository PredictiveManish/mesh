# Growing an open-source project

Notes on getting mesh adopted, kept honest. This replaces the earlier
go-to-market document, which assumed a paid product. That is not the plan.

---

## 1. Why open source is the right call here

Not idealism — arithmetic.

- The algorithms are already free. DiLoCo, SparseLoCo, DisTrO and PCCL are
  Apache-2.0 or MIT, published by better-funded teams. A licence fee on top of
  free research is not a business.
- The value is in **adoption**, not in copies. A planner that everyone runs
  before sizing a cluster is worth more as a standard than as a product.
- The moat, such as it is, is a maintainer who answers issues and a client
  people trust enough to install. Neither can be bought with a pricing page.

What open source gives you instead of revenue: credibility, contributors,
job offers, consulting, and the chance that this becomes the thing people cite
when they ask "what can my GPUs train?"

## 2. What actually gets a project used

In order of impact, based on how developers find tools:

1. **A result they cannot get elsewhere.** `mesh scan --fleet 100` printing
   "8 of 100 can hold a 7B" is that result. Lead with it everywhere.
2. **A one-line install.** `pipx install mesh-train`. If it is two lines,
   half the people stop.
3. **A README that shows output, not promises.** Already done — the scan table
   is the first thing after the fold.
4. **A maintainer who replies.** The single most underrated factor. A reply
   within 24 hours for the first year beats any feature.
5. **A reason to contribute.** For this project it is the hardware report: run
   `mesh scan`, paste the output. It costs the contributor 30 seconds and gives
   the project data it cannot get any other way.

## 3. Where to post, and what to say

**The post that works:** *"I scanned 100 consumer GPUs. Only 8 of them can run
a 7B model."*

Numbers in the title, a claim people will argue with, and the tool is how they
check it. Do not write "introducing mesh, a framework for distributed
training" — that title has been written a thousand times and nobody clicks.

| Where | Why | What to expect |
|---|---|---|
| r/LocalLLaMA | owns the exact hardware in question | the highest-signal audience; post here first |
| Hacker News (Show HN) | reach and permanence | one shot, so make the title a claim |
| X / LinkedIn | Indian dev community, recruiters | lower conversion, better for a job search |
| lobste.rs, r/MachineLearning | technical depth | small, but the right people |

Ask for one specific thing at the end of every post: *"run `mesh scan` and
paste the output"*. A post that asks for data gets comments; a post that asks
for nothing gets scrolled past.

## 4. Making contribution cheap

- Label five issues `good first issue` and keep them genuinely small.
- Keep the test suite under ten seconds so a contributor can iterate.
- Document the environment in `CONTRIBUTING.md`, including the CPU-only path —
  most people who want to help do not have a GPU.
- Reply to every first-time contributor, even to say no.

## 5. Sustainability without selling

Realistic options for an individual maintainer in India, roughly in order:

- **GitHub Sponsors / Open Collective.** Small, but real, and it signals the
  project is alive.
- **Grants.** NLnet NGI Zero, the Sloan Foundation, FOSS United and the
  Prototype Fund all fund infrastructure work, and "open tooling for
  heterogeneous GPU fleets" fits their remit better than most pitches.
- **Consulting around the project.** Not selling the software — selling the
  capacity audit to organisations that need the answer and would rather pay
  someone to produce it. This is compatible with Apache-2.0 and does not
  create a paid tier.
- **Employment.** A well-maintained infrastructure project with real users is
  the strongest portfolio item a new graduate can have. That is a legitimate
  outcome, not a consolation prize.

## 6. Governance

Benevolent dictator for now: one maintainer, decisions in issues, no voting
machinery. Change that when there are three regular contributors, not before —
premature governance is how small projects spend their energy on process
instead of code.

Three commitments worth making publicly and keeping:

- **No CLA.** Apache-2.0 in, Apache-2.0 out. Sign-off, not paperwork.
- **No relicensing.** No open-core pivot, no "source available" switch. People
  build on permissive licences precisely because they trust they will stay
  permissive.
- **No telemetry by default.** Location is opt-in and coarse; the project never
  phones home on its own.

## 7. Signals to watch

- Stars are noise. Watch instead: issues filed by strangers, `mesh scan`
  outputs pasted in them, and pull requests from people you have never met.
- Ten strangers running `mesh scan` and posting results is a better milestone
  than a thousand stars.
- If nobody posts a scan result after a launch, the problem is the framing, not
  the code. Change the title, not the algorithm.

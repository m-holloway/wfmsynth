# Contributing to wfmsynth

This library generates ground-truth training data. A record that is *plausible but wrong* is
worse than one that is obviously broken, because nothing downstream will notice. Most of what
follows exists to make wrongness loud.

Read [`BACKLOG.md`](BACKLOG.md) for what is currently open, and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for why the library is shaped as a chain of small
ops.

## The gates

Run all four before you open a PR. CI runs them too, but locally they take under a minute.

```bash
python -m pip install -e ".[test]"

python -m pytest -q                                   # the whole directory
python -m wfmsynth.validate                           # hard physics-property assertions
python tools/benchmark.py --quick --check             # peak memory and complexity
python examples/quickstart.py                         # the five-minute path still works
```

`wfmsynth.validate` is not a test suite — it is a set of assertions that a claimed *physical*
property actually holds in the rendered samples (a filter's −3 dB point really is where it was
asked for; a quantisation floor really is `q²/12`). If you change physics, expect to change it,
and say in the PR what moved and why.

`tools/benchmark.py --check` gates the **scaling ratio** `t(2n)/t(n)` everywhere, and **peak
memory** only when your environment matches the one the baseline was captured on. The ratio
divides the machine's speed out, so it catches an `O(n log n)` stage turning `O(n²)` without
being flaky on a loaded runner. Peak memory is deterministic within one platform+python+numpy
and is *not* portable across them — measured, `op:reflect` peaks at 2.00× the record on macOS
and 3.05× on a Linux runner — so across environments it is printed rather than failed, and the
run says so. Locally, where the baseline lives, it is gated hard. If you make something legitimately
faster or leaner, re-record the floor so a regression back to the old behaviour is caught:

```bash
python tools/benchmark.py --quick --baseline          # --quick is the mode CI checks
```

## Version number

The one place a version is written is `pyproject.toml`. From a source checkout (including
`pip install -e .`), `wfmsynth.__version__` and every recipe stamp read that file directly, so
`git pull` is enough; installed metadata is used only for a wheel install with no checkout.
`pip show wfmsynth` can still report the old number in an editable install: that is pip's
record, not the library's.

## Definition of done

From `BACKLOG.md`, and applied to every change:

1. public behaviour and physical assumptions are documented;
2. a hard assertion in `wfmsynth.validate` checks the claimed physical property;
3. tests cover API behaviour and compatibility;
4. provenance records any new randomised or approximated value; and
5. **existing defaults stay bit-identical unless a deliberate versioned change is stated.**

## Changing rendered output

Point 5 is the one that bites. Records are reproduced from recipes, sometimes long after they
were generated, so output is a compatibility surface.

- `tests/test_byte_identity.py` pins the default path to a **tolerance** (~3.8e-13), not to
  bytes, so ordinary floating-point reassociation is absorbed and a behaviour change is not.
- If your change moves output **within** that band, say so in the commit with the measured
  number. Do not say "no change" — say "1.4e-15, six ULP, from the polyphase resampler".
- If it moves output **beyond** that band, that is a deliberate versioned change. Either put it
  behind a parameter that is recorded in the recipe (see `apply_transfer(method=)`, which stays
  opt-in precisely because it differs by 7.7e-5), or re-pin the references *explicitly* in its
  own commit with the reason.

Never re-pin a reference to make a red test green without understanding why it moved.

[`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md) is the full policy: what the three surfaces are
(API, rendered output, stored recipes), and what each tier of change has to do before it ships.
The short version of the part people miss — a change that moves output beyond the band and
cannot be made opt-in must add an entry to `compose.NUMERIC_CHANGES`, so that a *stored recipe*
predating it warns on replay instead of quietly rendering something else.

To show a change moved nothing that already existed, digest the tree before and after and
compare — a fixed set of chains and every render every example makes:

```bash
git worktree add ../before main          # or: git archive <rev> | tar -x -C ../before
python tools/digest_compare.py write before.json --tree ../before
python tools/digest_compare.py write after.json
python tools/digest_compare.py compare before.json after.json   # exit 1 if anything moved
```

Quote its counts in the commit ("482 renders in common, 0 differ"), and for anything that did
move, which examples and why.

## Adding or changing an op

- Every op must appear in `_EXEC`, in `OP_KIND`, and in **exactly one** lead-in bucket
  (`_LEAD_LTI` / `_LEAD_SKIP` / `_LEAD_ANALYTIC` / `_LEAD_REJECT`). A gate fails if an op is
  unclassified, so a new op cannot default into the safe-looking pile. Since 0.49 a lead-in is
  rendered by DEFAULT for pattern carriers, so this matters for every record, not just opt-in ones:
  - phase counted from the record's start (a modulation, a cadence): add it to `_LEAD_ANCHORED`
    and read `p.get("_k0", 0)` as the window's first sample;
  - a statistic of the record (a threshold, a gain, a range): add it to `_LEAD_WINDOW_RANGED` and
    take the statistic over `x[win]`;
  - a second signal on a per-record schedule: `_LEAD_SECOND_SIGNAL` (refused, see #110);
  - a knob that is a fraction of the record: `_LEAD_RELATIVE`, with the absolute-unit fix.

  `tests/test_running_record.py` renders every row of the knob table with two guard lengths and
  fails if the window moves, so an op that is secretly sized by the record is caught there.
- After adding or renaming a parameter, regenerate the accepted-key table:

  ```bash
  python tools/derive_op_keys.py > wfmsynth/opkeys.py
  ```

  `tests/test_op_keys.py` re-derives it and fails if the committed table drifted, so forgetting
  this is a test failure rather than someone's script silently ignoring a parameter.
- An op must **refuse** a parameter it does not read. A knob that is accepted and does nothing
  is recorded in the recipe and changes nothing — the exact silent-wrong-answer shape this
  library is built to avoid.
- The knob-sweep gate
  (`tests/test_composition.py::test_the_knob_sweep_covers_every_op_the_composer_can_execute`)
  requires every executable op to be exercised, or explicitly excused with its own test file.

## Style, as this codebase practices it

**State the measurement, not the assertion.** "Faster" and "more accurate" are not reviewable.
`738 ms → 18 ms at 4 M bits, bit-exact` is. Every performance or accuracy claim in this
repository carries its number, and the number was produced by running the thing.

**Name the problem, in the error.** Errors say what was passed, what is allowed, and where
possible what to do:

```python
raise ValueError(f"modulate_field: kind must be 'mzm' or 'dml', got {kind!r}")
```

A rule with the offending value missing sends the reader to go and print it themselves.

**Warn only where you would act on it.** A warning that fires on a legitimate usage gets
filtered out and then protects nobody. If a check cannot distinguish misuse from ordinary use,
prefer removing the footgun (an API that makes the right thing easy) over warning about it —
`Signal.stored_grid()` exists for exactly that reason.

**Derive a filter's length from the filter.** Never from signal properties like symbol rate or
"about ten symbols". `physics.response_extent` measures an impulse response's extent to a stated
relative threshold; use it.

**Record what you measured and rejected.** Several `BACKLOG.md` entries document changes that
were implemented, measured, and backed out, with the numbers. That is not clutter — it stops the
same dead end being re-explored. If you try something and the measurement says no, write the
measurement down.

## Commits and PRs

- Conventional prefixes: `feat:`, `fix:`, `perf:`, `docs:`, `test:`, `bench:`.
- The body carries the reasoning and the numbers. Commit messages here are long on purpose;
  `git log` is where the "why" for this codebase lives.
- Reference a GitHub issue with `Fixes #N` — the parenthetical `(#N)` form does **not**
  auto-close.
- Update `CHANGELOG.md` under an `## Unreleased` heading for anything a user would notice.

## Scope

Mechanisms live in the library; standards knowledge does not. A pseudo-random sequence is a
polynomial, a seed and a length — that is arithmetic, and it belongs here. *Which* sequence a
given standard names for a given test has a revision date and a document behind it, so it goes
in the registry a caller populates (`wfmsynth.patterns`), and a recipe records both the name and
the resolved parameters.

`tests/test_public_hygiene.py` enforces the related rule that the shipped library stays
self-contained and vendor-neutral — no company or product names, and no paths from anyone's
machine.

"""The skill is one canonical copy, its examples run, and its version moves when it changes.

The skill is shipped documentation that an agent acts on, so a wrong line in it becomes wrong code
in someone else's project. Two independent agents reviewing an earlier version found four claims
that were false, each of which would have been caught by running the examples.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SKILL_DIR = REPO / ".claude" / "skills" / "wfmsynth"
SKILL = SKILL_DIR / "SKILL.md"
REFERENCE = SKILL_DIR / "REFERENCE.md"
GUIDE = SKILL_DIR / "GUIDE.md"
TRAPS = SKILL_DIR / "TRAPS.md"
ALL_FILES = (SKILL, GUIDE, TRAPS, REFERENCE)

TRAP_TITLE = re.compile(r"^(\d+)\. \*\*", re.M)     # the grep SKILL.md tells the agent to run


def _frontmatter_and_body(path=SKILL):
    _, head, body = path.read_text().split("---", 2)
    return head, body


def _words(text):
    """Words with a letter in them: table rules and the trap-number lists are not prose."""
    return sum(1 for w in text.split() if re.search(r"[A-Za-z]", w))


def test_the_skill_and_its_reference_exist_where_an_agent_looks():
    assert SKILL.is_file(), "an agent working in a clone finds the skill at .claude/skills/"
    for f in (REFERENCE, GUIDE, TRAPS):
        assert f.is_file(), f


def test_there_is_exactly_one_copy_of_the_skill_in_the_tree():
    """A second copy drifts, and the stale one is the one somebody reads."""
    # `.claude/worktrees/` holds other CHECKOUTS of this repository (git worktrees, ignored by
    # git), each with its own tree; their copy is that tree's one copy, not a second one here.
    found = sorted(p.relative_to(REPO) for p in REPO.rglob("SKILL.md")
                   if ".git" not in p.parts and ".venv" not in p.parts
                   and "worktrees" not in p.relative_to(REPO).parts)
    assert found == [SKILL.relative_to(REPO)], f"more than one SKILL.md: {found}"


def test_the_frontmatter_carries_a_name_and_an_integer_version():
    head = SKILL.read_text().split("---")[1]
    assert re.search(r"^name:\s*wfmsynth\s*$", head, re.M)
    assert re.search(r"^description:\s*\S", head, re.M)
    m = re.search(r"^version:\s*(\d+)\s*$", head, re.M)
    assert m, "no integer version in the frontmatter; an installed copy cannot be compared"
    assert int(m.group(1)) >= 1


def test_the_installer_points_at_the_canonical_location():
    sh = (REPO / "skills" / "install.sh").read_text()
    assert ".claude/skills" in sh
    for name in ("REFERENCE.md", "GUIDE.md", "TRAPS.md"):
        assert name in sh, f"{name} has to travel with the skill or its links dangle"


def test_the_skill_names_the_reference_it_relies_on():
    assert "REFERENCE.md" in SKILL.read_text()


# --- GitHub #107: the skill is a rolodex. The description is in context on every message and
# SKILL.md on every trigger, so both carry a budget; the detail is read progressively.

def test_the_description_stays_within_its_word_budget():
    head, _ = _frontmatter_and_body()
    desc = re.search(r"^description:\s*(.*)$", head, re.M).group(1)
    assert _words(desc) <= 50, f"description is {_words(desc)} words; it is loaded on every message"


def test_the_skill_body_stays_within_its_word_budget():
    _, body = _frontmatter_and_body()
    assert _words(body) <= 230, f"SKILL.md body is {_words(body)} words; move detail to GUIDE/TRAPS"


def test_every_file_the_skill_names_is_in_the_skill_folder():
    """A pointer outside the skill folder is a dead end for an agent working from an install."""
    text = SKILL.read_text()
    named = set(re.findall(r"\b([A-Z]+\.md)\b", text))
    assert {"REFERENCE.md", "GUIDE.md", "TRAPS.md"} <= named
    for name in named:
        assert (SKILL_DIR / name).is_file(), f"SKILL.md names {name}, which is not beside it"


def test_the_commands_the_skill_gives_find_what_it_promises():
    text = SKILL.read_text()
    assert 'grep -n "^## " REFERENCE.md' in text
    assert len(re.findall(r"^## ", REFERENCE.read_text(), re.M)) >= 5
    assert 'grep -n "^[0-9]*\\. \\*\\*" TRAPS.md' in text
    assert len(TRAP_TITLE.findall(TRAPS.read_text())) >= 1
    for name in ("ws.IMPAIRMENTS", "ws.PATTERNS"):
        import wfmsynth as ws
        assert hasattr(ws, name.split(".")[1]), f"SKILL.md names {name}, which does not exist"


def _numbers(spec):
    out = []
    for part in re.findall(r"\d+(?:-\d+)?", spec):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def test_the_traps_are_numbered_one_to_n_without_gaps():
    nums = [int(n) for n in TRAP_TITLE.findall(TRAPS.read_text())]
    assert nums == list(range(1, len(nums) + 1)), nums


def test_every_trap_appears_in_the_area_map_exactly_once():
    """So a new trap cannot be added to TRAPS.md and never reached from SKILL.md."""
    _, body = _frontmatter_and_body()
    must_read, _, area_map = body.partition("(numbers in TRAPS.md):")
    assert area_map, "SKILL.md lost its area map"
    area_map = area_map.split("Assert the effect")[0]
    mapped = _numbers(area_map)
    n = len(TRAP_TITLE.findall(TRAPS.read_text()))
    missing = sorted(set(range(1, n + 1)) - set(mapped))
    twice = sorted({k for k in mapped if mapped.count(k) > 1})
    extra = sorted(set(mapped) - set(range(1, n + 1)))
    assert not missing and not twice and not extra, f"missing {missing}, twice {twice}, unknown {extra}"
    # the must-read set names real traps
    must = _numbers(must_read.split("Before writing any code")[-1])
    assert must and all(1 <= k <= n for k in must)


def test_the_split_lost_no_line_of_the_old_skill():
    """One-off migration check for #107: every non-blank line of SKILL.md as it was at version 14
    is in one of the new files. Skipped where git history is unavailable (an sdist, a shallow
    clone)."""
    try:
        old = subprocess.run(["git", "show", "545d324:.claude/skills/wfmsynth/SKILL.md"], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history for the version-14 skill is not available")
    old_body = old.split("---", 2)[2]
    new = "\n".join(p.read_text() for p in (SKILL, GUIDE, TRAPS))
    new_lines = set(new.splitlines())
    lost = [ln for ln in old_body.splitlines() if ln.strip() and ln not in new_lines]
    assert not lost, f"{len(lost)} lines of the old SKILL.md are gone, first: {lost[:3]}"


def test_the_skill_does_not_repeat_claims_the_library_refuses():
    """Each of these appeared in a published version of the skill and is false. They are pinned
    here by name so they cannot come back through a well-meaning edit."""
    both = "".join(p.read_text() for p in ALL_FILES)
    # The op has no `symbols` parameter. Naming the wrong form in order to warn about it is
    # fine; recommending it is not, so every mention has to sit on a line that denies it.
    for m in re.finditer(r"[^\n]*carrier\([^\n]*symbols[^\n]*", both):
        line = m.group(0)
        assert "does not exist" in line or "not take" in line, \
            f"carrier(symbols=) presented as usable: {line.strip()}"
    assert "grid.to_volts" not in both               # no such method

    # `n_out` is a record length. The published wording that made it a rate, verbatim:
    assert "set by `sample_clock(n_out=...)`" not in both
    # and the correction has to be present, not merely the absence of the error
    assert "record LENGTH, not a rate" in TRAPS.read_text()
    assert "AcquisitionProfile" in TRAPS.read_text()

    # the other three corrections, each pinned by the fact it asserts
    assert "normalised amplitude" in TRAPS.read_text()
    assert "does not seed the pattern phase" in TRAPS.read_text()
    assert "Signal.pattern(name, length=...)" in TRAPS.read_text()


def test_every_python_block_is_syntactically_valid():
    for path in ALL_FILES:
        blocks = re.findall(r"```python\n(.*?)```", path.read_text(), re.S)
        for i, b in enumerate(blocks):
            compile(b, f"{path.name}:block{i}", "exec")

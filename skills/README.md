# Agent skills

The skill itself lives at `.claude/skills/wfmsynth/`, which is where an agent working **inside a
clone of this repository** finds it with no installation at all. This directory holds the installer
for everyone else.

```
.claude/skills/wfmsynth/
  SKILL.md            the skill: a short index (~200 words), loaded on trigger. Versioned in its frontmatter
  TRAPS.md            the numbered list of what people get wrong, read on demand
  GUIDE.md            the shape of the library, chains that meet, staying current, read on demand
  REFERENCE.md        the worked examples, read on demand
skills/
  install.sh          idempotent installer; --check, --local, --all
  README.md           this file
```

One canonical copy, so there is nothing to keep in sync.

## Install

If you are working inside a clone, you already have it. To use the skill from your own project,
where wfmsynth is a dependency rather than the working directory:

```bash
./skills/install.sh
```

Or without a clone:

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/m-holloway/wfmsynth/main/skills/install.sh)
```

It installs into the user-scope skills directory of each agent CLI it finds (Claude Code, Codex,
Cursor), carrying both files. `--local` installs into `./.claude/skills` for one project, and
`--all` installs for every supported target whether or not it is detected. Re-running is safe: an
unchanged pair is left alone and the script says so.

## Windows

`install.sh` needs bash, so it runs under Git Bash or WSL but not in a plain Windows shell. The
skill is four files in a directory, so fetching them directly is equivalent. In PowerShell:

```powershell
$dir = "$HOME\.claude\skills\wfmsynth"
$src = "https://raw.githubusercontent.com/m-holloway/wfmsynth/main/.claude/skills/wfmsynth"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
foreach ($f in "SKILL.md", "TRAPS.md", "GUIDE.md", "REFERENCE.md") {
  curl.exe -fsSL "$src/$f" -o "$dir\$f"
}
```

`curl.exe` ships with Windows 10 and later. `Invoke-WebRequest -Uri "$src/SKILL.md" -OutFile
"$dir\SKILL.md"` does the same if you would rather not shell out.

All four files have to land, not just `SKILL.md`: the skill is an index that points at `TRAPS.md`,
`GUIDE.md` and `REFERENCE.md`, and its links dangle without them. To check what you have:

```powershell
Select-String -Path "$dir\SKILL.md" -Pattern '^version:' | Select-Object -First 1
```

## Versions

`SKILL.md` carries `version:` in its frontmatter, and the copy in this repository is the source of
truth. `./skills/install.sh --check` prints the repository version, the published version and
whatever is installed, and changes nothing.

Raise `version` whenever you change any of the files. An unchanged number on changed content is what
makes an installed copy undetectably stale.

## What goes where

The skill's `description` is in an agent's context on every message and `SKILL.md` is loaded
whenever the skill triggers, so both are kept small (GitHub #107; word budgets are enforced by
`tests/test_skill_files.py`). `SKILL.md` is a rolodex: what the library is, the two rules that
decide whether a record means anything, a table of need -> file, and a map from each area to its
trap numbers. The detail is read progressively:

- `TRAPS.md`: the numbered list of things that go wrong silently. Every number must appear in
  `SKILL.md`'s area map exactly once, so a new trap cannot be orphaned.
- `GUIDE.md`: the shape of a chain, chains that meet, sources other than a serial link, staying current.
- `REFERENCE.md`: the worked examples.

Every code block in these files is executed against the library with warnings as errors before
either is published. That is not ceremony: most of the entries in the "what people get wrong" list
are things that produce a plausible wrong answer rather than an error, so running the examples is
the only way to know they are right.

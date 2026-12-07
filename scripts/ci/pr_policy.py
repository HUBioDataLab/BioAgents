"""The rules a pull request has to meet before anyone spends time reviewing it.

Every rule here answers a way this project broke before: thousand-line
generated PRs nobody could review, behaviour changed with no test that would
notice, a coverage floor or lint rule quietly lowered to make a red build go
green, and checkers silenced one ``# noqa`` at a time.

Each rule can be overridden with a label, because a rule with no way out gets
deleted. A label is a visible decision with a name next to it, which a silent
edit to a config file is not.

Run it locally against your branch::

    uv run python scripts/ci/pr_policy.py --base origin/main --title "feat: ..."
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess  # nosec B404 - runs git with fixed arguments
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import PurePosixPath

#: Lines of production code one person can review properly in one sitting.
MAX_PRODUCTION_LINES = 400
#: Everything else counts too, tests included, but is cheaper to read.
MAX_TOTAL_LINES = 1200

LABEL_SIZE = "size:approved"
LABEL_NO_TESTS = "tests:not-needed"
LABEL_GATES = "gates:approved"
LABEL_SUPPRESSIONS = "suppressions:approved"

PRODUCTION_ROOTS = ("bioagents/", "biokit/", "scripts/")
TEST_ROOT = "tests/"

#: Generated or vendored: large diffs here are not reading work.
NOT_COUNTED = (
    re.compile(r"(^|/)uv\.lock$"),
    re.compile(r"\.lock\.txt$"),
    re.compile(r"^bioagents/core/biokit_api\.txt$"),
    re.compile(r"^tests/fixtures/"),
)

#: The configuration that decides what passes. A change here changes the bar
#: every later PR is held to, so it needs to be said out loud.
GATE_FILES = (
    ".github/",
    ".pre-commit-config.yaml",
    "tests/conftest.py",
    "scripts/ci/",
)
GATE_TOOL_SECTIONS = (
    "ruff",
    "mypy",
    "pytest",
    "coverage",
    "importlinter",
    "bandit",
    "mutmut",
    "cosmic-ray",
)

CONVENTIONAL_TITLE = re.compile(
    r"^(feat|fix|refactor|perf|test|docs|build|ci|chore|revert)"
    r"(\([a-z0-9][a-z0-9._/-]*\))?!?: \S.{3,}$"
)
MAX_TITLE_LENGTH = 72

SUPPRESSION = re.compile(
    r"#\s*noqa\b|#\s*type:\s*ignore|#\s*pragma:\s*no\s*cover|#\s*nosec\b"
    r"|pytest\.mark\.(skip|skipif|xfail)\b|pytest\.(skip|xfail)\("
)
#: A one-line string literal; a directive quoted inside one is data, not a directive.
STRING_LITERAL = re.compile(r"""(?P<q>['"])(?:\\.|(?!(?P=q)).)*(?P=q)""")
DIRECTIVE = re.compile(
    r"#\s*(noqa(:\s*[A-Z0-9, ]+)?|type:\s*ignore(\[[^\]]*\])?|pragma:\s*no\s*cover|nosec(\s+B\d+)?)"
)


@dataclass(frozen=True)
class FileChange:
    """One file's line counts from ``git diff --numstat``."""

    path: str
    added: int
    deleted: int

    @property
    def lines(self) -> int:
        return self.added + self.deleted


@dataclass(frozen=True)
class AddedLine:
    """A line the PR adds, with the line above it for context."""

    path: str
    number: int
    text: str
    previous: str


@dataclass
class Verdict:
    """What the rules found."""

    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


# -- reading the diff ----------------------------------------------------


def parse_numstat(text: str) -> list[FileChange]:
    """Parse ``git diff --numstat``. Binary files (``-``) count as zero lines."""
    changes = []
    for row in text.splitlines():
        parts = row.split("\t")
        if len(parts) != 3:
            continue
        added, deleted, path = parts
        if " => " in path:  # a rename: count it under its new name
            path = re.sub(r"\{[^}]* => ([^}]*)\}", r"\1", path).replace("//", "/")
            path = path.split(" => ")[-1]
        changes.append(
            FileChange(
                path=path,
                added=int(added) if added.isdigit() else 0,
                deleted=int(deleted) if deleted.isdigit() else 0,
            )
        )
    return changes


def parse_added_lines(diff: str) -> list[AddedLine]:
    """Every added line of a unified diff (``-U1`` or more), with its predecessor."""
    lines: list[AddedLine] = []
    path = ""
    number = 0
    previous = ""
    for raw in diff.splitlines():
        if raw.startswith("+++ "):
            path = raw[6:] if raw.startswith("+++ b/") else ""
            continue
        if raw.startswith("@@"):
            match = re.search(r"\+(\d+)", raw)
            number = int(match.group(1)) if match else 0
            previous = ""
            continue
        if not path or raw.startswith(("--- ", "diff ", "index ")):
            continue
        if raw.startswith("+"):
            lines.append(AddedLine(path=path, number=number, text=raw[1:], previous=previous))
            previous = raw[1:]
            number += 1
        elif raw.startswith(" "):
            previous = raw[1:]
            number += 1
    return lines


# -- classifying paths ---------------------------------------------------


def is_counted(path: str) -> bool:
    return not any(pattern.search(path) for pattern in NOT_COUNTED)


def is_production(path: str) -> bool:
    return path.endswith(".py") and path.startswith(PRODUCTION_ROOTS)


def is_test(path: str) -> bool:
    return path.startswith(TEST_ROOT) and PurePosixPath(path).suffix == ".py"


# -- the rules -----------------------------------------------------------


def check_title(title: str) -> list[str]:
    """Conventional-commit titles, because they become the squash commit."""
    if len(title) > MAX_TITLE_LENGTH:
        return [f"title is {len(title)} characters; keep it within {MAX_TITLE_LENGTH}"]
    if not CONVENTIONAL_TITLE.match(title):
        return [
            f"title {title!r} is not a conventional commit, e.g. "
            "'fix(planner): respect the run budget in the fallback plan'"
        ]
    return []


def check_size(changes: list[FileChange], labels: set[str]) -> list[str]:
    """Big PRs are where unreviewed code hides; split them instead."""
    counted = [c for c in changes if is_counted(c.path)]
    production = sum(c.lines for c in counted if is_production(c.path))
    total = sum(c.lines for c in counted)
    if LABEL_SIZE in labels:
        return []
    errors = []
    if production > MAX_PRODUCTION_LINES:
        errors.append(
            f"{production} production lines changed (limit {MAX_PRODUCTION_LINES}). "
            f"Split the PR, or a maintainer adds '{LABEL_SIZE}'."
        )
    if total > MAX_TOTAL_LINES:
        errors.append(
            f"{total} lines changed in all (limit {MAX_TOTAL_LINES}). "
            f"Split the PR, or a maintainer adds '{LABEL_SIZE}'."
        )
    return errors


def check_tests_accompany_code(changes: list[FileChange], labels: set[str]) -> list[str]:
    """A behaviour change with no test change is a change nothing will defend."""
    adds_code = any(is_production(c.path) and c.added for c in changes)
    touches_tests = any(is_test(c.path) for c in changes)
    if adds_code and not touches_tests and LABEL_NO_TESTS not in labels:
        return [
            "production code changed but no test did. Add the test that would have "
            f"caught the bug or pins the feature, or a maintainer adds '{LABEL_NO_TESTS}' "
            "(pure refactors, with the reason in the description)."
        ]
    return []


def gate_sections(pyproject: str) -> dict[str, object]:
    """The ``[tool.*]`` tables that configure a gate."""
    try:
        tools = tomllib.loads(pyproject).get("tool", {})
    except tomllib.TOMLDecodeError:
        return {"<unparseable>": pyproject}
    return {name: tools[name] for name in GATE_TOOL_SECTIONS if name in tools}


def coverage_floor(pyproject: str) -> float | None:
    section = gate_sections(pyproject).get("coverage")
    if not isinstance(section, dict):
        return None
    floor = section.get("report", {}).get("fail_under")
    return float(floor) if isinstance(floor, int | float) else None


def check_gates(
    changes: list[FileChange], base_pyproject: str, head_pyproject: str, labels: set[str]
) -> list[str]:
    """The bar itself may move only on purpose, and the coverage floor only up."""
    errors = []
    base_floor, head_floor = coverage_floor(base_pyproject), coverage_floor(head_pyproject)
    if base_floor is not None and (head_floor is None or head_floor < base_floor):
        errors.append(
            f"coverage floor lowered from {base_floor:g} to {head_floor}. "
            "The floor only rises; add tests instead."
        )
    touched = sorted(
        c.path for c in changes if c.path.startswith(GATE_FILES) or c.path in GATE_FILES
    )
    if gate_sections(base_pyproject) != gate_sections(head_pyproject):
        touched.append("pyproject.toml [tool.*] gate configuration")
    if touched and LABEL_GATES not in labels:
        errors.append(
            "this PR changes what CI enforces: "
            + ", ".join(touched)
            + f". A maintainer reviews that on purpose and adds '{LABEL_GATES}'."
        )
    return errors


def is_justified(line: AddedLine) -> bool:
    """A suppression needs a reason: text beside the directive, or a comment above."""
    if "reason=" in line.text or line.previous.strip().startswith("#"):
        return True
    comment = line.text.split("#", 1)[1] if "#" in line.text else ""
    return bool(re.search(r"[A-Za-z]{2}", DIRECTIVE.sub("", "#" + comment).replace("#", "")))


def check_suppressions(added: list[AddedLine], labels: set[str]) -> tuple[list[str], list[str]]:
    """Every new silenced warning is listed; an unexplained one fails."""
    found = [
        line
        for line in added
        if line.path.endswith(".py") and SUPPRESSION.search(STRING_LITERAL.sub('""', line.text))
    ]
    notes = [f"{line.path}:{line.number}: {line.text.strip()}" for line in found]
    if LABEL_SUPPRESSIONS in labels:
        return [], notes
    errors = [
        f"{line.path}:{line.number}: suppression without a reason: {line.text.strip()!r}. "
        "Say why on the same line or the line above."
        for line in found
        if not is_justified(line)
    ]
    return errors, notes


def evaluate(
    *,
    title: str,
    labels: set[str],
    changes: list[FileChange],
    added: list[AddedLine],
    base_pyproject: str,
    head_pyproject: str,
) -> Verdict:
    verdict = Verdict()
    verdict.errors += check_title(title)
    verdict.errors += check_size(changes, labels)
    verdict.errors += check_tests_accompany_code(changes, labels)
    verdict.errors += check_gates(changes, base_pyproject, head_pyproject, labels)
    suppression_errors, suppression_notes = check_suppressions(added, labels)
    verdict.errors += suppression_errors
    verdict.notes += [f"new suppression: {note}" for note in suppression_notes]
    return verdict


# -- the command ---------------------------------------------------------


def git(*args: str) -> str:
    return subprocess.run(  # nosec B603 B607 - git, fixed argument shape
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout


def event_title_and_labels() -> tuple[str | None, set[str]]:
    """Read the PR's title and labels from the Actions event payload."""
    path = os.getenv("GITHUB_EVENT_PATH")
    if not path:
        return None, set()
    with open(path, encoding="utf-8") as handle:  # noqa: PTH123 - path from the runner
        event = json.load(handle)
    pr = event.get("pull_request") or {}
    return pr.get("title"), {label["name"] for label in pr.get("labels", [])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", required=True, help="git ref the PR merges into")
    parser.add_argument("--title", help="PR title (default: from the Actions event)")
    parser.add_argument("--label", action="append", default=[], help="a label on the PR")
    args = parser.parse_args(argv)

    event_title, event_labels = event_title_and_labels()
    title = args.title or event_title or git("log", "-1", "--format=%s").strip()
    labels = event_labels | set(args.label)
    merge_base = git("merge-base", args.base, "HEAD").strip()

    verdict = evaluate(
        title=title,
        labels=labels,
        changes=parse_numstat(git("diff", "--numstat", "-M", merge_base, "HEAD")),
        added=parse_added_lines(git("diff", "-U1", "-M", merge_base, "HEAD")),
        base_pyproject=git("show", f"{merge_base}:pyproject.toml"),
        head_pyproject=git("show", "HEAD:pyproject.toml"),
    )
    for note in verdict.notes:
        print(f"::warning::{note}")
    for error in verdict.errors:
        print(f"::error::{error}")
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:  # noqa: PTH123 - runner path
            handle.write("## PR policy\n\n")
            handle.writelines(f"- :x: {e}\n" for e in verdict.errors)
            handle.writelines(f"- :warning: {n}\n" for n in verdict.notes)
            if verdict.ok:
                handle.write("All rules met.\n")
    print("PR policy:", "ok" if verdict.ok else f"{len(verdict.errors)} problem(s)")
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    sys.exit(main())

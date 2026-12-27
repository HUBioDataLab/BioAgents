"""The rules a pull request has to meet before anyone spends time reviewing it.

Every rule here answers a way this project broke before: thousand-line
generated PRs nobody could review, behaviour changed with no test that would
notice, a coverage floor or lint rule quietly lowered to make a red build go
green, and checkers silenced one ``# noqa`` at a time.

Each rule can be overridden with a label, because a rule with no way out gets
deleted. A label is a visible decision with a name next to it, which a silent
edit to a config file is not. In CI, override labels are verified against the
GitHub issue-events API so only authorized maintainers can apply them, and PRs
opened by anyone else require an up-to-date approval from a maintainer.

Run it locally against your branch::

    uv run python scripts/ci/pr_policy.py --base origin/main --title "feat: ..."
"""

from __future__ import annotations

import argparse
import json
import os
import re

# Runs git with fixed argument lists only.
import subprocess  # nosec B404
import sys
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

#: Maintainers allowed to approve non-maintainer PRs and apply override labels.
AUTHORIZED_MAINTAINERS: frozenset[str] = frozenset({"mert-ergun"})

#: Lines of production code one person can review properly in one sitting.
MAX_PRODUCTION_LINES = 400
#: Everything else counts too, tests included, but is cheaper to read.
MAX_TOTAL_LINES = 1200

LABEL_ADMIN_OVERRIDE = "admin:override"
LABEL_SIZE = "size:approved"
LABEL_NO_TESTS = "tests:not-needed"
LABEL_GATES = "gates:approved"
LABEL_SUPPRESSIONS = "suppressions:approved"

OVERRIDE_LABELS: frozenset[str] = frozenset(
    {
        LABEL_ADMIN_OVERRIDE,
        LABEL_SIZE,
        LABEL_NO_TESTS,
        LABEL_GATES,
        LABEL_SUPPRESSIONS,
    }
)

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
    "scripts/mutation_gate.py",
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
_LINK_NEXT_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
_API_TIMEOUT_SEC = 15.0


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


@dataclass(frozen=True)
class PullRequestContext:
    """Metadata extracted from the GitHub Actions PR or review event."""

    number: int | None = None
    title: str | None = None
    labels: set[str] = field(default_factory=set)
    author: str | None = None
    head_sha: str | None = None
    requested_reviewers: set[str] = field(default_factory=set)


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


# -- maintainer verification & owner review ------------------------------


def _format_maintainers(maintainers: frozenset[str]) -> str:
    return ", ".join(f"@{name}" for name in sorted(maintainers))


def resolve_label_actors(events: list[dict[str, Any]]) -> dict[str, str]:
    """Walk GitHub issue events in order to find who last applied each active label."""
    actors: dict[str, str] = {}
    for event in events:
        kind = event.get("event")
        label = (event.get("label") or {}).get("name")
        if not isinstance(label, str):
            continue
        if kind == "labeled":
            actor = (event.get("actor") or {}).get("login")
            if isinstance(actor, str):
                actors[label] = actor
        elif kind == "unlabeled":
            actors.pop(label, None)
    return actors


def verify_override_labels(
    labels: set[str],
    label_actors: dict[str, str] | None,
    maintainers: frozenset[str] = AUTHORIZED_MAINTAINERS,
) -> tuple[set[str], list[str]]:
    """Strip any override label not applied by an authorized maintainer.

    When *label_actors* is ``None`` (offline local CLI invocation), labels pass
    through unchanged so ``make policy`` works without GitHub API access.
    """
    if label_actors is None:
        return set(labels), []
    allowed = {m.lower() for m in maintainers}
    verified = set(labels)
    errors: list[str] = []
    for label in sorted(labels & OVERRIDE_LABELS):
        actor = label_actors.get(label)
        if actor and actor.lower() in allowed:
            continue
        verified.discard(label)
        who = f"@{actor}" if actor else "an unknown actor"
        errors.append(
            f"override label '{label}' was applied by {who}; "
            f"only {_format_maintainers(maintainers)} may apply override labels."
        )
    return verified, errors


def check_owner_approval(
    author: str | None,
    head_sha: str | None,
    reviews: list[dict[str, Any]],
    maintainers: frozenset[str] = AUTHORIZED_MAINTAINERS,
) -> list[str]:
    """Require an up-to-date approval from a maintainer on non-maintainer PRs."""
    allowed = {m.lower() for m in maintainers}
    if not author or author.lower() in allowed:
        return []

    decisions = [
        review
        for review in reviews
        if isinstance((review.get("user") or {}).get("login"), str)
        and review["user"]["login"].lower() in allowed
        and review.get("state") in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}
    ]
    owners = _format_maintainers(maintainers)
    short_head = (head_sha or "")[:7]
    suffix = f" on commit {short_head}" if short_head else ""
    if not decisions:
        return [f"PR by @{author} requires approval from {owners}{suffix}."]

    latest = decisions[-1]
    state = latest.get("state")
    commit_id = latest.get("commit_id")
    if state == "CHANGES_REQUESTED":
        reason: str | None = (
            f"{owners} requested changes on this PR; resolve them and obtain fresh approval."
        )
    elif state == "DISMISSED":
        reason = f"approval from {owners} was dismissed; fresh approval required{suffix}."
    elif head_sha and commit_id and commit_id != head_sha:
        reason = (
            f"approval from {owners} is stale (approved {str(commit_id)[:7]}, "
            f"head is {short_head}); re-approval required."
        )
    else:
        reason = None
    return [reason] if reason else []


# -- the rules -----------------------------------------------------------


def check_title(title: str) -> list[str]:
    """Conventional-commit titles, because they become the squash commit."""
    if len(title) > MAX_TITLE_LENGTH:
        return [f"title is {len(title)} characters; keep it within {MAX_TITLE_LENGTH}"]
    if not CONVENTIONAL_TITLE.match(title):
        return [
            (
                f"title {title!r} is not a conventional commit, e.g. "
                "'fix(planner): respect the run budget in the fallback plan'"
            )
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
            (
                "production code changed but no test did. Add the test that would have "
                f"caught the bug or pins the feature, or a maintainer adds '{LABEL_NO_TESTS}' "
                "(pure refactors, with the reason in the description)."
            )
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
    label_actors: dict[str, str] | None = None,
    pr_author: str | None = None,
    head_sha: str | None = None,
    reviews: list[dict[str, Any]] | None = None,
    maintainers: frozenset[str] = AUTHORIZED_MAINTAINERS,
) -> Verdict:
    verdict = Verdict()
    verified_labels, actor_errors = verify_override_labels(labels, label_actors, maintainers)
    verdict.errors += actor_errors
    verdict.errors += check_owner_approval(pr_author, head_sha, reviews or [], maintainers)

    if LABEL_ADMIN_OVERRIDE in verified_labels:
        actor = (label_actors or {}).get(LABEL_ADMIN_OVERRIDE)
        who = f"@{actor}" if actor else _format_maintainers(maintainers)
        verdict.notes.append(
            f"{LABEL_ADMIN_OVERRIDE} applied by {who}: policy rules bypassed (tests still required)."
        )
        return verdict

    verdict.errors += check_title(title)
    verdict.errors += check_size(changes, verified_labels)
    verdict.errors += check_tests_accompany_code(changes, verified_labels)
    verdict.errors += check_gates(changes, base_pyproject, head_pyproject, verified_labels)
    suppression_errors, suppression_notes = check_suppressions(added, verified_labels)
    verdict.errors += suppression_errors
    verdict.notes += [f"new suppression: {note}" for note in suppression_notes]
    return verdict


# -- GitHub API & git helpers --------------------------------------------


def git(*args: str) -> str:
    # Fixed git executable with explicit argument list; errors="replace" so a
    # legacy non-UTF-8 file in a diff never crashes policy evaluation.
    return subprocess.run(  # nosec B603 B607
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    ).stdout


def read_event_context() -> PullRequestContext:
    """Read PR metadata from the GitHub Actions event payload."""
    path = os.getenv("GITHUB_EVENT_PATH")
    if not path:
        return PullRequestContext()
    event = json.loads(Path(path).read_text(encoding="utf-8"))
    pr = event.get("pull_request") or {}
    if not pr:
        return PullRequestContext()
    number = pr.get("number")
    author = (pr.get("user") or {}).get("login")
    head_sha = (pr.get("head") or {}).get("sha")
    requested = {
        r["login"] for r in pr.get("requested_reviewers", []) if isinstance(r.get("login"), str)
    }
    return PullRequestContext(
        number=number if isinstance(number, int) else None,
        title=pr.get("title") if isinstance(pr.get("title"), str) else None,
        labels={
            label["name"] for label in pr.get("labels", []) if isinstance(label.get("name"), str)
        },
        author=author if isinstance(author, str) else None,
        head_sha=head_sha if isinstance(head_sha, str) else None,
        requested_reviewers=requested,
    )


def event_title_and_labels() -> tuple[str | None, set[str]]:
    """Read the PR's title and labels from the Actions event payload."""
    ctx = read_event_context()
    return ctx.title, ctx.labels


def _github_request(
    url: str,
    token: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, str]]:
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS GitHub API URL: {url}")
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "bioagents-pr-policy",
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    # Scheme verified as https:// above.
    with urllib.request.urlopen(req, timeout=_API_TIMEOUT_SEC) as response:  # nosec B310
        body = json.loads(response.read().decode("utf-8"))
        resp_headers = {k.lower(): v for k, v in response.headers.items()}
    return body, resp_headers


def github_get_paginated(url: str, token: str) -> list[dict[str, Any]]:
    """Fetch every page of a GitHub REST list endpoint."""
    items: list[dict[str, Any]] = []
    next_url: str | None = url
    while next_url:
        page, headers = _github_request(next_url, token)
        if isinstance(page, list):
            items.extend(entry for entry in page if isinstance(entry, dict))
        link = headers.get("link", "")
        match = _LINK_NEXT_RE.search(link)
        next_url = match.group(1) if match else None
    return items


def fetch_pr_audit_data(
    repo: str, pr_number: int, token: str
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Load label-actor history and reviews for a pull request from GitHub."""
    api = os.getenv("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    events = github_get_paginated(
        f"{api}/repos/{repo}/issues/{pr_number}/events?per_page=100", token
    )
    reviews = github_get_paginated(
        f"{api}/repos/{repo}/pulls/{pr_number}/reviews?per_page=100", token
    )
    return resolve_label_actors(events), reviews


def ensure_owner_reviewer_requested(
    repo: str,
    ctx: PullRequestContext,
    reviews: list[dict[str, Any]],
    token: str,
    maintainers: frozenset[str] = AUTHORIZED_MAINTAINERS,
) -> list[str]:
    """Automatically request authorized maintainers as reviewers on non-maintainer PRs."""
    if ctx.number is None or not ctx.author:
        return []
    allowed = {m.lower() for m in maintainers}
    if ctx.author.lower() in allowed:
        return []
    if check_owner_approval(ctx.author, ctx.head_sha, reviews, maintainers):
        already_requested = {r.lower() for r in ctx.requested_reviewers}
        if already_requested & allowed:
            return []
        return _post_review_request(repo, ctx.number, sorted(maintainers), token)
    return []


def _post_review_request(repo: str, pr_number: int, reviewers: list[str], token: str) -> list[str]:
    api = os.getenv("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    url = f"{api}/repos/{repo}/pulls/{pr_number}/requested_reviewers"
    try:
        _github_request(url, token, method="POST", payload={"reviewers": reviewers})
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"::warning::could not auto-request reviewer(s) {reviewers}: {exc}")
        return []
    return reviewers


def _parse_maintainers(raw: str | None) -> frozenset[str]:
    if not raw:
        return AUTHORIZED_MAINTAINERS
    parsed = {part.strip().lstrip("@") for part in raw.split(",") if part.strip()}
    return frozenset(parsed) if parsed else AUTHORIZED_MAINTAINERS


def _check_admin_override_mode(maintainers: frozenset[str]) -> int:
    """Output ``admin_override=true|false`` for CI jobs to consume.

    Reads live issue events rather than trusting the frozen webhook payload so
    adding (or removing) ``admin:override`` and clicking "Re-run jobs" takes
    effect immediately without pushing a new commit.
    """
    ctx = read_event_context()
    active = False
    if ctx.number is not None:
        token = os.getenv("GITHUB_TOKEN", "")
        repo = os.getenv("GITHUB_REPOSITORY", "")
        if token and repo:
            label_actors, _ = fetch_pr_audit_data(repo, ctx.number, token)
            if LABEL_ADMIN_OVERRIDE in label_actors:
                verified, errors = verify_override_labels(
                    {LABEL_ADMIN_OVERRIDE}, label_actors, maintainers
                )
                active = LABEL_ADMIN_OVERRIDE in verified
                for err in errors:
                    print(f"::warning::{err}")
                if active:
                    actor = label_actors.get(LABEL_ADMIN_OVERRIDE, "maintainer")
                    print(
                        f"::notice::Verified {LABEL_ADMIN_OVERRIDE} applied by @{actor}; "
                        "non-test checks may be overridden while tests remain mandatory."
                    )
        elif LABEL_ADMIN_OVERRIDE in ctx.labels:
            print(f"::warning::{LABEL_ADMIN_OVERRIDE} ignored: no GITHUB_TOKEN to verify actor.")

    value = "true" if active else "false"
    print(f"admin_override={value}")
    output_path = os.getenv("GITHUB_OUTPUT")
    if output_path:
        with Path(output_path).open("a", encoding="utf-8") as handle:
            handle.write(f"admin_override={value}\n")
    return 0


def _write_summary(verdict: Verdict) -> None:
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    with Path(summary).open("a", encoding="utf-8") as handle:
        handle.write("## PR policy\n\n")
        handle.writelines(f"- :x: {e}\n" for e in verdict.errors)
        handle.writelines(f"- :warning: {n}\n" for n in verdict.notes)
        if verdict.ok:
            handle.write("All rules met.\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", help="git ref the PR merges into")
    parser.add_argument("--title", help="PR title (default: from the Actions event)")
    parser.add_argument("--label", action="append", default=[], help="a label on the PR")
    parser.add_argument(
        "--maintainers",
        help="comma-separated GitHub logins authorized to approve and override",
    )
    parser.add_argument(
        "--request-owner-review",
        action="store_true",
        help="auto-request authorized maintainers as reviewers on non-maintainer PRs",
    )
    parser.add_argument(
        "--check-admin-override",
        action="store_true",
        help="verify whether admin:override is legitimately applied and print admin_override=...",
    )
    args = parser.parse_args(argv)
    maintainers = _parse_maintainers(args.maintainers)

    if args.check_admin_override:
        return _check_admin_override_mode(maintainers)
    if not args.base:
        parser.error("--base is required unless --check-admin-override is set")

    ctx = read_event_context()
    title = args.title or ctx.title or git("log", "-1", "--format=%s").strip()
    labels = ctx.labels | set(args.label)
    merge_base = git("merge-base", args.base, "HEAD").strip()

    label_actors: dict[str, str] | None = None
    reviews: list[dict[str, Any]] = []
    token = os.getenv("GITHUB_TOKEN", "")
    repo = os.getenv("GITHUB_REPOSITORY", "")
    if ctx.number is not None and token and repo:
        label_actors, reviews = fetch_pr_audit_data(repo, ctx.number, token)
        if args.request_owner_review:
            requested = ensure_owner_reviewer_requested(repo, ctx, reviews, token, maintainers)
            if requested:
                print(
                    f"::notice::Requested review from {_format_maintainers(frozenset(requested))}"
                )

    verdict = evaluate(
        title=title,
        labels=labels,
        changes=parse_numstat(git("diff", "--numstat", "-M", merge_base, "HEAD")),
        added=parse_added_lines(git("diff", "-U1", "-M", merge_base, "HEAD")),
        base_pyproject=git("show", f"{merge_base}:pyproject.toml"),
        head_pyproject=git("show", "HEAD:pyproject.toml"),
        label_actors=label_actors,
        pr_author=ctx.author,
        head_sha=ctx.head_sha,
        reviews=reviews,
        maintainers=maintainers,
    )
    for note in verdict.notes:
        print(f"::warning::{note}")
    for error in verdict.errors:
        print(f"::error::{error}")
    _write_summary(verdict)
    print("PR policy:", "ok" if verdict.ok else f"{len(verdict.errors)} problem(s)")
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    sys.exit(main())

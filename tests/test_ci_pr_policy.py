"""Tests for the PR policy CI runs before review.

These rules are the part of the gate an agent is most tempted to route
around, so each test pins one way around it: a lowered floor, a silenced
checker, a feature with no test, a PR too big to read.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ci/pr_policy.py"


@pytest.fixture(scope="module")
def policy() -> Any:
    spec = importlib.util.spec_from_file_location("pr_policy", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["pr_policy"] = module
    spec.loader.exec_module(module)
    return module


PYPROJECT = """
[project]
name = "x"
dependencies = ["a"]

[tool.ruff.lint]
select = ["E", "BLE"]

[tool.coverage.report]
fail_under = 90
"""


def _change(policy: Any, path: str, added: int = 1, deleted: int = 0) -> Any:
    return policy.FileChange(path=path, added=added, deleted=deleted)


def _evaluate(policy: Any, **overrides: Any) -> Any:
    arguments: dict[str, Any] = {
        "title": "feat(planner): fit the fallback node to the run budget",
        "labels": set(),
        "changes": [
            _change(policy, "bioagents/core/planner.py"),
            _change(policy, "tests/test_core_planner.py"),
        ],
        "added": [],
        "base_pyproject": PYPROJECT,
        "head_pyproject": PYPROJECT,
    }
    arguments.update(overrides)
    return policy.evaluate(**arguments)


def test_an_ordinary_pr_passes(policy: Any) -> None:
    # Act
    verdict = _evaluate(policy)

    # Assert
    assert verdict.ok, verdict.errors


# -- title ----------------------------------------------------------------


@pytest.mark.parametrize(
    "title",
    [
        "fix: respect the budget",
        "feat(server)!: drop the REST fallback",
        "test(e2e): drive the browser through a run",
        "build(deps): upgrade litellm",
    ],
)
def test_conventional_titles_are_accepted(policy: Any, title: str) -> None:
    assert policy.check_title(title) == []


@pytest.mark.parametrize(
    "title",
    ["Update stuff", "fix:no space", "feature: new thing", "fix: ok", "Fix: capitalised type"],
)
def test_other_titles_are_refused(policy: Any, title: str) -> None:
    assert policy.check_title(title)


def test_a_title_longer_than_a_commit_subject_is_refused(policy: Any) -> None:
    assert policy.check_title("fix: " + "x" * 68)
    assert policy.check_title("fix: " + "x" * 67) == []


# -- size -----------------------------------------------------------------


def test_production_code_over_the_limit_is_refused(policy: Any) -> None:
    # Arrange
    changes = [
        _change(policy, "bioagents/core/agent.py", added=policy.MAX_PRODUCTION_LINES + 1),
        _change(policy, "tests/test_core_agent.py"),
    ]

    # Act
    verdict = _evaluate(policy, changes=changes)

    # Assert
    assert any("production lines" in error for error in verdict.errors)


def test_production_code_at_the_limit_passes(policy: Any) -> None:
    changes = [
        _change(policy, "bioagents/core/agent.py", added=policy.MAX_PRODUCTION_LINES),
        _change(policy, "tests/test_core_agent.py"),
    ]
    assert _evaluate(policy, changes=changes).ok


def test_deleted_lines_count_toward_size(policy: Any) -> None:
    """Rewriting a module is reviewed as a rewrite, not as its net delta."""
    changes = [
        _change(policy, "biokit/chem.py", added=250, deleted=250),
        _change(policy, "tests/test_biokit_chem.py"),
    ]
    assert not _evaluate(policy, changes=changes).ok


def test_tests_count_toward_the_total_but_not_the_production_limit(policy: Any) -> None:
    # Arrange
    big_tests = [
        _change(policy, "bioagents/core/plan.py", added=10),
        _change(policy, "tests/test_core_plan.py", added=policy.MAX_TOTAL_LINES),
    ]
    some_tests = [
        _change(policy, "bioagents/core/plan.py", added=10),
        _change(policy, "tests/test_core_plan.py", added=policy.MAX_TOTAL_LINES - 10),
    ]

    # Act / Assert
    assert any("in all" in e for e in _evaluate(policy, changes=big_tests).errors)
    assert _evaluate(policy, changes=some_tests).ok


def test_lockfiles_and_generated_files_do_not_count(policy: Any) -> None:
    changes = [
        _change(policy, "uv.lock", added=5000),
        _change(policy, "bioagents/sandbox/requirements/coder.lock.txt", added=5000),
        _change(policy, "bioagents/core/biokit_api.txt", added=5000),
        _change(policy, "tests/fixtures/big.json", added=5000),
    ]
    assert _evaluate(policy, changes=changes).ok


def test_the_size_label_lets_a_large_pr_through(policy: Any) -> None:
    changes = [
        _change(policy, "bioagents/core/agent.py", added=5000),
        _change(policy, "tests/test_core_agent.py"),
    ]
    assert _evaluate(policy, changes=changes, labels={policy.LABEL_SIZE}).ok


# -- tests accompany code -------------------------------------------------


def test_code_without_a_test_change_is_refused(policy: Any) -> None:
    verdict = _evaluate(policy, changes=[_change(policy, "biokit/dock.py")])
    assert any("no test did" in error for error in verdict.errors)


def test_a_pure_deletion_of_code_needs_no_new_test(policy: Any) -> None:
    changes = [_change(policy, "biokit/dock.py", added=0, deleted=40)]
    assert _evaluate(policy, changes=changes).ok


def test_docs_and_frontend_changes_need_no_python_test(policy: Any) -> None:
    changes = [_change(policy, "README.md"), _change(policy, "frontend/static/js/app.js")]
    assert _evaluate(policy, changes=changes).ok


def test_a_test_fixture_alone_does_not_count_as_a_test(policy: Any) -> None:
    changes = [_change(policy, "biokit/dock.py"), _change(policy, "tests/fixtures/x.json")]
    assert not _evaluate(policy, changes=changes).ok


def test_the_label_waives_the_test_rule(policy: Any) -> None:
    changes = [_change(policy, "biokit/dock.py")]
    assert _evaluate(policy, changes=changes, labels={policy.LABEL_NO_TESTS}).ok


# -- the gates themselves -------------------------------------------------


def test_lowering_the_coverage_floor_is_refused_even_with_the_label(policy: Any) -> None:
    # Arrange
    lowered = PYPROJECT.replace("fail_under = 90", "fail_under = 80")

    # Act
    verdict = _evaluate(policy, head_pyproject=lowered, labels={policy.LABEL_GATES})

    # Assert
    assert any("floor lowered from 90 to 80" in error for error in verdict.errors)


def test_removing_the_coverage_floor_is_refused(policy: Any) -> None:
    removed = PYPROJECT.replace("fail_under = 90\n", "")
    assert any("floor lowered" in e for e in _evaluate(policy, head_pyproject=removed).errors)


def test_raising_the_coverage_floor_needs_only_the_gate_label(policy: Any) -> None:
    raised = PYPROJECT.replace("fail_under = 90", "fail_under = 92")
    assert not _evaluate(policy, head_pyproject=raised).ok
    assert _evaluate(policy, head_pyproject=raised, labels={policy.LABEL_GATES}).ok


def test_weakening_a_lint_rule_is_flagged(policy: Any) -> None:
    weakened = PYPROJECT.replace('select = ["E", "BLE"]', 'select = ["E"]')
    verdict = _evaluate(policy, head_pyproject=weakened)
    assert any("changes what CI enforces" in error for error in verdict.errors)


def test_adding_a_dependency_is_not_a_gate_change(policy: Any) -> None:
    with_dep = PYPROJECT.replace('dependencies = ["a"]', 'dependencies = ["a", "b"]')
    verdict = _evaluate(
        policy,
        head_pyproject=with_dep,
        changes=[
            _change(policy, "pyproject.toml"),
            _change(policy, "bioagents/core/llm.py"),
            _change(policy, "tests/test_core_llm.py"),
        ],
    )
    assert verdict.ok, verdict.errors


@pytest.mark.parametrize(
    "path",
    [".github/workflows/ci.yml", ".pre-commit-config.yaml", "tests/conftest.py", "scripts/ci/x.py"],
)
def test_editing_a_gate_file_is_flagged(policy: Any, path: str) -> None:
    changes = [_change(policy, path), _change(policy, "tests/test_ci_pr_policy.py")]
    assert not _evaluate(policy, changes=changes).ok
    assert _evaluate(policy, changes=changes, labels={policy.LABEL_GATES}).ok


# -- suppressions ---------------------------------------------------------


def _added(policy: Any, text: str, previous: str = "x = 1", path: str = "biokit/chem.py") -> Any:
    return policy.AddedLine(path=path, number=7, text=text, previous=previous)


@pytest.mark.parametrize(
    "text",
    [
        "    except Exception:  # noqa: BLE001",
        "    value = thing()  # type: ignore[attr-defined]",
        "def helper():  # pragma: no cover",
        "    subprocess.run(cmd)  # nosec B603",
        "@pytest.mark.skip",
        "@pytest.mark.xfail",
        "    pytest.skip()",
    ],
)
def test_an_unexplained_suppression_is_refused(policy: Any, text: str) -> None:
    # Act
    verdict = _evaluate(policy, added=[_added(policy, text)])

    # Assert
    assert any("suppression without a reason" in error for error in verdict.errors)
    assert any("new suppression" in note for note in verdict.notes)


@pytest.mark.parametrize(
    ("text", "previous"),
    [
        ("    except Exception:  # a probe must not fail the run  # noqa: BLE001", "x"),
        ("    except Exception:  # noqa: BLE001 - a probe must not fail the run", "x"),
        ("    value = thing()  # type: ignore[attr-defined]", "    # stubs lag the library"),
        ('@pytest.mark.skip(reason="needs a GPU")', "x"),
        ('@pytest.mark.skipif(not GPU, reason="needs a GPU")', "x"),
    ],
)
def test_an_explained_suppression_is_listed_but_allowed(
    policy: Any, text: str, previous: str
) -> None:
    verdict = _evaluate(policy, added=[_added(policy, text, previous)])
    assert verdict.ok, verdict.errors
    assert verdict.notes


def test_a_directive_quoted_in_a_string_is_data(policy: Any) -> None:
    """This file's own fixtures quote directives; they silence nothing."""
    lines = [
        _added(policy, 'EXAMPLE = "except Exception:  # noqa: BLE001"'),
        _added(policy, "pattern = '@pytest.mark.skip'  # what the detector looks for"),
    ]
    assert _evaluate(policy, added=lines).notes == []


def test_a_directive_after_a_string_still_counts(policy: Any) -> None:
    line = _added(policy, 'value = call("x")  # type: ignore[arg-type]')
    assert not _evaluate(policy, added=[line]).ok


def test_suppressions_outside_python_are_not_policed(policy: Any) -> None:
    line = _added(policy, "`# noqa` silences ruff", path="DEVELOPMENT.md")
    assert _evaluate(policy, added=[line]).ok


def test_the_label_waives_the_reason_but_still_lists_the_suppression(policy: Any) -> None:
    line = _added(policy, "    except Exception:  # noqa: BLE001")
    verdict = _evaluate(policy, added=[line], labels={policy.LABEL_SUPPRESSIONS})
    assert verdict.ok
    assert verdict.notes


# -- reading git output ---------------------------------------------------


def test_numstat_is_parsed_and_binaries_count_as_zero(policy: Any) -> None:
    text = "10\t2\tbioagents/core/plan.py\n-\t-\tfrontend/static/team/a.jpg\n"
    assert policy.parse_numstat(text) == [
        policy.FileChange("bioagents/core/plan.py", 10, 2),
        policy.FileChange("frontend/static/team/a.jpg", 0, 0),
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("biokit/{old.py => new.py}", "biokit/new.py"),
        ("old/name.py => new/name.py", "new/name.py"),
        ("biokit/{ => data}/pdb.py", "biokit/data/pdb.py"),
    ],
)
def test_a_rename_is_counted_under_its_new_name(policy: Any, raw: str, expected: str) -> None:
    assert policy.parse_numstat(f"3\t1\t{raw}\n")[0].path == expected


def test_added_lines_carry_their_number_and_predecessor(policy: Any) -> None:
    # Arrange
    diff = (
        "diff --git a/biokit/chem.py b/biokit/chem.py\n"
        "--- a/biokit/chem.py\n"
        "+++ b/biokit/chem.py\n"
        "@@ -10,2 +10,3 @@ def f():\n"
        "     # why this is safe\n"
        "+    except Exception:  # noqa: BLE001\n"
        "-    old\n"
        "     pass\n"
        "+    tail\n"
    )

    # Act
    added = policy.parse_added_lines(diff)

    # Assert
    assert [(a.number, a.text, a.previous) for a in added] == [
        (11, "    except Exception:  # noqa: BLE001", "    # why this is safe"),
        (13, "    tail", "    pass"),
    ]


def test_a_deleted_file_contributes_no_added_lines(policy: Any) -> None:
    diff = "--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n"
    assert policy.parse_added_lines(diff) == []


def test_an_unparseable_pyproject_is_treated_as_a_gate_change(policy: Any) -> None:
    assert not _evaluate(policy, head_pyproject="[tool.ruff\nbroken").ok


# -- end to end, against a real repository --------------------------------


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        env={"GIT_CONFIG_GLOBAL": "/dev/null", "PATH": "/usr/bin:/bin"},
    )


def test_the_command_reads_a_real_branch(
    policy: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parsing is only as good as the git invocation feeding it."""
    # Arrange
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "ci@example.invalid")
    _git(tmp_path, "config", "user.name", "ci")
    (tmp_path / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (tmp_path / "biokit").mkdir()
    (tmp_path / "biokit/chem.py").write_text("x = 1\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _git(tmp_path, "checkout", "-q", "-b", "feature")
    (tmp_path / "biokit/chem.py").write_text("x = 1\ny = 2  # noqa: F841\n", encoding="utf-8")
    _git(tmp_path, "commit", "-q", "-am", "feat: add y")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    # Act
    status = policy.main(["--base", "main", "--title", "feat(chem): add y"])

    # Assert: no test changed, and the noqa has no reason
    assert status == 1


def test_labels_are_read_from_the_actions_event(
    policy: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = tmp_path / "event.json"
    event.write_text(
        '{"pull_request": {"title": "fix: x y z", "labels": [{"name": "size:approved"}]}}',
        encoding="utf-8",
    )
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    assert policy.event_title_and_labels() == ("fix: x y z", {"size:approved"})


# -- maintainer-only overrides & mandatory owner review -------------------


def test_resolve_label_actors_tracks_latest_label_and_unlabel(policy: Any) -> None:
    events = [
        {"event": "labeled", "label": {"name": "size:approved"}, "actor": {"login": "mert-ergun"}},
        {"event": "unlabeled", "label": {"name": "size:approved"}, "actor": {"login": "alice"}},
        {"event": "labeled", "label": {"name": "size:approved"}, "actor": {"login": "alice"}},
        {"event": "labeled", "label": {"name": "admin:override"}, "actor": {"login": "mert-ergun"}},
    ]
    assert policy.resolve_label_actors(events) == {
        "size:approved": "alice",
        "admin:override": "mert-ergun",
    }


def test_unauthorized_override_label_is_rejected_and_not_honored(policy: Any) -> None:
    """A teammate with write access cannot bypass size or gate checks by adding a label."""
    changes = [
        _change(policy, "bioagents/core/agent.py", added=900),
        _change(policy, "tests/test_core_agent.py"),
    ]
    verdict = _evaluate(
        policy,
        changes=changes,
        labels={policy.LABEL_SIZE},
        label_actors={policy.LABEL_SIZE: "teammate"},
    )
    assert not verdict.ok
    assert any("@teammate" in e and "size:approved" in e for e in verdict.errors)
    assert any("production lines" in e for e in verdict.errors)


def test_maintainer_applied_override_label_is_honored(policy: Any) -> None:
    changes = [
        _change(policy, "bioagents/core/agent.py", added=900),
        _change(policy, "tests/test_core_agent.py"),
    ]
    verdict = _evaluate(
        policy,
        changes=changes,
        labels={policy.LABEL_SIZE, "bug"},
        label_actors={policy.LABEL_SIZE: "Mert-Ergun", "bug": "teammate"},
    )
    assert verdict.ok, verdict.errors


def test_admin_override_by_maintainer_bypasses_all_policy_rules(policy: Any) -> None:
    """@mert-ergun can force-pass large/unconventional/gate-touching PRs via admin:override."""
    lowered = PYPROJECT.replace("fail_under = 90", "fail_under = 50")
    verdict = _evaluate(
        policy,
        title="WIP big refactor",
        changes=[_change(policy, "bioagents/core/agent.py", added=2000)],
        added=[_added(policy, "    except Exception:  # noqa: BLE001")],
        head_pyproject=lowered,
        labels={policy.LABEL_ADMIN_OVERRIDE},
        label_actors={policy.LABEL_ADMIN_OVERRIDE: "mert-ergun"},
        pr_author="mert-ergun",
        head_sha="abc1234",
    )
    assert verdict.ok, verdict.errors
    assert any("admin:override" in n and "@mert-ergun" in n for n in verdict.notes)


def test_admin_override_by_non_maintainer_fails_everything(policy: Any) -> None:
    verdict = _evaluate(
        policy,
        title="WIP",
        changes=[_change(policy, "bioagents/core/agent.py", added=2000)],
        labels={policy.LABEL_ADMIN_OVERRIDE},
        label_actors={policy.LABEL_ADMIN_OVERRIDE: "teammate"},
        pr_author="teammate",
        head_sha="abc1234",
    )
    assert not verdict.ok
    assert any("admin:override" in e and "@teammate" in e for e in verdict.errors)
    assert any("production lines" in e for e in verdict.errors)
    assert any("requires approval from @mert-ergun" in e for e in verdict.errors)


def test_maintainer_own_pr_needs_no_self_approval(policy: Any) -> None:
    verdict = _evaluate(policy, pr_author="mert-ergun", head_sha="deadbeef", reviews=[])
    assert verdict.ok, verdict.errors


def test_non_maintainer_pr_requires_owner_approval_on_head_sha(policy: Any) -> None:
    # No reviews at all -> rejected.
    v_none = _evaluate(policy, pr_author="alice", head_sha="aaaa111", reviews=[])
    assert any("requires approval from @mert-ergun" in e for e in v_none.errors)

    # Approval from another collaborator does not satisfy owner review.
    v_other = _evaluate(
        policy,
        pr_author="alice",
        head_sha="aaaa111",
        reviews=[{"user": {"login": "bob"}, "state": "APPROVED", "commit_id": "aaaa111"}],
    )
    assert any("requires approval from @mert-ergun" in e for e in v_other.errors)

    # Plain comment from maintainer is not an approval.
    v_comment = _evaluate(
        policy,
        pr_author="alice",
        head_sha="aaaa111",
        reviews=[{"user": {"login": "mert-ergun"}, "state": "COMMENTED", "commit_id": "aaaa111"}],
    )
    assert any("requires approval from @mert-ergun" in e for e in v_comment.errors)

    # Approval on an earlier commit is stale after a new push.
    v_stale = _evaluate(
        policy,
        pr_author="alice",
        head_sha="bbbb222",
        reviews=[{"user": {"login": "mert-ergun"}, "state": "APPROVED", "commit_id": "aaaa111"}],
    )
    assert any("stale" in e for e in v_stale.errors)

    # Changes requested after earlier approval blocks the PR.
    v_changes = _evaluate(
        policy,
        pr_author="alice",
        head_sha="bbbb222",
        reviews=[
            {"user": {"login": "mert-ergun"}, "state": "APPROVED", "commit_id": "aaaa111"},
            {"user": {"login": "mert-ergun"}, "state": "CHANGES_REQUESTED", "commit_id": "bbbb222"},
        ],
    )
    assert any("requested changes" in e for e in v_changes.errors)

    # Approval on current head SHA (even with a later comment) passes.
    v_ok = _evaluate(
        policy,
        pr_author="alice",
        head_sha="bbbb222",
        reviews=[
            {"user": {"login": "mert-ergun"}, "state": "APPROVED", "commit_id": "bbbb222"},
            {"user": {"login": "mert-ergun"}, "state": "COMMENTED", "commit_id": "bbbb222"},
        ],
    )
    assert v_ok.ok, v_ok.errors


def test_auto_request_owner_reviewer_only_for_unapproved_non_maintainer_prs(
    policy: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    posted: list[tuple[str, int, list[str]]] = []

    def fake_post(repo: str, pr_number: int, reviewers: list[str], token: str) -> list[str]:
        posted.append((repo, pr_number, reviewers))
        return reviewers

    monkeypatch.setattr(policy, "_post_review_request", fake_post)

    # Non-maintainer PR without maintainer requested -> requests mert-ergun.
    ctx_other = policy.PullRequestContext(
        number=42, author="alice", head_sha="aaaa111", requested_reviewers=set()
    )
    assert policy.ensure_owner_reviewer_requested("org/repo", ctx_other, [], "tok") == [
        "mert-ergun"
    ]
    assert posted == [("org/repo", 42, ["mert-ergun"])]

    # Already requested -> no duplicate POST.
    posted.clear()
    ctx_requested = policy.PullRequestContext(
        number=42, author="alice", head_sha="aaaa111", requested_reviewers={"mert-ergun"}
    )
    assert policy.ensure_owner_reviewer_requested("org/repo", ctx_requested, [], "tok") == []
    assert posted == []

    # Maintainer's own PR -> never self-requested.
    ctx_own = policy.PullRequestContext(
        number=43, author="mert-ergun", head_sha="aaaa111", requested_reviewers=set()
    )
    assert policy.ensure_owner_reviewer_requested("org/repo", ctx_own, [], "tok") == []
    assert posted == []

    # Already approved on head -> no re-request.
    reviews = [{"user": {"login": "mert-ergun"}, "state": "APPROVED", "commit_id": "aaaa111"}]
    assert policy.ensure_owner_reviewer_requested("org/repo", ctx_other, reviews, "tok") == []
    assert posted == []


def test_check_admin_override_mode_verifies_actor_and_writes_github_output(
    policy: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = tmp_path / "event.json"
    event.write_text(
        '{"pull_request": {"number": 7, "labels": [{"name": "admin:override"}]}}',
        encoding="utf-8",
    )
    gh_out = tmp_path / "gh_output.txt"
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")

    # Verified maintainer -> true.
    monkeypatch.setattr(
        policy, "fetch_pr_audit_data", lambda r, n, t: ({"admin:override": "mert-ergun"}, [])
    )
    assert policy.main(["--check-admin-override"]) == 0
    assert "admin_override=true\n" in gh_out.read_text(encoding="utf-8")

    # Non-maintainer actor -> false.
    gh_out.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        policy, "fetch_pr_audit_data", lambda r, n, t: ({"admin:override": "alice"}, [])
    )
    assert policy.main(["--check-admin-override"]) == 0
    assert "admin_override=false\n" in gh_out.read_text(encoding="utf-8")

    # Label added AFTER push (absent from frozen event payload) -> still verified live.
    event.write_text('{"pull_request": {"number": 7, "labels": []}}', encoding="utf-8")
    gh_out.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        policy, "fetch_pr_audit_data", lambda r, n, t: ({"admin:override": "mert-ergun"}, [])
    )
    assert policy.main(["--check-admin-override"]) == 0
    assert "admin_override=true\n" in gh_out.read_text(encoding="utf-8")


def test_non_utf8_bytes_in_legacy_diff_do_not_crash_policy(
    policy: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleting a legacy Latin-1 file in a rewrite PR must not raise UnicodeDecodeError."""
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "ci@example.invalid")
    _git(tmp_path, "config", "user.name", "ci")
    (tmp_path / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (tmp_path / "legacy.txt").write_bytes(b"caf\xe9 \xe2\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _git(tmp_path, "checkout", "-q", "-b", "rewrite")
    (tmp_path / "legacy.txt").unlink()
    _git(tmp_path, "commit", "-q", "-am", "chore: drop legacy file")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    assert policy.main(["--base", "main", "--title", "chore: drop legacy file"]) == 0

"""Unit tests for the pure logic of ``scripts/mutation_gate.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# scripts/ is not an installed package; import it by path like tests/test_export_run.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import mutation_gate as gate


class TestChangedFileFiltering:
    """Only non-__init__ Python files under bioagents/ and biokit/ enter the gate."""

    def test_keeps_only_python_sources_under_bioagents_and_biokit(self) -> None:
        raw = [
            "bioagents/core/env.py",
            "bioagents/core/__init__.py",
            "biokit/chem.py",
            "biokit/__init__.py",
            "tests/test_core_env.py",
            "scripts/mutation_gate.py",
            "bioagents/core/biokit_api.txt",
            "README.md",
            "./bioagents/core/env.py",
        ]

        assert gate.filter_source_files(raw) == ["bioagents/core/env.py", "biokit/chem.py"]

    def test_parses_unified_zero_diff_into_changed_line_numbers(self) -> None:
        diff = "\n".join(
            [
                "diff --git a/bioagents/core/env.py b/bioagents/core/env.py",
                "--- a/bioagents/core/env.py",
                "+++ b/bioagents/core/env.py",
                "@@ -10,0 +11,3 @@ def foo():",
                "+a = 1",
                "+b = 2",
                "+c = 3",
                "@@ -20 +23 @@ def bar():",
                "-old",
                "+new",
                "@@ -30,2 +33,0 @@ def baz():",
                "-deleted1",
                "-deleted2",
                "diff --git a/bioagents/core/old.py b/bioagents/core/old.py",
                "--- a/bioagents/core/old.py",
                "+++ /dev/null",
                "@@ -1,5 +0,0 @@",
                "-gone",
            ]
        )

        parsed = gate.parse_changed_lines(diff)

        assert parsed == {"bioagents/core/env.py": {11, 12, 13, 23}}

    def test_selects_only_mutants_overlapping_changed_lines(self) -> None:
        spans = {
            "m_before": (1, 10),
            "m_touch_start": (10, 12),
            "m_inside": (12, 12),
            "m_multiline": (15, 25),
            "m_after": (30, 35),
        }

        assert gate.select_mutants_for_lines(spans, {11, 20}) == [
            "m_multiline",
            "m_touch_start",
        ]
        assert gate.select_mutants_for_lines(spans, set()) == []
        assert gate.select_mutants_for_lines(spans, None) == sorted(spans)


class TestScoreAndThresholdDecision:
    """Score computation and per-file pass/fail gating."""

    def test_computes_score_counting_killed_and_timeout_as_caught(self) -> None:
        # mutmut exit codes: 1=killed, 0=survived, 33=no tests, 36=timeout
        exit_codes = {
            "m1": 1,
            "m2": 1,
            "m3": 36,
            "m4": 0,
            "m5": 33,
        }

        score = gate.compute_file_score("bioagents/core/env.py", exit_codes)

        assert score.total == 5
        assert score.killed == 2
        assert score.timeout == 1
        assert score.survived == 1
        assert score.no_tests == 1
        assert score.score == pytest.approx(60.0)
        assert score.surviving_keys == ("m4", "m5")

    def test_restricts_score_computation_to_requested_keys(self) -> None:
        exit_codes = {"m1": 1, "m2": 0, "m3": 1}

        score = gate.compute_file_score("bioagents/core/env.py", exit_codes, keys=["m1", "m3"])

        assert score.total == 2
        assert score.score == pytest.approx(100.0)

    def test_zero_mutant_file_scores_100_and_does_not_fail_gate(self) -> None:
        empty = gate.FileMutationScore(
            path="bioagents/core/env.py", total=0, killed=0, timeout=0, survived=0, no_tests=0
        )
        assert empty.score == 100.0
        assert gate.evaluate_gate([empty], threshold=85.0) is True

    def test_gate_fails_if_any_single_file_is_below_threshold(self) -> None:
        strong = gate.FileMutationScore(
            path="bioagents/core/a.py", total=100, killed=98, timeout=0, survived=2, no_tests=0
        )
        weak = gate.FileMutationScore(
            path="bioagents/core/b.py", total=10, killed=8, timeout=0, survived=2, no_tests=0
        )
        exact = gate.FileMutationScore(
            path="bioagents/core/c.py", total=20, killed=17, timeout=0, survived=3, no_tests=0
        )

        # Average across strong + weak is 96%, yet the gate enforces per-file thresholds.
        assert gate.evaluate_gate([strong, weak], threshold=85.0) is False
        assert gate.evaluate_gate([strong, exact], threshold=85.0) is True

    def test_table_formats_pass_fail_and_skip_statuses(self) -> None:
        rows = [
            gate.FileMutationScore("bioagents/core/a.py", 10, 9, 0, 1, 0),
            gate.FileMutationScore("bioagents/core/b.py", 10, 7, 0, 3, 0),
            gate.FileMutationScore("bioagents/core/c.py", 0, 0, 0, 0, 0),
        ]

        table = gate.format_report_table(rows, threshold=85.0)

        assert "PASS" in table
        assert "FAIL (< 85.0%)" in table
        assert "SKIP (0 mutants)" in table
        assert "TOTAL" in table


class TestTestSelectionAndCli:
    def test_maps_changed_packages_to_targeted_test_files(self, tmp_path: Path) -> None:
        for name in ("test_core_env.py", "test_core_llm.py", "test_biokit_chem.py"):
            (tmp_path / name).write_text("", encoding="utf-8")

        assert gate.select_test_files(["bioagents/core/env.py"], tests_dir=tmp_path) == [
            (tmp_path / "test_core_env.py").as_posix(),
            (tmp_path / "test_core_llm.py").as_posix(),
        ]
        assert gate.select_test_files(["biokit/chem.py"], tests_dir=tmp_path) == [
            (tmp_path / "test_biokit_chem.py").as_posix()
        ]
        # Unknown package falls back to the full test directory.
        assert gate.select_test_files(["bioagents/unknown/x.py"], tests_dir=tmp_path) == [
            tmp_path.as_posix()
        ]

    def test_exits_zero_with_message_when_no_python_source_changed(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(gate, "_git_diff_against", lambda base: "")

        rc = gate.main(["--base", "origin/main", "--threshold", "85"])

        assert rc == 0
        assert "No changed Python source files" in capsys.readouterr().out

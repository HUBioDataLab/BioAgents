"""Tests for the reviewer bundle exporter.

The exporter exists to be sent to someone outside the project, which is
the whole reason its secret scan is tested harder than its formatting: a
wrong column in a table wastes a reader's minute, and a leaked key is
not recoverable by apologising.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "export_run.py"


def _module() -> Any:
    spec = importlib.util.spec_from_file_location("export_run", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["export_run"] = module
    spec.loader.exec_module(module)
    return module


export_run = _module()


class TestTheBundleIsCheckedBeforeItIsSent:
    """The scan is the last thing between a key and someone's inbox."""

    @pytest.mark.parametrize(
        "secret",
        [
            "sk-or-v1-" + "a" * 32,
            "sk-" + "b" * 40,
            "AIza" + "c" * 35,
        ],
    )
    def test_an_api_key_shaped_string_is_found(self, tmp_path: Path, secret: str) -> None:
        (tmp_path / "notes.md").write_text(f"the key was {secret} in the log")

        assert export_run.scan_for_secrets(tmp_path) == [tmp_path / "notes.md"]

    def test_ordinary_scientific_text_is_not_a_secret(self, tmp_path: Path) -> None:
        # A false positive here blocks a bundle for no reason, and the
        # next person turns the check off.
        (tmp_path / "result.csv").write_text(
            "chembl_id,smiles,score\nCHEMBL5404104,NC1(C(=O)NC(CCO)c2ccc(Cl)cc2)CCN,-9.4\n"
        )

        assert export_run.scan_for_secrets(tmp_path) == []

    def test_a_binary_file_is_not_read_as_text(self, tmp_path: Path) -> None:
        (tmp_path / "model.pt").write_bytes(b"\x80\x02\x95" + b"\xff" * 64)

        assert export_run.scan_for_secrets(tmp_path) == []

    def test_the_exporter_refuses_a_bundle_that_would_leak(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        run = tmp_path / "run" / "task1"
        run.mkdir(parents=True)
        (run / "run.json").write_text(
            '{"results": [{"use_case_id": "task1", "use_case_name": "T",'
            ' "prompt": "do it", "raw_output": "the key is sk-' + "d" * 40 + '",'
            ' "workflow_completed": true, "execution_time": 1, "agent_steps": []}]}'
        )
        out = tmp_path / "bundle"

        code = export_run.main([str(tmp_path / "run"), "--out", str(out), "--no-files"])

        assert code == 2
        assert "REFUSING" in capsys.readouterr().err


class TestWhatAReviewerIsGiven:
    def _case(self, **over: Any) -> dict[str, Any]:
        case = {
            "use_case_id": "task1",
            "use_case_name": "RMSD",
            "prompt": "compute the rmsd",
            "raw_output": "the answer is 0.98 A",
            "workflow_completed": True,
            "execution_time": 272,
            "missing_deliverables": [],
            "agent_steps": [
                {"agent": "structure", "internal_steps": [{"code": "pose_rmsd(a, b)"}]}
            ],
        }
        case.update(over)
        return case

    def test_the_question_the_answer_and_the_method_are_all_there(self) -> None:
        page = export_run.render_case(self._case(), None, 1)

        assert "compute the rmsd" in page  # what was asked
        assert "the answer is 0.98 A" in page  # what it answered
        assert "pose_rmsd(a, b)" in page  # how it computed that

    def test_an_incomplete_case_says_so_and_names_what_is_missing(self) -> None:
        page = export_run.render_case(
            self._case(workflow_completed=False, missing_deliverables=["hits.json"]), None, 1
        )

        assert "INCOMPLETE" in page
        assert "hits.json" in page

    def test_the_newest_artifact_directory_wins(self, tmp_path: Path) -> None:
        # Re-running a case leaves the older directory in place.
        for stamp in ("task1-20261201-000000", "task1-20261207-000000"):
            (tmp_path / "runid" / stamp).mkdir(parents=True)

        found = export_run.find_artifacts(tmp_path, "task1")

        assert found is not None
        assert found.name == "task1-20261207-000000"

    def test_a_case_with_no_artifacts_is_not_an_error(self, tmp_path: Path) -> None:
        assert export_run.find_artifacts(tmp_path, "task1") is None

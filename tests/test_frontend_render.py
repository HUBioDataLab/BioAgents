"""The client's rendering helpers, run rather than read.

`frontend/static/js/render.js` builds HTML out of strings a model wrote: the
code it highlights and the results it lays out both come from the agent, so
every path through it has to escape before it marks up. Parsing the file as
text would pin the shape of the code; running it pins what it does, which is
the thing that matters when the input is adversarial.

Node is used directly, with no package.json and no test framework, because
the module is deliberately dependency-free and the alternative is a
JavaScript toolchain in a Python repository for six functions.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

RENDER_JS = Path(__file__).resolve().parents[1] / "frontend/static/js/render.js"
APP_JS = Path(__file__).resolve().parents[1] / "frontend/static/js/app.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def call(function: str, *args: Any) -> str:
    """Call one exported function in node and return what it produced."""
    script = (
        f"const m = require({json.dumps(str(RENDER_JS))});\n"
        f"const args = JSON.parse(process.argv[1]);\n"
        f"process.stdout.write(String(m[{json.dumps(function)}](...args)));\n"
    )
    done = subprocess.run(
        ["node", "-e", script, json.dumps(list(args))],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


class TestNothingAModelWroteBecomesMarkup:
    """The code and the results are the model's output, not ours."""

    def test_a_script_tag_in_code_is_escaped(self) -> None:
        # Act
        html = call("highlightPython", "x = '<script>alert(1)</script>'")

        # Assert
        assert "<script>" not in html
        assert "&lt;script&gt;" in html

    def test_a_script_tag_in_a_result_value_is_escaped(self) -> None:
        # Act
        html = call("renderResultTable", {"note": "<img src=x onerror=alert(1)>"})

        # Assert
        assert "<img" not in html
        assert "&lt;img" in html

    def test_a_script_tag_in_a_result_key_is_escaped(self) -> None:
        # Keys come from the model too: it chose them in final_answer(...).
        html = call("renderResultTable", {"<b>k</b>": "v"})
        assert "<b>" not in html

    def test_a_nested_structure_is_escaped_too(self) -> None:
        html = call("renderResultTable", {"files": ["<script>x</script>"]})
        assert "<script>" not in html

    def test_only_http_links_are_made_clickable(self) -> None:
        # A javascript: URL that became an anchor would be a click away from
        # running; it is rendered as the text it is.
        html = call("renderResultTable", {"source": "javascript:alert(1)"})
        assert "<a " not in html
        assert "javascript:alert(1)" in html.replace("&#39;", "'")

    def test_a_real_url_is_a_link_that_cannot_reach_back(self) -> None:
        html = call("renderResultTable", {"source": "https://alphafold.ebi.ac.uk/files/x.pdb"})
        assert 'rel="noopener noreferrer"' in html
        assert 'target="_blank"' in html


class TestCodeIsReadable:
    """One flat colour for ninety lines of pandas is a wall, not code."""

    def test_keywords_strings_and_comments_are_told_apart(self) -> None:
        # Act
        html = call("highlightPython", "# fetch\nfor x in range(3):\n    s = 'hi'\n")

        # Assert
        assert "tok-com" in html
        assert "tok-kw" in html
        assert "tok-str" in html
        assert "tok-num" in html

    def test_a_hash_inside_a_string_is_not_a_comment(self) -> None:
        html = call("highlightPython", "s = 'not # a comment'")
        assert "tok-com" not in html

    def test_a_docstring_does_not_end_at_its_first_quote(self) -> None:
        # Act
        html = call("highlightPython", '"""one\ntwo"""\nx = 1\n')

        # Assert: the assignment after it is still live code, not string.
        assert html.count('<span class="tok-str">') == 1
        assert "tok-num" in html

    def test_the_code_survives_highlighting_unchanged(self) -> None:
        # Arrange: strip the markup back out and the source must return.
        source = "def f(a, b=2):\n    # add\n    return a + b  # done\n"

        # Act
        import re

        plain = re.sub(r"<[^>]+>", "", call("highlightPython", source))
        restored = (
            plain.replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", '"')
            .replace("&#39;", "'")
            .replace("&amp;", "&")
        )

        # Assert
        assert restored == source


class TestSizesAndTimesAreReadable:
    def test_bytes_become_something_anyone_pictures(self) -> None:
        assert "248.4 KB" in call("renderResultTable", {"size_bytes": 254339})

    def test_a_count_is_not_mistaken_for_a_size(self) -> None:
        html = call("renderResultTable", {"residues": 254339})
        assert "KB" not in html
        assert "254339" in html

    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(9, "9s"), (59, "59s"), (60, "1m 00s"), (94.2, "1m 34s"), (3600, "1h 00m")],
    )
    def test_durations_read_as_durations(self, seconds: float, expected: str) -> None:
        assert call("formatDuration", seconds) == expected


def test_an_empty_result_renders_nothing_at_all() -> None:
    assert call("renderResultTable", {}) == ""


def run_app_script(body: str, payload: Any) -> Any:
    """Execute *body* against the real `frontend/static/js/app.js` in Node.

    Provides only the minimal browser globals `app.js` touches on load and
    during artifact operations, returning whatever JSON *body* emits.
    """
    harness = f"""
const fs = require('fs');
const vm = require('vm');

function makeElement(tag) {{
    const el = {{
        tagName: String(tag || 'div').toUpperCase(),
        className: '',
        dataset: {{}},
        style: {{}},
        children: [],
        _innerHTML: '',
        _textContent: '',
        appendChild(child) {{ this.children.push(child); return child; }},
        remove() {{}},
        addEventListener() {{}},
        querySelector() {{ return null; }},
        querySelectorAll() {{ return []; }},
        get textContent() {{ return this._textContent; }},
        set textContent(v) {{
            this._textContent = String(v ?? '');
            this._innerHTML = this._textContent
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;')
                .replace(/'/g, '&#39;');
        }},
        get innerHTML() {{ return this._innerHTML; }},
        set innerHTML(v) {{ this._innerHTML = String(v ?? ''); }},
    }};
    return el;
}}

const storage = new Map();
const appendedModals = [];
const fetchCalls = [];
const payload = JSON.parse(process.argv[1]);

const doc = {{
    head: makeElement('head'),
    body: {{
        appendChild(el) {{ appendedModals.push(el); return el; }},
    }},
    addEventListener() {{}},
    createElement: makeElement,
    getElementById() {{ return null; }},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
}};

const win = {{
    location: {{ protocol: 'http:', origin: 'http://localhost:8000', host: 'localhost:8000' }},
    addEventListener() {{}},
}};

const ctx = {{
    window: win,
    document: doc,
    localStorage: {{
        getItem: (k) => storage.has(k) ? storage.get(k) : null,
        setItem: (k, v) => storage.set(k, String(v)),
    }},
    navigator: {{ userAgent: 'node-test' }},
    screen: {{ width: 1280, height: 720 }},
    URLSearchParams,
    console,
    setTimeout,
    clearTimeout,
    Date,
    Math,
    JSON,
    Map,
    Set,
    Promise,
    Error,
    fetch: (url) => {{
        fetchCalls.push(url);
        const text = (payload.files && payload.files[url]) ?? payload.defaultText ?? '';
        return Promise.resolve({{ ok: true, status: 200, text: () => Promise.resolve(text) }});
    }},
}};

vm.createContext(ctx);
vm.runInContext(fs.readFileSync({json.dumps(str(APP_JS))}, 'utf8'), ctx);
const state = win.BioAgents.state;
state.currentSessionId = payload.sessionId || 'sess-1';

(async () => {{
{body}
}})().then(
    (result) => process.stdout.write(JSON.stringify(result)),
    (err) => {{ console.error(err); process.exit(1); }},
);
"""
    done = subprocess.run(
        ["node", "-e", harness, json.dumps(payload)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


class TestArtifactDeduplication:
    """Distinct PDB files must never be collapsed by a loose filename regex."""

    def test_distinct_pdb_files_sharing_a_word_prefix_are_both_kept(self) -> None:
        # Arrange: receptor_raw / receptor_clean share "RECEPT", insulin_A / insulin_B share "INSULI".
        artifacts = [
            {"name": "receptor_raw.pdb", "path": "receptor_raw.pdb", "type": "pdb", "size": 100},
            {"name": "receptor_clean.pdb", "path": "receptor_clean.pdb", "type": "pdb", "size": 95},
            {"name": "insulin_A.pdb", "path": "insulin_A.pdb", "type": "pdb", "size": 80},
            {"name": "insulin_B.pdb", "path": "insulin_B.pdb", "type": "pdb", "size": 82},
        ]

        # Act
        names = run_app_script(
            """
            state.currentPdbContent = 'ATOM';
            for (const a of payload.artifacts) ctx.addArtifact(a);
            return state.artifacts.map(a => a.name);
            """,
            {"artifacts": artifacts},
        )

        # Assert
        assert names == [
            "receptor_raw.pdb",
            "receptor_clean.pdb",
            "insulin_A.pdb",
            "insulin_B.pdb",
        ]

    def test_exact_duplicate_path_is_dropped_while_different_subdirs_stay(self) -> None:
        # Arrange
        artifacts = [
            {"name": "pose.pdb", "path": "run1/pose.pdb", "type": "pdb", "size": 100},
            {"name": "pose.pdb", "path": "run1/pose.pdb", "type": "pdb", "size": 100},
            {"name": "pose.pdb", "path": "run2/pose.pdb", "type": "pdb", "size": 110},
        ]

        # Act
        paths = run_app_script(
            """
            state.currentPdbContent = 'ATOM';
            for (const a of payload.artifacts) ctx.addArtifact(a);
            return state.artifacts.map(a => a.path);
            """,
            {"artifacts": artifacts},
        )

        # Assert
        assert paths == ["run1/pose.pdb", "run2/pose.pdb"]

    def test_artifacts_without_paths_deduplicate_by_exact_name_only(self) -> None:
        # Arrange
        artifacts = [
            {"name": "insulin_A.pdb", "type": "pdb", "size": 80},
            {"name": "insulin_B.pdb", "type": "pdb", "size": 82},
            {"name": "insulin_A.pdb", "type": "pdb", "size": 80},
        ]

        # Act
        names = run_app_script(
            """
            state.currentPdbContent = 'ATOM';
            for (const a of payload.artifacts) ctx.addArtifact(a);
            return state.artifacts.map(a => a.name);
            """,
            {"artifacts": artifacts},
        )

        # Assert
        assert names == ["insulin_A.pdb", "insulin_B.pdb"]


class TestBioAndChemArtifactPreview:
    """Clicking chemistry and sequence text files fetches and renders their contents."""

    @pytest.mark.parametrize(
        ("filename", "content", "expected_label"),
        [
            ("aspirin.smiles", "CC(=O)Oc1ccccc1C(=O)O aspirin\n", "SMILES"),
            ("ligands.smi", "CCO ethanol\n", "SMILES"),
            ("ibuprofen.sdf", "ibuprofen\n  RDKit          2D\n", "Molecule"),
            ("p53_sequence.fasta", ">P04637\nMEEPQSDPSV\n", "Sequence"),
            ("docked.pdbqt", "ATOM      1  C   LIG A   1\n", "Docking Structure"),
        ],
    )
    def test_preview_artifact_fetches_and_renders_bio_chem_text_files(
        self, filename: str, content: str, expected_label: str
    ) -> None:
        # Act
        result = run_app_script(
            """
            ctx.previewArtifact(payload.artifact);
            await new Promise(r => setImmediate(r));
            await new Promise(r => setImmediate(r));
            return {
                fetchCalls,
                modals: appendedModals.map(m => m.innerHTML),
            };
            """,
            {
                "artifact": {
                    "name": filename,
                    "path": filename,
                    "type": "text",
                    "size": len(content),
                },
                "defaultText": content,
            },
        )

        # Assert
        assert len(result["fetchCalls"]) == 1
        assert f"path={filename}" in result["fetchCalls"][0]
        assert len(result["modals"]) == 1
        modal_html = result["modals"][0]
        assert "No preview available" not in modal_html
        assert expected_label in modal_html
        assert content.strip().splitlines()[0].replace(">", "&gt;") in modal_html

    def test_unpreviewable_binary_artifact_shows_no_preview_available(self) -> None:
        # Act
        result = run_app_script(
            """
            ctx.previewArtifact(payload.artifact);
            await new Promise(r => setImmediate(r));
            return {
                fetchCalls,
                modals: appendedModals.map(m => m.innerHTML),
            };
            """,
            {
                "artifact": {
                    "name": "weights.pt",
                    "path": "weights.pt",
                    "type": "model",
                    "size": 4096,
                },
            },
        )

        # Assert
        assert result["fetchCalls"] == []
        assert len(result["modals"]) == 1
        assert "No preview available" in result["modals"][0]

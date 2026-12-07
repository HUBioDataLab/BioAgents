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

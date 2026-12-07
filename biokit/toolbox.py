"""A library the agents extend themselves.

A harness specialised for one field should get better at that field as it
works. The benchmark's ESM node called one real biokit function and then
wrote forty lines around it to turn a matrix into a tidy table -- correct,
competent, and rewritten from nothing on every run, at output-token prices,
which are wall-clock prices.

So an agent can publish what it worked out. The gate is the whole design: a
tool nobody checked is worse than no tool, because it is advertised in the
next run's prompt as something that works. A tool is published only if it
compiles, carries a test, and that test passes in a *fresh interpreter* --
which is what catches the usual failure, a function that works only in the
cell where ``df`` and ``scorer`` happen to exist.

Published tools live in a directory on the host, mounted into the sandbox
and importable as ``toolbox.<name>``, so they survive the container they
were written in.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import keyword
import logging
import os
import shutil
import subprocess  # nosec B404 - the test runs in the sandbox, deliberately
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

logger = logging.getLogger(__name__)

#: Where published tools live on the host. Mounted into the sandbox.
DEFAULT_ROOT = Path.home() / ".cache" / "bioagents" / "toolbox"

#: How long a candidate's test may run. Generous for a unit test, short
#: enough that a tool with an accidental download cannot stall a node.
TEST_TIMEOUT_SEC = 120.0

#: Names a tool may not take, because an agent importing ``toolbox.chem``
#: expecting the real thing would get something else entirely.
RESERVED = frozenset(
    {"chem", "struct", "dock", "esm", "fold", "data", "toolbox", "biokit", "test", "tests"}
)

_PACKAGE_DOC = '"""Tools the agents wrote and verified. See biokit.toolbox."""\n'


@dataclass(frozen=True)
class Published:
    """What happened to a candidate, in terms the agent can act on."""

    name: str
    published: bool
    detail: str = ""

    def __str__(self) -> str:
        verdict = "published" if self.published else "rejected"
        return f"{self.name}: {verdict}{': ' + self.detail if self.detail else ''}"


def root() -> Path:
    """The toolbox directory, read from the environment at call time."""
    return Path(os.environ.get("BIOAGENTS_TOOLBOX") or DEFAULT_ROOT)


def forget() -> None:
    """Drop cached imports of published tools. For tests and for a reload."""
    for name in [n for n in sys.modules if n == "toolbox" or n.startswith("toolbox.")]:
        del sys.modules[name]
    importlib.invalidate_caches()


def _ensure_package() -> Path:
    directory = root()
    directory.mkdir(parents=True, exist_ok=True)
    init = directory / "__init__.py"
    if not init.exists():
        init.write_text(_PACKAGE_DOC, encoding="utf-8")
    parent = str(directory.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    return directory


def names() -> tuple[str, ...]:
    """Every published tool, in a stable order."""
    directory = root()
    if not directory.is_dir():
        return ()
    return tuple(
        sorted(
            path.stem
            for path in directory.glob("*.py")
            # A tool's test lives beside it but is not itself a capability:
            # listed as one it would be advertised in the agent's prompt.
            if path.stem != "__init__" and not path.stem.startswith("test_")
        )
    )


def load(name: str) -> ModuleType:
    """Import a published tool."""
    _ensure_package()
    return importlib.import_module(f"toolbox.{name}")


def _rejected(name: str, detail: str) -> Published:
    logger.info("toolbox rejected %s: %s", name, detail)
    return Published(name=name, published=False, detail=detail)


def _check_name(name: str) -> str:
    if not name.isidentifier() or keyword.iskeyword(name):
        return f"{name!r} is not a usable module name. Use lower_case_with_underscores."
    if name.startswith("_"):
        return "a tool name may not start with an underscore"
    if name in RESERVED:
        return f"{name!r} is taken by biokit; pick a name that says what the tool does"
    return ""


def _compiles(source: str, label: str) -> str:
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return f"the {label} has a syntax error: {exc.msg} (line {exc.lineno})"
    return ""


#: Runs a candidate's test with nothing but the standard library. pytest is
#: not installed in every sandbox venv, and a gate that needs a dependency
#: the agent's environment may lack is a gate that fails for the wrong
#: reason -- it rejected a perfectly good tool once already.
_RUNNER = """\
import importlib.util, sys
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location("candidate_test", sys.argv[2])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
tests = [v for k, v in vars(module).items() if k.startswith("test_") and callable(v)]
if not tests:
    sys.exit("the test file defines no test_* function")
for test in tests:
    test()
print("%d test(s) passed" % len(tests))
"""


def _run_test(name: str, source: str, test: str) -> str:
    """Run *test* against *source* in a fresh interpreter. '' means it passed.

    A separate process is the point. A tool that silently depends on the
    notebook it was written in passes in that notebook and nowhere else.
    """
    with tempfile.TemporaryDirectory() as workspace:
        package = Path(workspace) / "toolbox"
        package.mkdir()
        (package / "__init__.py").write_text(_PACKAGE_DOC, encoding="utf-8")
        (package / f"{name}.py").write_text(source, encoding="utf-8")
        test_file = Path(workspace) / f"test_{name}.py"
        test_file.write_text(test, encoding="utf-8")
        runner = Path(workspace) / "_run_candidate.py"
        runner.write_text(_RUNNER, encoding="utf-8")
        try:
            finished = subprocess.run(  # nosec B603 - fixed argv, sandboxed
                [sys.executable, "-I", str(runner), workspace, str(test_file)],
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=TEST_TIMEOUT_SEC,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"the test did not finish in {TEST_TIMEOUT_SEC:.0f}s"
        if finished.returncode != 0:
            return "the test failed:\n" + (finished.stderr or finished.stdout)[-1500:]
    return ""


def publish(name: str, source: str, test: str) -> Published:
    """Add a tool to the library, if it earns its place.

    Args:
        name: Module name. The tool is importable as ``toolbox.<name>``.
        source: The module's code. It must stand alone: no reference to
            anything defined in the cell that wrote it.
        test: A pytest module that imports from ``toolbox.<name>`` and
            exercises it. Without one the tool is refused.

    Returns:
        What happened, and when it did not happen, why.
    """
    for problem in (_check_name(name), _compiles(source, "tool"), _compiles(test, "test")):
        if problem:
            return _rejected(name, problem)
    if not test.strip():
        return _rejected(name, "a tool needs a test that exercises it; none was given")
    if f"toolbox.{name}" not in test:
        return _rejected(name, f"the test must import from toolbox.{name}, so it tests the tool")

    failure = _run_test(name, source, test)
    if failure:
        return _rejected(name, failure)

    directory = _ensure_package()
    (directory / f"{name}.py").write_text(source, encoding="utf-8")
    (directory / f"test_{name}.py").write_text(test, encoding="utf-8")
    forget()
    logger.info("toolbox published %s", name)
    return Published(name=name, published=True)


def remove(name: str) -> bool:
    """Delete a published tool. Returns whether there was one."""
    directory = root()
    tool = directory / f"{name}.py"
    if not tool.exists():
        return False
    tool.unlink()
    (directory / f"test_{name}.py").unlink(missing_ok=True)
    shutil.rmtree(directory / "__pycache__", ignore_errors=True)
    forget()
    return True


def reference() -> str:
    """The published tools and their signatures, for the agent's prompt.

    Empty when nothing has been published, so a fresh install says nothing
    rather than advertising an empty shelf.
    """
    lines: list[str] = []
    for name in names():
        try:
            module = load(name)
        except Exception as exc:  # a tool may have been edited by hand  # noqa: BLE001
            logger.warning("toolbox entry %s does not import: %s", name, exc)
            continue
        entries = [
            f"  {attribute}{inspect.signature(value)}"
            + (
                f"\n      {(inspect.getdoc(value) or '').splitlines()[0]}"
                if inspect.getdoc(value)
                else ""
            )
            for attribute, value in vars(module).items()
            if not attribute.startswith("_") and inspect.isfunction(value)
        ]
        if entries:
            lines.append(f"toolbox.{name}\n" + "\n".join(entries))
    if not lines:
        return ""
    return "\n".join(lines)


__all__ = [
    "DEFAULT_ROOT",
    "RESERVED",
    "TEST_TIMEOUT_SEC",
    "Published",
    "forget",
    "load",
    "names",
    "publish",
    "reference",
    "remove",
    "root",
]

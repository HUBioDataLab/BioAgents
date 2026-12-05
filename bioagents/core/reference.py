"""The biokit API, as the agent is shown it.

A specialised harness should not make its agents guess the signatures of its
own library. One benchmark run spent a 25,000-token cell discovering that
``biokit.chem.scaffold_split`` does not take the arguments it had assumed,
then rewrote the whole pipeline around the real ones. Two and a half thousand
tokens of signatures, sitting in a prompt prefix that every provider caches,
buys that back many times over.

The text is generated from the live modules and checked in, for two reasons:
the server does not import rdkit or torch, and a generated-at-startup string
would not be reviewable in a diff. A test compares the file against the live
library, so it cannot rot quietly — when it fails, regenerate it::

    uv run python -m bioagents.core.reference
"""

from __future__ import annotations

import importlib
import inspect
from functools import lru_cache
from pathlib import Path

REFERENCE_PATH = Path(__file__).with_name("biokit_api.txt")

#: The modules the agent is told about, in the order it reads them.
REFERENCED_MODULES = (
    "biokit.chem",
    "biokit.struct",
    "biokit.dock",
    "biokit.esm",
    "biokit.fold",
    "biokit.homology",
    "biokit.data.pdb",
    "biokit.data.chembl",
    "biokit.data.uniprot",
    "biokit.data.blast",
    "biokit.data.pubmed",
    "biokit.data.variants",
)

HEADER = """# biokit, this project's library. These signatures are real: call them as
# written rather than guessing, and do not reimplement what is listed here."""


def _entries(module_name: str) -> list[str]:
    """One signature, and its summary line, for each public callable."""
    module = importlib.import_module(module_name)
    lines: list[str] = []
    for name, obj in sorted(vars(module).items()):
        if name.startswith("_"):
            continue
        # Defined here, not imported into here: re-exports would otherwise be
        # listed under every module that happens to import them.
        if getattr(obj, "__module__", None) != module_name:
            continue
        if not (inspect.isfunction(obj) or inspect.isclass(obj)):
            continue
        try:
            signature = str(inspect.signature(obj))
        except (TypeError, ValueError):  # C-level or otherwise unintrospectable
            signature = "(...)"
        lines.append(f"{module_name}.{name}{signature}")
        summary = (inspect.getdoc(obj) or "").strip().split("\n")[0]
        if summary:
            lines.append(f"    {summary}")
    return lines


def build_api_reference() -> str:
    """Generate the reference from the installed biokit."""
    sections = [HEADER]
    for module_name in REFERENCED_MODULES:
        entries = _entries(module_name)
        if entries:
            sections.append("\n".join(entries))
    return "\n\n".join(sections) + "\n"


@lru_cache(maxsize=1)
def api_reference() -> str:
    """The checked-in reference.

    Raises:
        FileNotFoundError: when the file is missing. Better than an empty
            prompt, which would leave the agent guessing without saying so.
    """
    return REFERENCE_PATH.read_text(encoding="utf-8")


def main() -> int:
    """Regenerate the checked-in file."""
    REFERENCE_PATH.write_text(build_api_reference(), encoding="utf-8")
    print(f"wrote {REFERENCE_PATH} ({REFERENCE_PATH.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "HEADER",
    "REFERENCED_MODULES",
    "REFERENCE_PATH",
    "api_reference",
    "build_api_reference",
]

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
    "biokit.selformer",
    "biokit.data.crossbar",
)

HEADER = """# biokit, this project's library. These signatures are real: call them as
# written rather than guessing, and do not reimplement what is listed here."""


def _signature(obj: object) -> str:
    try:
        return str(inspect.signature(obj))  # type: ignore[arg-type]  # runtime introspection of arbitrary objects
    except (TypeError, ValueError):  # C-level or otherwise unintrospectable
        return "(...)"


def _summary(obj: object) -> str:
    return (inspect.getdoc(obj) or "").strip().split("\n")[0]


def _described(label: str, obj: object, lines: list[str], *, indent: str = "") -> None:
    lines.append(f"{indent}{label}{_signature(obj)}")
    summary = _summary(obj)
    if summary:
        lines.append(f"{indent}    {summary}")


def _members(klass: type, class_label: str) -> list[str]:
    """Every public method and property of *klass*, with its signature.

    A constructor alone is not an API. Listing ``UniProt(cache_dir=None)``
    and nothing else left an agent no way to learn ``get_sequence`` but to
    spend a turn on ``dir()`` and ``inspect.signature`` -- which the prompt
    forbids, and which the benchmark's nodes did anyway, because it was the
    only route to the answer.

    Properties are named with their return type rather than a call
    signature: ``job.expired`` reads like an attribute, is computed, and an
    agent that cannot see it writes the computation again.
    """
    lines: list[str] = []
    for name, member in sorted(vars(klass).items()):
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            getter = member.fget
            returns = ""
            if getter is not None:
                annotation = inspect.signature(getter).return_annotation
                if annotation is not inspect.Signature.empty:
                    returns = f" -> {annotation}"
            lines.append(f"    {class_label}.{name}{returns}  (property)")
            summary = _summary(member)
            if summary:
                lines.append(f"        {summary}")
            continue
        callable_member = (
            member.__func__ if isinstance(member, classmethod | staticmethod) else member
        )
        if not callable(callable_member):
            continue
        _described(f"{class_label}.{name}", callable_member, lines, indent="    ")
    return lines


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
        _described(f"{module_name}.{name}", obj, lines)
        if inspect.isclass(obj):
            lines.extend(_members(obj, name))
    return lines


DIGEST_HEADER = """What the sandbox's `biokit` library already does, one line per module. Name
deliverables these can produce directly; an agent that has to build one of
these by hand spends most of its cells on it."""


def capability_digest() -> str:
    """What exists, for the planner. Not how to call it: that is the executor's.

    The planner is told not to plan around tool availability, which keeps it
    from under-planning and also leaves it blind to the library. Asked to
    dock ChEMBL actives it made a 3-D SDF a deliverable, because nothing
    told it ``biokit.dock`` builds a conformer from SMILES; the agent then
    spent eight of eleven cells fetching and repairing ChEMBL SDF records
    that ``prepare_ligand`` made unnecessary.

    Generated from the module docstrings, so a module that gains a
    capability and says so in its summary line gains it here too.
    """
    lines = [DIGEST_HEADER]
    for module_name in REFERENCED_MODULES:
        module = importlib.import_module(module_name)
        summary = _summary(module)
        if summary:
            lines.append(f"  {module_name} -- {summary}")
    return "\n".join(lines)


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
    "DIGEST_HEADER",
    "HEADER",
    "REFERENCED_MODULES",
    "REFERENCE_PATH",
    "api_reference",
    "build_api_reference",
    "capability_digest",
]

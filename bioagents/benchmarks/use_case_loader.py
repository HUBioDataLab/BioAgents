"""Loader for use-case definitions from YAML or JSON files."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml

from bioagents.benchmarks.use_case_models import UseCase

logger = logging.getLogger(__name__)


def load_use_cases_from_file(path: str | Path) -> list[UseCase]:
    """Load the use cases declared in a single YAML or JSON file.

    The file holds either a mapping with a top-level ``use_cases`` key, or a
    bare list of use-case mappings.

    A malformed entry is skipped with a warning rather than failing the load:
    a sweep over seven cases should still run the six that parse.

    Raises:
        FileNotFoundError: if *path* does not exist.
        ValueError: if *path* is neither YAML nor JSON.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Use case file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        if path.suffix in {".yaml", ".yml"}:
            raw = yaml.safe_load(handle)
        elif path.suffix == ".json":
            raw = json.load(handle)
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}. Use .yaml or .json")

    if isinstance(raw, dict):
        raw = raw.get("use_cases", [])

    if not isinstance(raw, list):
        logger.warning("Use case file %s did not contain a list; skipping.", path)
        return []

    use_cases: list[UseCase] = []
    for item in raw:
        try:
            use_cases.append(UseCase.from_dict(item))
        except Exception as exc:  # one bad entry must not lose the rest  # noqa: BLE001
            logger.warning("Skipping invalid use case entry in %s: %s", path, exc)

    logger.info("Loaded %d use cases from %s", len(use_cases), path)
    return use_cases

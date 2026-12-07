"""The sandbox image's build inputs.

Deleting the v1 engine also deleted two scripts the sandbox Dockerfile copies
in, and nothing noticed: the image was already built locally, so runs kept
working while `docker build` could not have succeeded. These tests read the
Dockerfile and check that what it reaches for is still in the tree.
"""

from __future__ import annotations

from pathlib import Path

import pytest

DOCKERFILE = Path("docker/coder.Dockerfile")
REPO_ROOT = Path()


def copy_sources() -> list[str]:
    """Every build-context path the Dockerfile COPYs in.

    A COPY line is ``COPY <src>... <dest>``, so the last word is the
    destination and the rest are sources. Lines copying from an earlier build
    stage (``--from=``) read from that stage, not from the repository.
    """
    sources: list[str] = []
    for line in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        if not line.startswith("COPY ") or "--from=" in line:
            continue
        words = line.split()[1:-1]
        sources.extend(w for w in words if not w.startswith("--"))
    return sources


def test_the_dockerfile_copies_something() -> None:
    # Guards the parser: a COPY syntax it cannot read would make every other
    # test here pass by finding nothing to check.
    assert len(copy_sources()) >= 5


@pytest.mark.parametrize("source", copy_sources())
def test_every_copied_path_exists(source: str) -> None:
    # Act — a source may be a glob, which must still match something.
    matches = list(REPO_ROOT.glob(source)) if "*" in source else [REPO_ROOT / source]

    # Assert
    assert matches, f"{source} matches nothing"
    assert all(p.exists() for p in matches), f"{source} does not exist"


def test_the_repl_server_and_protocol_are_both_copied() -> None:
    # The REPL is two files and fails obscurely with only one of them.
    sources = copy_sources()
    assert any(s.endswith("repl/server.py") for s in sources)
    assert any(s.endswith("repl/protocol.py") for s in sources)


def test_biokit_is_copied_into_the_image() -> None:
    # Agents reach their capability by importing biokit; an image without it
    # is an image where every scientific task fails at the first import.
    assert "biokit" in copy_sources()

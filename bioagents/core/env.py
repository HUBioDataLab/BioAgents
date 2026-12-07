"""Reading configuration from a ``.env`` file.

The repository shipped a ``.env.template``, documented variables in the
README and never read the file: every setting only worked if the user had
*also* exported it. That is the portability trap this module closes — a
checkout plus a filled-in ``.env`` is enough, on any machine.

Two rules matter and are both tested:

- **The shell wins.** A variable already in the environment is left alone, so
  ``BIOAGENTS_MODEL_STRONG=... bioagents-bench`` still means what it says and
  a file on disk cannot quietly undo it.
- **Loading is an entry-point decision.** Importing a library should not
  mutate the process environment, so nothing here runs on import; the two
  console scripts call :func:`load_env` before they do anything else.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

ENV_FILENAME = ".env"


def find_env_file(start: Path | None = None) -> Path | None:
    """The nearest ``.env`` at or above *start*, or None.

    Searching upward means the benchmark finds the project's file when it is
    run from a subdirectory, which is where people run it from.
    """
    here = (start or Path.cwd()).resolve()
    for directory in (here, *here.parents):
        candidate = directory / ENV_FILENAME
        if candidate.is_file():
            return candidate
    return None


def load_env(path: Path | None = None) -> Path | None:
    """Put the variables from *path* into the environment, without overriding.

    Args:
        path: The file to read. By default the nearest ``.env`` at or above
            the working directory.

    Returns:
        The file that was read, or None when there was none. Callers log it:
        a run that picked up an unexpected ``.env`` is otherwise very hard to
        explain.
    """
    target = path if path is not None else find_env_file()
    if target is None or not target.is_file():
        return None

    from dotenv import load_dotenv

    # override=False is the whole point; see the module docstring.
    load_dotenv(target, override=False)
    return target


def load_env_and_log(path: Path | None = None) -> Path | None:
    """:func:`load_env`, announcing the file it used.

    Never logs a value: this file is where the API keys live.
    """
    loaded = load_env(path)
    if loaded is not None:
        logger.info("read configuration from %s", loaded)
    return loaded


__all__ = ["ENV_FILENAME", "find_env_file", "load_env", "load_env_and_log"]

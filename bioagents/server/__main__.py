"""Run the web application: ``python -m bioagents.server``."""

from __future__ import annotations

import argparse
import logging
import os

import uvicorn

from bioagents.core.env import load_env_and_log
from bioagents.sandbox.container import DEFAULT_IMAGE
from bioagents.server.app import create_app

DEFAULT_PORT = 8000
#: Loopback by default. The app has no authentication of its own, and a run it
#: accepts executes code in a container with the host's API keys.
DEFAULT_HOST = "127.0.0.1"


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Before the parser is built: its defaults read the environment, so a
    # value in .env has to be there by now to be seen at all.
    load_env_and_log()

    parser = argparse.ArgumentParser(prog="bioagents-web", description="Serve the BioAgents UI.")
    parser.add_argument("--host", default=os.getenv("BIOAGENTS_HOST", DEFAULT_HOST))
    parser.add_argument("--port", type=int, default=int(os.getenv("BIOAGENTS_PORT", DEFAULT_PORT)))
    parser.add_argument(
        "--image",
        default=os.getenv("BIOAGENTS_SANDBOX_IMAGE", DEFAULT_IMAGE),
        help="Sandbox image for runs started from the UI (default: %(default)s)",
    )
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)

    uvicorn.run(
        create_app(image=args.image),
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

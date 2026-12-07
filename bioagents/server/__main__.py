"""Run the web application: ``python -m bioagents.server``."""

from __future__ import annotations

import argparse
import logging
import os

import uvicorn

from bioagents.core.env import load_env_and_log
from bioagents.sandbox.container import DEFAULT_IMAGE
from bioagents.server.admin.panel import AdminPanel
from bioagents.server.app import create_app

DEFAULT_PORT = 8000
#: Loopback by default. The app has no authentication of its own, and a run it
#: accepts executes code in a container with the host's API keys.
DEFAULT_HOST = "127.0.0.1"
#: uvicorn's websocket implementation. Left at "auto" it picks the one built
#: on ``websockets.legacy``, which websockets deprecated in 14.0 and will
#: remove; the day it goes, the UI's socket stops connecting. The sans-io
#: implementation is the maintained one and speaks the same protocol.
WS_PROTOCOL = "websockets-sansio"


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
    parser.add_argument(
        "--no-admin",
        action="store_true",
        help="Do not record runs and do not serve the admin dashboard.",
    )
    args = parser.parse_args(argv)

    admin = None if args.no_admin else AdminPanel.from_env()
    if admin is not None and not admin.auth.enabled:
        # Recording still happens; only the views are shut. Saying so is
        # better than a dashboard that answers 503 with no explanation.
        logging.getLogger(__name__).info(
            "admin dashboard is locked: set BIOAGENTS_ADMIN_PASSWORD to open it"
        )

    uvicorn.run(
        create_app(image=args.image, admin=admin),
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        ws=WS_PROTOCOL,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

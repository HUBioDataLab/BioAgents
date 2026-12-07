"""Who may read the dashboard.

The admin views show what every visitor asked and what every agent did, so
they are the one part of the server that must be locked. Three decisions make
up the lock:

* **Closed unless configured.** With no ``BIOAGENTS_ADMIN_PASSWORD`` the
  dashboard is off, not open with a default. A default password in a research
  repository is a published password.
* **Constant-time comparison.** ``==`` on a secret leaks its prefix through
  timing; :func:`hmac.compare_digest` does not.
* **A lockout, not just a rejection.** Guessing is cheap over a socket, so a
  burst of wrong answers closes the door for a while — including to the right
  answer, because a correct guess at the end of a burst is what a successful
  brute force looks like.
"""

from __future__ import annotations

import hmac
import os
import secrets
import threading
import time

#: How long a login lasts. Long enough to work through a debugging session,
#: short enough that a forgotten tab is not a permanent key.
DEFAULT_TTL_SEC = 12 * 3600.0

DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_LOCKOUT_SEC = 300.0


class AuthError(RuntimeError):
    """The login was refused."""


class AdminAuth:
    """Password login and bearer tokens for the admin views."""

    def __init__(
        self,
        *,
        password: str | None = None,
        ttl_sec: float = DEFAULT_TTL_SEC,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        lockout_sec: float = DEFAULT_LOCKOUT_SEC,
    ) -> None:
        configured = password if password is not None else os.getenv("BIOAGENTS_ADMIN_PASSWORD")
        self._password = (configured or "").strip()
        self._ttl = ttl_sec
        self._max_attempts = max_attempts
        self._lockout = lockout_sec
        self._tokens: dict[str, float] = {}
        self._failures = 0
        self._locked_until = 0.0
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        """True when a password is configured. False means the views are off."""
        return bool(self._password)

    def login(self, password: str) -> str:
        """Exchange the password for a token.

        Raises:
            AuthError: when the dashboard is off, locked, or the password is
                wrong.
        """
        if not self.enabled:
            raise AuthError("the admin dashboard is not configured; set BIOAGENTS_ADMIN_PASSWORD")
        with self._lock:
            now = time.monotonic()
            if now < self._locked_until:
                wait = int(self._locked_until - now)
                raise AuthError(f"too many failed attempts; try again in {wait}s")
            if not hmac.compare_digest(password or "", self._password):
                self._failures += 1
                if self._failures >= self._max_attempts:
                    self._locked_until = now + self._lockout
                raise AuthError("incorrect password")
            self._failures = 0
            token = secrets.token_urlsafe(32)
            self._tokens[token] = time.monotonic() + self._ttl
            return token

    def verify(self, token: str | None) -> bool:
        """True when *token* is a live session."""
        if not token or not self.enabled:
            return False
        with self._lock:
            expiry = self._tokens.get(token)
            if expiry is None:
                return False
            if time.monotonic() >= expiry:
                del self._tokens[token]
                return False
            return True

    def logout(self, token: str | None) -> None:
        """Revoke *token*. Unknown tokens are ignored."""
        if not token:
            return
        with self._lock:
            self._tokens.pop(token, None)


__all__ = ["DEFAULT_TTL_SEC", "AdminAuth", "AuthError"]

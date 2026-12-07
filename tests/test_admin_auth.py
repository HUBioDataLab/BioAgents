"""The dashboard's lock: closed by default, and slow to guess."""

from __future__ import annotations

import pytest

from bioagents.server.admin.auth import AdminAuth, AuthError


def test_without_a_password_the_dashboard_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BIOAGENTS_ADMIN_PASSWORD", raising=False)

    auth = AdminAuth()

    assert not auth.enabled
    with pytest.raises(AuthError, match="not configured"):
        auth.login("anything")


def test_an_empty_password_does_not_count_as_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIOAGENTS_ADMIN_PASSWORD", "   ")

    assert not AdminAuth().enabled


def test_the_right_password_yields_a_token_that_verifies() -> None:
    auth = AdminAuth(password="hunter2")

    token = auth.login("hunter2")

    assert auth.verify(token)


def test_the_wrong_password_yields_nothing() -> None:
    auth = AdminAuth(password="hunter2")

    with pytest.raises(AuthError, match="incorrect"):
        auth.login("hunter3")


def test_a_made_up_token_does_not_verify() -> None:
    auth = AdminAuth(password="hunter2")

    assert not auth.verify("not-a-token")
    assert not auth.verify(None)


def test_tokens_expire() -> None:
    auth = AdminAuth(password="hunter2", ttl_sec=0.0)

    assert not auth.verify(auth.login("hunter2"))


def test_logging_out_revokes_the_token() -> None:
    auth = AdminAuth(password="hunter2")
    token = auth.login("hunter2")

    auth.logout(token)

    assert not auth.verify(token)


def test_repeated_wrong_guesses_lock_the_door() -> None:
    auth = AdminAuth(password="hunter2", max_attempts=3, lockout_sec=60.0)

    for _ in range(3):
        with pytest.raises(AuthError, match="incorrect"):
            auth.login("wrong")

    # Even the right password is refused while the lockout holds: a correct
    # guess after a burst of wrong ones is what a brute force looks like.
    with pytest.raises(AuthError, match="too many"):
        auth.login("hunter2")


def test_a_successful_login_clears_the_attempt_count() -> None:
    auth = AdminAuth(password="hunter2", max_attempts=3, lockout_sec=60.0)
    with pytest.raises(AuthError):
        auth.login("wrong")
    with pytest.raises(AuthError):
        auth.login("wrong")

    auth.login("hunter2")

    with pytest.raises(AuthError, match="incorrect"):
        auth.login("wrong")  # the counter restarted, so this is not a lockout


def test_two_logins_give_different_tokens() -> None:
    auth = AdminAuth(password="hunter2")

    assert auth.login("hunter2") != auth.login("hunter2")

"""The admin API: what it serves, and to whom."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient

from bioagents.server.admin.auth import AdminAuth
from bioagents.server.admin.panel import AdminPanel
from bioagents.server.admin.store import AdminStore
from bioagents.server.app import create_app

if TYPE_CHECKING:
    from pathlib import Path

PASSWORD = "open-sesame"


@pytest.fixture
def panel(tmp_path: Path) -> AdminPanel:
    return AdminPanel(AdminStore(tmp_path / "admin.db"), AdminAuth(password=PASSWORD))


@pytest.fixture
def client(panel: AdminPanel) -> TestClient:
    return TestClient(create_app(admin=panel))


def sign_in(client: TestClient) -> dict[str, str]:
    token = client.post("/api/admin/login", json={"password": PASSWORD}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_without_a_panel_the_admin_routes_do_not_exist() -> None:
    with TestClient(create_app()) as plain:
        assert plain.get("/api/admin/stats").status_code == 404


def test_the_views_refuse_an_unsigned_request(client: TestClient) -> None:
    for path in ("/api/admin/stats", "/api/admin/runs", "/api/admin/failures"):
        assert client.get(path).status_code == 401, path


def test_a_wrong_password_is_refused(client: TestClient) -> None:
    response = client.post("/api/admin/login", json={"password": "guess"})

    assert response.status_code == 401
    assert "incorrect" in response.json()["error"]


def test_signing_in_opens_the_views(client: TestClient) -> None:
    headers = sign_in(client)

    assert client.get("/api/admin/stats", headers=headers).status_code == 200


def test_signing_out_closes_them_again(client: TestClient) -> None:
    headers = sign_in(client)

    client.post("/api/admin/logout", headers=headers)

    assert client.get("/api/admin/stats", headers=headers).status_code == 401


def test_a_forged_token_does_not_open_them(client: TestClient) -> None:
    response = client.get("/api/admin/stats", headers={"Authorization": "Bearer made-up"})

    assert response.status_code == 401


def test_the_config_route_is_public_so_the_ui_can_hide_the_tab(client: TestClient) -> None:
    assert client.get("/api/admin/config").json() == {"enabled": True}


def test_an_unconfigured_dashboard_says_so(tmp_path: Path) -> None:
    panel = AdminPanel(AdminStore(tmp_path / "a.db"), AdminAuth(password=""))
    with TestClient(create_app(admin=panel)) as locked:
        assert locked.get("/api/admin/config").json() == {"enabled": False}
        assert locked.post("/api/admin/login", json={"password": ""}).status_code == 503
        assert locked.get("/api/admin/stats").status_code == 503


def test_runs_come_back_with_their_nodes(client: TestClient, panel: AdminPanel) -> None:
    panel.store.start_run("r1", task="dock aspirin", session_id="s", client_id="c")
    panel.store.finish_run(
        "r1",
        ok=False,
        elapsed=3.0,
        tokens=100,
        calls=4,
        answer="partial",
        nodes=[
            {
                "node_id": "n1",
                "role": "docking",
                "status": "failed",
                "attempts": 2,
                "elapsed": 3.0,
                "detail": "vina missing",
            }
        ],
    )
    headers = sign_in(client)

    listing = client.get("/api/admin/runs", headers=headers).json()["runs"]
    detail = client.get("/api/admin/runs/r1", headers=headers).json()
    failures = client.get("/api/admin/failures", headers=headers).json()["failures"]

    assert [run["id"] for run in listing] == ["r1"]
    assert detail["nodes"][0]["role"] == "docking"
    assert failures[0]["detail"] == "vina missing"


def test_an_unknown_run_is_a_404(client: TestClient) -> None:
    assert client.get("/api/admin/runs/nope", headers=sign_in(client)).status_code == 404


def test_a_run_through_the_rest_route_is_recorded(
    client: TestClient, panel: AdminPanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bioagents.core import run as run_module
    from bioagents.server import app as app_module

    class _Report:
        outcomes = ()
        ok = True

    class _Usage:
        total_tokens = 1234
        calls = 7

    class _Result:
        answer = "42"
        ok = True
        elapsed_sec = 1.5
        report = _Report()
        usage = _Usage()

    monkeypatch.setattr(app_module, "run_task", lambda *a, **k: _Result())
    assert run_module.run_task is not None  # the real one is untouched

    client.post("/api/query", json={"content": "what is 6*7", "session_id": "s1"})

    headers = sign_in(client)
    runs = client.get("/api/admin/runs", headers=headers).json()["runs"]
    assert len(runs) == 1
    assert runs[0]["task"] == "what is 6*7"
    assert runs[0]["status"] == "ok"
    assert runs[0]["tokens"] == 1234
    assert client.get("/api/admin/clients", headers=headers).json()["clients"]


def test_a_crash_in_a_run_is_recorded_as_a_crash(
    client: TestClient, panel: AdminPanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bioagents.server import app as app_module

    def explode(*_: object, **__: object) -> None:
        raise RuntimeError("docker is gone")

    monkeypatch.setattr(app_module, "run_task", explode)

    with pytest.raises(RuntimeError):
        client.post("/api/query", json={"content": "x", "session_id": "s1"})

    runs = client.get("/api/admin/runs", headers=sign_in(client)).json()["runs"]
    assert runs[0]["status"] == "crashed"
    assert "docker is gone" in runs[0]["error"]


def test_the_admin_page_is_served_only_when_there_is_a_panel(client: TestClient) -> None:
    assert client.get("/admin").status_code == 200
    with TestClient(create_app()) as plain:
        assert plain.get("/admin").status_code == 404

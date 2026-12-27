"""Tests for the host-side read-only CROssBAR Unix domain socket proxy."""

from __future__ import annotations

import json
import socket
import stat
import threading
import time
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.sandbox.crossbar_proxy import (
    _PROXY_GATE,
    MAX_POST_BODY_BYTES,
    SOCKET_FILENAME,
    CrossbarProxy,
    _normalize_route,
    _ProxyHandler,
)
from biokit._http import HttpError
from biokit.data.crossbar import (
    DEFAULT_BASE_URL,
    MAX_CONCURRENT_REQUESTS,
    Crossbar,
    _UnixHTTPConnection,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path


class FakeUpstreamHttp:
    """Records upstream requests the proxy would send to CROssBAR."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def _next(self, entry: dict[str, Any]) -> Any:
        self.calls.append(entry)
        if not self.responses:
            raise AssertionError(f"Unexpected upstream call: {entry}")
        item = self.responses.pop(0)
        if callable(item):
            return item(entry)
        if isinstance(item, Exception):
            raise item
        return item

    def get_json(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        return self._next(
            {
                "method": "GET",
                "url": url,
                "params": dict(params) if params is not None else None,
                "headers": dict(headers) if headers is not None else None,
            }
        )

    def post_json(
        self,
        url: str,
        json_body: Any = None,
        *,
        headers: Mapping[str, str] | None = None,
        idempotent: bool = False,
    ) -> Any:
        return self._next(
            {
                "method": "POST",
                "url": url,
                "json_body": json_body,
                "headers": dict(headers) if headers is not None else None,
                "idempotent": idempotent,
            }
        )


def _raw_unix_request(
    socket_path: Path,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], str | None]:
    conn = _UnixHTTPConnection(str(socket_path), timeout=5.0)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        raw_bytes = resp.read()
        assert resp.getheader("Content-Length") == str(len(raw_bytes))
        return resp.status, json.loads(raw_bytes.decode("utf-8")), resp.getheader("Content-Type")
    finally:
        conn.close()


@pytest.fixture(autouse=True)
def reset_proxy_gate(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    _PROXY_GATE.reset()
    waits: list[int] = []
    monkeypatch.setattr(_PROXY_GATE.limiter, "wait", lambda: waits.append(1))
    yield waits
    _PROXY_GATE.reset()


def test_proxy_forwards_all_allowed_read_only_routes_via_crossbar_client() -> None:
    secret = "cb_host_only_secret"
    upstream = FakeUpstreamHttp(
        {"enabled": True, "max_rows": 500},
        {"node_types": [], "relationships": []},
        {"query": "imatinib", "hits": [{"id": "drugbank:DB00619"}]},
        {"id": "uniprot:P00519", "labels": ["Protein"], "properties": {}},
        HttpError("404 missing", status=404, transient=False),
        {
            "node": {"id": "uniprot:P00519"},
            "neighbors": [{"relationship": "R"}],
            "truncated": False,
        },
        {"columns": ["id"], "rows": [{"id": "drugbank:DB00619"}], "truncated": False},
    )

    with CrossbarProxy(api_key=secret, http=upstream) as proxy:  # type: ignore[arg-type]  # test double
        assert secret not in repr(proxy)
        assert "running=True" in repr(proxy)
        assert stat.S_IMODE(proxy.socket_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(proxy.socket_path.stat().st_mode) == 0o600

        cb = Crossbar(socket_path=proxy.socket_path)
        assert cb.info() == {"enabled": True, "max_rows": 500}
        assert cb.schema() == {"node_types": [], "relationships": []}
        assert cb.search_entities("imatinib", label="SmallMolecule", limit=2).records == [
            {"id": "drugbank:DB00619"}
        ]
        assert cb.get_node("Protein", "uniprot:P00519") == {
            "id": "uniprot:P00519",
            "labels": ["Protein"],
            "properties": {},
        }
        assert cb.get_node("Protein", "uniprot:MISSING") is None
        assert cb.neighbors("Protein", "uniprot:P00519", neighbor_label="Drug").records == [
            {"relationship": "R"}
        ]
        res = cb.cypher("MATCH (n) RETURN n.id", parameters={"x": 1}, limit=5)
        assert res.columns == ("id",)
        assert res.rows == [{"id": "drugbank:DB00619"}]

    # /info sends no auth; every other call receives the host Bearer token.
    assert upstream.calls[0]["url"] == f"{DEFAULT_BASE_URL}/info"
    assert upstream.calls[0]["headers"] is None
    assert upstream.calls[2]["params"] == {
        "q": "imatinib",
        "limit": "2",
        "label": "SmallMolecule",
    }
    for call in upstream.calls[1:]:
        assert call["headers"] == {
            "Authorization": f"Bearer {secret}",
            "Accept": "application/json",
        }
    assert upstream.calls[-1]["method"] == "POST"
    assert upstream.calls[-1]["json_body"] == {
        "query": "MATCH (n) RETURN n.id",
        "parameters": {"x": 1},
        "limit": 5,
    }
    assert upstream.calls[-1]["idempotent"] is True


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("DELETE", "/keys/current"),
        ("POST", "/keys"),
        ("POST", "/ask"),
        ("PUT", "/cypher"),
        ("PATCH", "/cypher"),
        ("HEAD", "/info"),
        ("OPTIONS", "/info"),
        ("GET", "/../keys/current"),
        ("GET", "/%2e%2e/keys/current"),
        ("GET", "/%252e%252e/keys/current"),
        ("GET", "/info%20"),
        ("GET", "/info%2f.."),
        ("GET", "/info%5cfoo"),
        ("GET", "/info%00bar"),
        ("GET", "/schema//extra"),
        ("GET", "/keys\\current"),
        ("GET", "/unknown"),
        ("POST", "/info"),
        ("GET", "/cypher"),
    ],
)
def test_proxy_blocks_destructive_and_non_allowlisted_routes(method: str, path: str) -> None:
    """DELETE /keys/current, POST /keys, POST /ask and traversal paths must never leave host."""
    upstream = FakeUpstreamHttp()
    with CrossbarProxy(api_key="cb_secret", http=upstream) as proxy:  # type: ignore[arg-type]  # test double
        if method == "HEAD":
            conn = _UnixHTTPConnection(str(proxy.socket_path), timeout=5.0)
            try:
                conn.request("HEAD", path)
                status = conn.getresponse().status
            finally:
                conn.close()
            assert status == 403
        else:
            status, payload, content_type = _raw_unix_request(proxy.socket_path, method, path)
            assert status == 403
            assert content_type == "application/json"
            if method in {"DELETE", "PUT", "PATCH", "OPTIONS"}:
                assert payload["detail"] == "Method blocked by BioAgents read-only CROssBAR proxy"
            elif any(tok in path for tok in ("..", "\\", "//", "%")):
                assert payload["detail"] == "Path blocked by BioAgents read-only CROssBAR proxy"
            else:
                assert (
                    payload["detail"]
                    == f"Route {method} {path} blocked by BioAgents read-only proxy"
                )

    assert upstream.calls == []


def test_proxy_rejects_oversized_and_malformed_post_bodies() -> None:
    upstream = FakeUpstreamHttp({"columns": [], "rows": [], "truncated": False})
    with CrossbarProxy(api_key="cb_secret", http=upstream) as proxy:  # type: ignore[arg-type]  # test double
        # Exact boundary MAX_POST_BODY_BYTES is accepted.
        prefix = b'{"query":"'
        suffix = b'"}'
        exact = prefix + b"a" * (MAX_POST_BODY_BYTES - len(prefix) - len(suffix)) + suffix
        assert len(exact) == MAX_POST_BODY_BYTES
        status_ok, _, _ = _raw_unix_request(
            proxy.socket_path,
            "POST",
            "/cypher",
            body=exact,
            headers={"Content-Type": "application/json"},
        )
        assert status_ok == 200

        # Oversized body (MAX_POST_BODY_BYTES + 1) -> 413 (headers alone trigger immediate 413)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as raw_sock:
            raw_sock.connect(str(proxy.socket_path))
            raw_sock.sendall(
                f"POST /cypher HTTP/1.1\r\nHost: localhost\r\n"
                f"Content-Length: {MAX_POST_BODY_BYTES + 1}\r\n\r\n".encode("ascii")
            )
            chunks_413: list[bytes] = []
            while chunk := raw_sock.recv(4096):
                chunks_413.append(chunk)
            resp_413 = b"".join(chunks_413).decode("utf-8")
        assert "413" in resp_413.splitlines()[0]
        assert "Request body too large" in resp_413

        # Invalid JSON, empty body (Content-Length: 0), and invalid UTF-8 -> 400
        for bad_body in (b"not-json", b"", b"\xff\xfe"):
            status, payload, _ = _raw_unix_request(
                proxy.socket_path,
                "POST",
                "/cypher",
                body=bad_body,
                headers={"Content-Type": "application/json"},
            )
            assert status == 400
            assert payload["detail"] == "Invalid JSON request body"

        # Missing, non-numeric, negative Content-Length, and Transfer-Encoding -> 400
        for raw_req, expected_msg in (
            (b"POST /cypher HTTP/1.1\r\nHost: localhost\r\n\r\n", "Missing Content-Length header"),
            (
                b"POST /cypher HTTP/1.1\r\nHost: localhost\r\nContent-Length: abc\r\n\r\n",
                "Invalid Content-Length header",
            ),
            (
                b"POST /cypher HTTP/1.1\r\nHost: localhost\r\nContent-Length: -1\r\n\r\n",
                "Invalid Content-Length header",
            ),
            (
                b"POST /cypher HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
                "Transfer-Encoding is not supported",
            ),
            (
                b"POST /cypher HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n{}",
                "Transfer-Encoding is not supported",
            ),
        ):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as raw_sock:
                raw_sock.connect(str(proxy.socket_path))
                raw_sock.sendall(raw_req)
                chunks: list[bytes] = []
                while chunk := raw_sock.recv(4096):
                    chunks.append(chunk)
                resp_bytes = b"".join(chunks).decode("utf-8")
            assert "400" in resp_bytes.splitlines()[0]
            assert expected_msg in resp_bytes

    assert len(upstream.calls) == 1


def test_proxy_redacts_api_key_from_upstream_errors() -> None:
    secret = "cb_never_leak_this_key"
    upstream = FakeUpstreamHttp(
        HttpError(f"502 upstream echoed {secret}", status=502, transient=True),
        HttpError(f"network failure with {secret}", status=None, transient=True),
        HttpError(f"400 bad query {secret}", status=400, transient=False),
    )

    with CrossbarProxy(api_key=secret, http=upstream) as proxy:  # type: ignore[arg-type]  # test double
        status1, body1, _ = _raw_unix_request(proxy.socket_path, "GET", "/schema")
        status2, body2, _ = _raw_unix_request(proxy.socket_path, "GET", "/schema")
        with pytest.raises(HttpError) as exc_direct:
            proxy.forward("GET", "/schema", {}, None)

    assert status1 == 502
    assert secret not in body1["detail"]
    assert "[REDACTED]" in body1["detail"]
    assert status2 == 502
    assert secret not in body2["detail"]
    assert exc_direct.value.status == 400
    assert exc_direct.value.transient is False
    assert secret not in str(exc_direct.value)
    assert upstream.calls[0]["params"] is None


def test_proxy_lifecycle_cleanup_and_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="api_key must not be empty"):
        CrossbarProxy(api_key="   ")

    assert _ProxyHandler.timeout == 120.0
    proxy = CrossbarProxy(api_key="  cb_secret  ")
    proxy.close()  # safe no-op before start
    assert proxy.base_url == DEFAULT_BASE_URL
    assert proxy.http.allowed_hosts == frozenset({"crossbarv2.hubiodatalab.com"})
    assert "running=False" in repr(proxy)
    with pytest.raises(RuntimeError, match="has not been started"):
        _ = proxy.socket_dir

    sock_path = proxy.start()
    sock_dir = proxy.socket_dir
    assert sock_dir.name.startswith("bioagents-crossbar-")
    assert proxy._thread is not None
    assert proxy._thread.daemon is True
    assert sock_path == sock_dir / SOCKET_FILENAME
    assert proxy.start() == sock_path  # idempotent
    assert sock_path.exists()

    proxy.close()
    proxy.close()  # idempotent
    assert proxy._server is None
    assert proxy._thread is None
    assert not sock_path.exists()
    assert not sock_dir.exists()
    with pytest.raises(RuntimeError, match="has not been started"):
        _ = proxy.socket_dir

    # Caller-provided nested socket_dir is created and kept on close; stale sockets are replaced.
    nested_dir = tmp_path / "nested" / "cb"
    custom = CrossbarProxy(
        api_key="cb_secret",
        base_url="https://crossbar.hubiodatalab.com/v1/kg/",
        socket_dir=nested_dir,
    )
    assert custom.base_url == "https://crossbar.hubiodatalab.com/v1/kg"
    custom.start()
    assert custom.socket_path.exists()
    custom.close()
    assert not custom.socket_path.exists()
    assert nested_dir.exists()

    # Stale socket file is unlinked before binding.
    stale = nested_dir / SOCKET_FILENAME
    stale.write_text("stale", encoding="utf-8")
    custom.start()
    assert custom.socket_path.exists()
    custom.close()

    # Verify close() invokes server.shutdown(), server.server_close(), and thread.join(timeout=2.0).
    events: list[str] = []

    class _SpyServer:
        def shutdown(self) -> None:
            events.append("shutdown")

        def server_close(self) -> None:
            events.append("server_close")

    class _SpyThread:
        def join(self, *, timeout: float | None = None) -> None:
            events.append(f"join:{timeout}")

    spy_proxy = CrossbarProxy(api_key="cb_secret")
    spy_proxy._server = _SpyServer()  # type: ignore[assignment]  # test double
    spy_proxy._thread = _SpyThread()  # type: ignore[assignment]  # test double
    spy_proxy.close()
    assert events == ["shutdown", "server_close", "join:2.0"]


def test_proxy_enforces_shared_concurrency_cap(reset_proxy_gate: list[int]) -> None:
    active = 0
    peak = 0
    lock = threading.Lock()

    def slow(_entry: dict[str, Any]) -> dict[str, Any]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.04)
        with lock:
            active -= 1
        return {"enabled": True}

    upstream = FakeUpstreamHttp(slow, slow, slow, slow)
    with CrossbarProxy(api_key="cb_secret", http=upstream) as proxy:  # type: ignore[arg-type]  # test double
        threads = [
            threading.Thread(target=_raw_unix_request, args=(proxy.socket_path, "GET", "/info"))
            for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert peak <= MAX_CONCURRENT_REQUESTS
    assert len(reset_proxy_gate) == 4


def test_normalize_route_rejects_bad_paths_and_parses_query() -> None:
    assert _normalize_route("") is None
    assert _normalize_route("relative/path") is None
    assert _normalize_route("http://evil.example/info") is None
    assert _normalize_route("/../secret") is None
    assert _normalize_route("/%2e%2e/secret") is None
    assert _normalize_route("/%252e%252e/secret") is None
    assert _normalize_route("/info%20") is None
    assert _normalize_route("/info%2f..") is None
    assert _normalize_route("/info%5cfoo") is None
    assert _normalize_route("/info%00bar") is None
    assert _normalize_route("/info\x00bar") is None
    assert _normalize_route("//schema") is None
    assert _normalize_route("/a\\b") is None
    assert _normalize_route("/node?id=uniprot%3AP00519") == ("/node", {"id": "uniprot:P00519"})
    assert _normalize_route("/entities/search?q=tp53&limit=5&blank=") == (
        "/entities/search",
        {"q": "tp53", "limit": "5", "blank": ""},
    )
    assert _normalize_route("/entities/search?label=Gene&label=Protein") == (
        "/entities/search",
        {"label": ["Gene", "Protein"]},
    )

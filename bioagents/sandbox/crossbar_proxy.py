"""Host-side read-only Unix domain socket proxy for CROssBAR v2.

Keeps ``CROSSBAR_API_KEY`` strictly on the host so code executing inside the
Docker sandbox can query the CROssBAR knowledge graph without ever seeing the
bearer token or reaching destructive key-management endpoints such as
``DELETE /v1/kg/keys/current``. A process-wide gate also bounds concurrent
in-flight calls and request spacing across parallel nodes and browser sessions.

Platform note: the ``0o700``/``0o600`` Unix socket bind-mount targets native
Linux Docker Engine running the container as the host UID
(:meth:`SandboxConfig.runtime_user`); it does not traverse macOS/Windows Docker
Desktop VM boundaries or mismatched container UIDs.
"""

from __future__ import annotations

import http.server
import json
import shutil
import socket
import tempfile
import threading
import time
import urllib.parse
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from biokit._http import HttpClient, HttpError, _HostLimiter
from biokit.data.crossbar import (
    DEFAULT_BASE_URL,
    DEFAULT_RATE_LIMIT_SEC,
    MAX_CONCURRENT_REQUESTS,
    READ_CACHE_TTL,
    SCHEMA_CACHE_TTL,
    _redact_secret,
    _validate_base_url,
)

if TYPE_CHECKING:
    from collections.abc import Callable

SOCKET_FILENAME = "crossbar.sock"
ALLOWED_GET_PATHS = frozenset({"/info", "/schema", "/entities/search", "/node", "/neighbors"})
ALLOWED_POST_PATHS = frozenset({"/cypher"})
MAX_POST_BODY_BYTES = 65_536
MAX_CACHE_ENTRIES = 512


@dataclass
class _ProxyGate:
    """Host-wide concurrency and rate-limit gate shared across all proxy sessions."""

    semaphore: threading.BoundedSemaphore = field(
        default_factory=lambda: threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
    )
    limiter: _HostLimiter = field(default_factory=lambda: _HostLimiter(DEFAULT_RATE_LIMIT_SEC))

    def reset(self) -> None:
        """Replace semaphore and limiter with fresh instances (for test isolation)."""
        self.semaphore = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
        self.limiter = _HostLimiter(DEFAULT_RATE_LIMIT_SEC)


_PROXY_GATE = _ProxyGate()

_CacheKey = tuple[str, tuple[tuple[str, str], ...]]


class _TtlCache:
    """Small thread-safe LRU of successful GET responses, so repeats skip the rate limit."""

    def __init__(self, clock: Callable[[], float], max_entries: int = MAX_CACHE_ENTRIES) -> None:
        self._clock = clock
        self._max = max_entries
        self._lock = threading.Lock()
        self._items: OrderedDict[_CacheKey, tuple[float, Any]] = OrderedDict()

    @staticmethod
    def key(path: str, params: dict[str, Any]) -> _CacheKey:
        """Order-independent key for *path* and its query *params*."""
        return path, tuple(sorted((k, json.dumps(v, sort_keys=True)) for k, v in params.items()))

    def get(self, key: _CacheKey) -> tuple[bool, Any]:
        """Return ``(True, value)`` for a fresh entry, else ``(False, None)``."""
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return False, None
            expires, value = entry
            if self._clock() >= expires:
                del self._items[key]
                return False, None
            self._items.move_to_end(key)
            return True, value

    def put(self, key: _CacheKey, value: Any, ttl: float) -> None:
        """Store *value* for *ttl* seconds, evicting the least recently used entry when full."""
        with self._lock:
            self._items[key] = (self._clock() + ttl, value)
            self._items.move_to_end(key)
            while len(self._items) > self._max:
                self._items.popitem(last=False)


def _cache_ttl(path: str) -> float:
    """How long a GET on *path* stays fresh, mirroring the direct client's cache policy."""
    return SCHEMA_CACHE_TTL if path == "/schema" else READ_CACHE_TTL


def _upstream_detail(message: str) -> str:
    """Strip ``"<status> from <url>: "`` and unwrap a JSON ``detail`` from an upstream error."""
    _, sep, body = message.partition(": ")
    if not sep:
        return message
    try:
        parsed = json.loads(body)
    except ValueError:
        return body
    if isinstance(parsed, dict) and isinstance(parsed.get("detail"), str):
        return str(parsed["detail"])
    return body


_FORBIDDEN_PATH_TOKENS = ("..", "\\", "//", "\x00", "%")


def _normalize_route(raw_path: str) -> tuple[str, dict[str, Any]] | None:
    """Validate *raw_path* (rejecting traversal and percent-encoding) and split query params."""
    path_only = raw_path.split("?", 1)[0]
    if not path_only.startswith("/") or any(tok in path_only for tok in _FORBIDDEN_PATH_TOKENS):
        return None
    parsed = urllib.parse.urlsplit(raw_path)
    if parsed.scheme or parsed.netloc or not parsed.path:
        return None
    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    params: dict[str, Any] = {k: v[0] if len(v) == 1 else v for k, v in qs.items()}
    return parsed.path, params


class _UnixThreadingServer(http.server.ThreadingHTTPServer):
    """HTTP server bound to a local Unix domain socket."""

    address_family = socket.AF_UNIX
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, socket_path: str, proxy: CrossbarProxy) -> None:
        self.proxy = proxy
        super().__init__(socket_path, _ProxyHandler)  # type: ignore[arg-type]  # AF_UNIX binds str path

    def server_bind(self) -> None:
        self.socket.bind(self.server_address)
        Path(str(self.server_address)).chmod(0o600)


class _ProxyHandler(http.server.BaseHTTPRequestHandler):
    """Allowlist-only HTTP handler forwarding read-only KG queries to CROssBAR."""

    server: _UnixThreadingServer
    timeout = 120.0

    def log_message(self, fmt: str, *args: object) -> None:
        del fmt, args

    def _write_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The sandbox client timed out and hung up while this request waited
            # on the gate; there is no one to answer, so drop it without a traceback.
            self.close_connection = True

    def _reject_method(self) -> None:
        self._write_json(403, {"detail": "Method blocked by BioAgents read-only CROssBAR proxy"})

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_DELETE(self) -> None:
        self._reject_method()

    def do_PUT(self) -> None:
        self._reject_method()

    def do_PATCH(self) -> None:
        self._reject_method()

    def do_HEAD(self) -> None:
        self._reject_method()

    def do_OPTIONS(self) -> None:
        self._reject_method()

    def _read_post_json(self) -> tuple[Any, int | None, str | None]:
        if self.headers.get("Transfer-Encoding") is not None:
            return None, 400, "Transfer-Encoding is not supported"
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return None, 400, "Missing Content-Length header"
        try:
            length = int(raw_len)
        except ValueError:
            length = -1
        if length < 0:
            return None, 400, "Invalid Content-Length header"
        if length > MAX_POST_BODY_BYTES:
            return None, 413, "Request body too large"
        raw_body = self.rfile.read(length)
        try:
            return json.loads(raw_body.decode("utf-8")), None, None
        except (UnicodeDecodeError, ValueError):
            return None, 400, "Invalid JSON request body"

    def _handle(self, method: str) -> None:
        normalized = _normalize_route(self.path)
        if normalized is None:
            self._write_json(403, {"detail": "Path blocked by BioAgents read-only CROssBAR proxy"})
            return
        path, params = normalized
        allowed = (method == "GET" and path in ALLOWED_GET_PATHS) or (
            method == "POST" and path in ALLOWED_POST_PATHS
        )
        if not allowed:
            self._write_json(
                403, {"detail": f"Route {method} {path} blocked by BioAgents read-only proxy"}
            )
            return
        body: Any = None
        if method == "POST":
            body, err_status, err_msg = self._read_post_json()
            if err_status is not None:
                self._write_json(err_status, {"detail": err_msg})
                return
        try:
            payload = self.server.proxy.forward(method, path, params, body)
        except HttpError as exc:
            self._write_json(exc.status or 502, {"detail": _upstream_detail(str(exc))})
            return
        self._write_json(200, payload)


class CrossbarProxy:
    """Host-side Unix socket proxy injecting ``CROSSBAR_API_KEY`` for read-only routes."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        http: HttpClient | None = None,
        socket_dir: Path | str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ValueError("api_key must not be empty")
        self._api_key = cleaned_key
        self.base_url, self._host = _validate_base_url(base_url or DEFAULT_BASE_URL)
        self.http = http or HttpClient(allowed_hosts=[self._host])
        self._socket_dir: Path | None = Path(socket_dir).resolve() if socket_dir else None
        self._owns_dir = socket_dir is None
        self._server: _UnixThreadingServer | None = None
        self._thread: threading.Thread | None = None
        self._cache = _TtlCache(clock)

    def __repr__(self) -> str:
        return f"CrossbarProxy(base_url={self.base_url!r}, running={self._server is not None})"

    @property
    def socket_dir(self) -> Path:
        """Directory holding the bound Unix socket."""
        if self._socket_dir is None:
            raise RuntimeError("CrossbarProxy has not been started")
        return self._socket_dir

    @property
    def socket_path(self) -> Path:
        """Path to the bound Unix socket file."""
        return self.socket_dir / SOCKET_FILENAME

    def start(self) -> Path:
        """Bind the Unix socket and start serving in a background daemon thread."""
        if self._server is not None:
            return self.socket_path
        if self._socket_dir is None:
            self._socket_dir = Path(tempfile.mkdtemp(prefix="bioagents-crossbar-"))
            self._socket_dir.chmod(0o700)
        else:
            self._socket_dir.mkdir(parents=True, exist_ok=True)
        sock_path = self.socket_path
        if sock_path.exists():
            sock_path.unlink()
        server = _UnixThreadingServer(str(sock_path), self)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        self._server = server
        self._thread = thread
        return sock_path

    def close(self) -> None:
        """Stop the proxy server and remove its Unix socket and owned temp directory."""
        server = self._server
        thread = self._thread
        self._server = None
        self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=2.0)
        if self._socket_dir is not None:
            sock_path = self._socket_dir / SOCKET_FILENAME
            sock_path.unlink(missing_ok=True)
            if self._owns_dir:
                shutil.rmtree(self._socket_dir, ignore_errors=True)
                self._socket_dir = None

    def __enter__(self) -> CrossbarProxy:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def forward(self, method: str, path: str, params: dict[str, Any], body: Any) -> Any:
        """Forward an already-allowlisted KG request upstream with host credentials.

        Successful GETs are cached in memory (schema for a day, reads for an hour)
        so repeated lookups from parallel nodes neither wait on nor spend the
        CROssBAR rate limit.
        """
        if method != "GET":
            return self._fetch(method, path, params, body)
        key = self._cache.key(path, params)
        hit, cached = self._cache.get(key)
        if hit:
            return cached
        payload = self._fetch(method, path, params, body)
        self._cache.put(key, payload, _cache_ttl(path))
        return payload

    def _fetch(self, method: str, path: str, params: dict[str, Any], body: Any) -> Any:
        """Send one request upstream under the host-wide gate."""
        url = f"{self.base_url}{path}"
        headers = (
            None
            if path == "/info"
            else {"Authorization": f"Bearer {self._api_key}", "Accept": "application/json"}
        )
        with _PROXY_GATE.semaphore:
            _PROXY_GATE.limiter.wait()
            try:
                if method == "GET":
                    return self.http.get_json(url, params=params or None, headers=headers)
                return self.http.post_json(url, body, headers=headers, idempotent=True)
            except HttpError as exc:
                redacted = _redact_secret(str(exc), self._api_key)
                raise HttpError(redacted, status=exc.status, transient=exc.transient) from exc


__all__ = [
    "ALLOWED_GET_PATHS",
    "ALLOWED_POST_PATHS",
    "MAX_POST_BODY_BYTES",
    "SOCKET_FILENAME",
    "CrossbarProxy",
]

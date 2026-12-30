"""CROssBAR v2 biomedical knowledge graph: entity search, neighbors and Cypher queries.

Integrates proteins, genes, small molecules, drugs, diseases, phenotypes,
pathways, GO terms, domains and side effects using Bioregistry CURIEs
(e.g. ``uniprot:P00519``). Use :meth:`Crossbar.schema_summary` to inspect
labels, :meth:`Crossbar.search_entities` to resolve names to CURIEs, and
:meth:`Crossbar.neighbors` or :meth:`Crossbar.cypher` to traverse the graph.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import threading
import urllib.parse
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from biokit._http import RETRYABLE_STATUS, HttpClient, HttpError, Page, _HostLimiter

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

DEFAULT_HOST = "crossbarv2.hubiodatalab.com"
ALLOWED_HOST_SUFFIX = ".hubiodatalab.com"
DEFAULT_BASE_URL = "https://crossbarv2.hubiodatalab.com/llm-staging/api/v1/kg"
DEFAULT_RATE_LIMIT_SEC = 1.05  # margin above self-service 60 req/min
MAX_CONCURRENT_REQUESTS = 2
MAX_ROWS = 500
DEFAULT_SEARCH_LIMIT = 20
DEFAULT_NEIGHBORS_LIMIT = 20
DEFAULT_CYPHER_LIMIT = 50
SCHEMA_CACHE_TTL = 86_400.0
READ_CACHE_TTL = 3_600.0
VALID_DIRECTIONS = frozenset({"in", "out", "both"})
_MAX_PROPS_PER_NODE = 6
#: Labels without their own full-text index, searched through a parent label's
#: index and then filtered back down to the label the caller asked for.
SEARCH_LABEL_ALIASES = {"Drug": "SmallMolecule", "Compound": "SmallMolecule"}
_ALIAS_OVERFETCH = 5
_MAX_TARGETS_PER_REL = 4


@dataclass
class _SharedGate:
    """Process-wide concurrency and rate-limit state shared across Crossbar instances."""

    semaphore: threading.BoundedSemaphore = field(
        default_factory=lambda: threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
    )
    limiter: _HostLimiter = field(default_factory=lambda: _HostLimiter(DEFAULT_RATE_LIMIT_SEC))

    def reset(self) -> None:
        """Replace semaphore and limiter with fresh instances (for test isolation)."""
        self.semaphore = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
        self.limiter = _HostLimiter(DEFAULT_RATE_LIMIT_SEC)


_GATE = _SharedGate()


def _validate_base_url(url: str) -> tuple[str, str]:
    """Ensure *url* is HTTPS on an approved HUBioDataLab host."""
    cleaned = url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    hostname = parsed.hostname or ""
    allowed_host = hostname == DEFAULT_HOST or hostname.endswith(ALLOWED_HOST_SUFFIX)
    if (
        parsed.scheme != "https"
        or parsed.port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
        or not hostname
        or not allowed_host
    ):
        raise ValueError(
            f"Refusing CROssBAR base_url {url!r}: must be HTTPS on {DEFAULT_HOST} "
            f"or *{ALLOWED_HOST_SUFFIX}"
        )
    return cleaned, hostname


def _require_non_empty(value: str, name: str) -> str:
    """Strip *value* and reject blanks."""
    cleaned = str(value).strip()
    if not cleaned:
        raise ValueError(f"{name} must not be empty")
    return cleaned


def _validate_limit(limit: int, *, maximum: int = MAX_ROWS) -> int:
    """Check that *limit* lies within ``1..maximum``."""
    if isinstance(limit, bool) or limit < 1 or limit > maximum:
        raise ValueError(f"limit must be between 1 and {maximum}")
    return limit


def _validate_curie(node_id: str) -> str:
    """Verify *node_id* carries a ``prefix:local`` CURIE."""
    cleaned = _require_non_empty(node_id, "node_id")
    prefix, sep, local = cleaned.partition(":")
    if not sep or not prefix.strip() or not local.strip():
        raise ValueError(
            f"Expected a CURIE like 'uniprot:P00519', got {node_id!r}; call search_entities() first."
        )
    return cleaned


def _error_detail(body: str) -> str:
    """Pull the human-readable ``detail`` out of a JSON error body, else return it as-is."""
    try:
        parsed = json.loads(body)
    except ValueError:
        return body
    if isinstance(parsed, dict) and isinstance(parsed.get("detail"), str):
        return str(parsed["detail"])
    return body


def _redact_secret(message: str, secret: str | None) -> str:
    """Replace any occurrence of *secret* in *message* with ``[REDACTED]``."""
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _format_node_lines(node_types: list[dict[str, Any]]) -> list[str]:
    """Summarise node labels, search property and top properties."""
    lines = ["Node labels:"]
    for item in node_types:
        label = str(item.get("label", "")).strip()
        if not label:
            continue
        search_prop = item.get("search_property")
        tag = f" [search: {search_prop}]" if search_prop else ""
        props = [str(p.get("name", "")) for p in (item.get("properties") or []) if p.get("name")]
        shown = ", ".join(props[:_MAX_PROPS_PER_NODE])
        extra = f", +{len(props) - _MAX_PROPS_PER_NODE}" if len(props) > _MAX_PROPS_PER_NODE else ""
        lines.append(f"  {label}{tag}: {shown}{extra}")
    return lines


def _format_relationship_lines(relationships: list[dict[str, Any]]) -> list[str]:
    """Group relationship triples by type so the full graph fits in one cell."""
    grouped: dict[str, list[str]] = {}
    for rel in relationships:
        rel_type = str(rel.get("type", "")).strip()
        src = str(rel.get("source", "")).strip()
        dst = str(rel.get("target", "")).strip()
        if not rel_type or not src or not dst:
            continue
        pair = f"{src}->{dst}"
        bucket = grouped.setdefault(rel_type, [])
        if pair not in bucket:
            bucket.append(pair)
    lines = [f"Relationship types ({len(grouped)}):"]
    for rel_type in sorted(grouped):
        pairs = grouped[rel_type]
        shown = ", ".join(pairs[:_MAX_TARGETS_PER_REL])
        extra = (
            f", +{len(pairs) - _MAX_TARGETS_PER_REL}" if len(pairs) > _MAX_TARGETS_PER_REL else ""
        )
        lines.append(f"  {rel_type}: {shown}{extra}")
    return lines


def _format_schema_summary(schema: Mapping[str, Any]) -> str:
    """Format the CROssBAR ``/schema`` payload into a compact, agent-readable index."""
    sections: list[str] = []
    node_types = schema.get("node_types")
    if isinstance(node_types, list) and node_types:
        sections.append("\n".join(_format_node_lines(node_types)))
    relationships = schema.get("relationships")
    if isinstance(relationships, list) and relationships:
        sections.append("\n".join(_format_relationship_lines(relationships)))
    vector_indexes = schema.get("vector_indexes")
    if isinstance(vector_indexes, list) and vector_indexes:
        v_lines = ["Vector indexes:"]
        for idx in vector_indexes:
            name = idx.get("index_name", "")
            label = idx.get("label", "")
            prop = idx.get("property", "")
            dims = idx.get("dimensions", "")
            v_lines.append(f"  {name} ({label}.{prop}, {dims}d)")
        sections.append("\n".join(v_lines))
    notes = schema.get("notes")
    if isinstance(notes, list) and notes:
        sections.append("Notes:\n" + "\n".join(f"  - {note}" for note in notes))
    return "\n\n".join(sections)


@dataclass(frozen=True)
class CypherResult:
    """Structured result from a read-only CROssBAR Cypher query."""

    columns: tuple[str, ...]
    rows: list[dict[str, Any]]
    truncated: bool = False

    def __len__(self) -> int:
        return len(self.rows)

    def summary(self) -> str:
        """One-line description suitable for showing to a model."""
        cols = ", ".join(self.columns) if self.columns else "(no columns)"
        head = f"{len(self.rows):,} rows ({cols})"
        if not self.truncated:
            return head
        return (
            f"{head} — TRUNCATED at server limit. "
            "Narrow the Cypher query (add filters or lower limit)."
        )


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 connection over a local Unix domain socket."""

    def __init__(self, socket_path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(self.timeout)
            sock.connect(self._socket_path)
        except OSError:
            sock.close()
            raise
        self.sock = sock


class _UnixSocketHttp:
    """Minimal HttpClient-compatible transport speaking to the host CROssBAR proxy."""

    def __init__(self, socket_path: str) -> None:
        self.socket_path = socket_path
        self.allowed_hosts: frozenset[str] = frozenset()

    def _send(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        timeout: float,
    ) -> Any:
        target = f"{path}?{urllib.parse.urlencode(params, doseq=True)}" if params else path
        headers = {"Accept": "application/json"}
        body: bytes | None = None
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn = _UnixHTTPConnection(self.socket_path, timeout=timeout)
        try:
            conn.request(method, target, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            status = resp.status
        except (OSError, http.client.HTTPException) as exc:
            raise HttpError(
                f"CROssBAR proxy error on {method} {path}: {exc}", transient=True
            ) from exc
        finally:
            conn.close()
        if status >= 400:
            raise HttpError(
                f"{status} from CROssBAR proxy {path}: {_error_detail(raw)[:300]}",
                status=status,
                transient=status in RETRYABLE_STATUS,
            )
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise HttpError(f"Unparseable body from proxy {path}: {exc}", transient=True) from exc

    def get_json(self, url: str, params: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
        return self._send("GET", url, params=params, timeout=float(kwargs.get("timeout", 60.0)))

    def post_json(self, url: str, json_body: Any = None, **kwargs: Any) -> Any:
        return self._send(
            "POST", url, json_body=json_body, timeout=float(kwargs.get("timeout", 60.0))
        )


class Crossbar:
    """Client for the CROssBAR v2 biomedical knowledge graph REST API."""

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        socket_path: Path | str | None = None,
        http: HttpClient | None = None,
    ) -> None:
        raw_sock = (
            str(socket_path).strip()
            if socket_path is not None
            else (os.getenv("CROSSBAR_SOCKET") or "").strip()
        )
        use_proxy = (
            http is None
            and bool(raw_sock)
            and (socket_path is not None or (api_key is None and base_url is None))
        )
        self._socket_path: str | None = raw_sock if use_proxy else None
        if use_proxy:
            self._api_key: str | None = None
            self.base_url = ""
            self._host = ""
            self.http: Any = _UnixSocketHttp(raw_sock)
            return
        raw_key = api_key if api_key is not None else os.getenv("CROSSBAR_API_KEY")
        self._api_key = (raw_key or "").strip() or None
        raw_base = (
            base_url
            if base_url is not None
            else (os.getenv("CROSSBAR_BASE_URL") or DEFAULT_BASE_URL)
        )
        self.base_url, self._host = _validate_base_url(raw_base)
        self.http = http or HttpClient(allowed_hosts=[self._host], cache_dir=cache_dir)

    def __repr__(self) -> str:
        if self._socket_path is not None:
            return f"Crossbar(socket_path={self._socket_path!r}, authenticated=True)"
        return f"Crossbar(base_url={self.base_url!r}, authenticated={self._api_key is not None})"

    def _auth_headers(self) -> dict[str, str]:
        if self._socket_path is not None:
            return {"Accept": "application/json"}
        if not self._api_key:
            raise ValueError(
                "CROSSBAR_API_KEY is not set. Pass api_key=... or set CROSSBAR_API_KEY."
            )
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }

    def _call_gated(self, fn: Callable[[], Any]) -> Any:
        with _GATE.semaphore:
            if self._socket_path is None:
                # Through the proxy, the host spaces requests for every sandbox
                # at once, so a second wait here would only slow cache hits.
                _GATE.limiter.wait()
            try:
                return fn()
            except HttpError as exc:
                redacted = _redact_secret(str(exc), self._api_key)
                if exc.status == 401:
                    raise HttpError(
                        f"CROssBAR rejected CROSSBAR_API_KEY (401 Unauthorized): {redacted}",
                        status=401,
                        transient=False,
                    ) from exc
                raise HttpError(redacted, status=exc.status, transient=exc.transient) from exc

    @staticmethod
    def _expect_dict(data: Any, endpoint: str) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise TypeError(f"Unexpected CROssBAR {endpoint} response: expected JSON object")
        return data

    def _get(
        self,
        endpoint: str,
        *,
        params: Mapping[str, Any] | None = None,
        auth: bool = True,
        cache_ttl: float | None = None,
    ) -> dict[str, Any]:
        headers = self._auth_headers() if auth else None
        url = f"{self.base_url}{endpoint}"
        data = self._call_gated(
            lambda: self.http.get_json(url, params=params, headers=headers, cache_ttl=cache_ttl)
        )
        return self._expect_dict(data, endpoint)

    def info(self) -> dict[str, Any]:
        """Return public server metadata, rate limits and query ceilings (no API key needed)."""
        return self._get("/info", auth=False)

    def schema(self) -> dict[str, Any]:
        """Return the full CROssBAR graph schema (node types, relationships, indexes)."""
        return self._get("/schema", cache_ttl=SCHEMA_CACHE_TTL)

    def schema_summary(self) -> str:
        """Return a compact text summary of labels, relationships and vector indexes."""
        return _format_schema_summary(self.schema())

    def search_entities(
        self, query: str, *, label: str | None = None, limit: int = DEFAULT_SEARCH_LIMIT
    ) -> Page:
        """Full-text search turning an entity name into CURIEs (``label`` e.g. Protein, Drug)."""
        checked_limit = _validate_limit(limit)
        wanted = _require_non_empty(label, "label") if label is not None else None
        index_label = SEARCH_LABEL_ALIASES.get(wanted, wanted) if wanted else None
        fetch = checked_limit
        if wanted is not None and index_label != wanted:
            fetch = min(checked_limit * _ALIAS_OVERFETCH, MAX_ROWS)
        params: dict[str, Any] = {"q": _require_non_empty(query, "query"), "limit": fetch}
        if index_label is not None:
            params["label"] = index_label
        data = self._get("/entities/search", params=params, cache_ttl=READ_CACHE_TTL)
        hits = list(data.get("hits") or [])
        server_full = len(hits) >= fetch
        if wanted is not None and index_label != wanted:
            hits = [hit for hit in hits if wanted in (hit.get("labels") or ())]
        truncated = server_full or len(hits) > checked_limit
        return Page(
            records=hits[:checked_limit],
            truncated=truncated,
            pages_fetched=1,
            cap_reason=f"limit={checked_limit}" if truncated else None,
        )

    def get_node(self, label: str, node_id: str) -> dict[str, Any] | None:
        """Fetch one node and its properties by label and CURIE, or ``None`` if absent."""
        params = {"label": _require_non_empty(label, "label"), "id": _validate_curie(node_id)}
        try:
            return self._get("/node", params=params, cache_ttl=READ_CACHE_TTL)
        except HttpError as exc:
            if exc.status == 404:
                return None
            raise

    def neighbors(
        self,
        label: str,
        node_id: str,
        *,
        relationship_type: str | None = None,
        neighbor_label: str | None = None,
        direction: str = "both",
        limit: int = DEFAULT_NEIGHBORS_LIMIT,
    ) -> Page:
        """Walk a node's incident relationships, filtered by type, neighbour label and direction."""
        cleaned_dir = direction.strip().lower()
        if cleaned_dir not in VALID_DIRECTIONS:
            raise ValueError(f"direction must be one of {sorted(VALID_DIRECTIONS)}")
        checked_limit = _validate_limit(limit)
        params: dict[str, Any] = {
            "label": _require_non_empty(label, "label"),
            "id": _validate_curie(node_id),
            "direction": cleaned_dir,
            "limit": checked_limit,
        }
        if relationship_type is not None:
            params["relationship_type"] = _require_non_empty(relationship_type, "relationship_type")
        if neighbor_label is not None:
            params["neighbor_label"] = _require_non_empty(neighbor_label, "neighbor_label")
        data = self._get("/neighbors", params=params, cache_ttl=READ_CACHE_TTL)
        items = list(data.get("neighbors") or [])
        truncated = bool(data.get("truncated", False))
        return Page(
            records=items,
            truncated=truncated,
            pages_fetched=1,
            cap_reason=f"limit={checked_limit}" if truncated else None,
        )

    def cypher(
        self,
        query: str,
        *,
        parameters: Mapping[str, Any] | None = None,
        limit: int = DEFAULT_CYPHER_LIMIT,
        timeout: float = 60.0,
    ) -> CypherResult:
        """Execute a parameterised read-only Cypher query against CROssBAR v2."""
        payload = {
            "query": _require_non_empty(query, "query"),
            "parameters": dict(parameters or {}),
            "limit": _validate_limit(limit),
        }
        headers = self._auth_headers()
        url = f"{self.base_url}/cypher"
        data = self._expect_dict(
            self._call_gated(
                lambda: self.http.post_json(
                    url, payload, headers=headers, timeout=timeout, idempotent=True
                )
            ),
            "/cypher",
        )
        return CypherResult(
            columns=tuple(str(col) for col in (data.get("columns") or ())),
            rows=list(data.get("rows") or ()),
            truncated=bool(data.get("truncated", False)),
        )


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_HOST",
    "MAX_ROWS",
    "SEARCH_LABEL_ALIASES",
    "Crossbar",
    "CypherResult",
]

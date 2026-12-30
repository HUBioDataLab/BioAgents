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
import textwrap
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
DEFAULT_CYPHER_LIMIT = 500  # the server's max_rows; a lower default silently cut joins
SCHEMA_CACHE_TTL = 86_400.0
READ_CACHE_TTL = 3_600.0
VALID_DIRECTIONS = frozenset({"in", "out", "both"})
_SUMMARY_WIDTH = 100
_DETAIL_HINT = (
    "schema_summary('<Label>') shows one label's property types, its relationships "
    "with endpoints and edge properties, and its vector indexes."
)
#: Labels without their own full-text index, searched through a parent label's
#: index and then filtered back down to the label the caller asked for.
SEARCH_LABEL_ALIASES = {"Drug": "SmallMolecule", "Compound": "SmallMolecule"}
_ALIAS_OVERFETCH = 5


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


def _property_names(item: Mapping[str, Any]) -> list[str]:
    """Property names worth showing: everything but ``id`` and embedding vectors."""
    names = (str(p.get("name", "")).strip() for p in (item.get("properties") or []))
    return [n for n in names if n and n != "id" and not n.endswith("_embedding")]


def _search_tag(label: str, item: Mapping[str, Any], searchable: set[str]) -> str:
    """Mark labels ``search_entities`` can resolve, directly or through an alias."""
    if item.get("search_property"):
        return " *"
    alias = SEARCH_LABEL_ALIASES.get(label)
    return f" *(via {alias})" if alias in searchable else ""


def _searchable_labels(node_types: list[dict[str, Any]]) -> set[str]:
    return {str(item.get("label", "")) for item in node_types if item.get("search_property")}


def _format_node_lines(node_types: list[dict[str, Any]]) -> list[str]:
    """One line per label listing every filterable property, so none hide behind a cap."""
    searchable = _searchable_labels(node_types)
    lines = ["Node labels (every node has a CURIE `id`; * = findable with search_entities):"]
    for item in node_types:
        label = str(item.get("label", "")).strip()
        if not label:
            continue
        props = ", ".join(_property_names(item)) or "(id only)"
        lines.append(f"  {label}{_search_tag(label, item, searchable)}: {props}")
    return lines


def _relationship_type_names(relationships: list[dict[str, Any]]) -> list[str]:
    names = {str(rel.get("type", "")).strip() for rel in relationships}
    return sorted(name for name in names if name)


def _format_relationship_lines(relationships: list[dict[str, Any]]) -> list[str]:
    """Every relationship type by name; endpoints live in the per-label view."""
    names = _relationship_type_names(relationships)
    wrapped = textwrap.fill(
        ", ".join(names),
        width=_SUMMARY_WIDTH,
        initial_indent="  ",
        subsequent_indent="  ",
        break_long_words=False,
        break_on_hyphens=False,
    )
    return [f"Relationship types ({len(names)}):", wrapped]


def _format_schema_summary(schema: Mapping[str, Any]) -> str:
    """Format ``/schema`` into an index short enough to survive observation clipping."""
    sections: list[str] = []
    node_types = schema.get("node_types")
    if isinstance(node_types, list) and node_types:
        sections.append("\n".join(_format_node_lines(node_types)))
    relationships = schema.get("relationships")
    if isinstance(relationships, list) and relationships:
        sections.append("\n".join(_format_relationship_lines(relationships)))
    notes = schema.get("notes")
    if isinstance(notes, list) and notes:
        sections.append("Notes:\n" + "\n".join(f"  - {note}" for note in notes))
    if sections:
        sections.append(_DETAIL_HINT)
    return "\n\n".join(sections)


def _typed(props: Any) -> str:
    items = [f"{p.get('name')}: {p.get('type', '?')}" for p in (props or []) if p.get("name")]
    return ", ".join(items)


def _relationship_props(schema: Mapping[str, Any]) -> dict[str, str]:
    rel_types = schema.get("relationship_types")
    if not isinstance(rel_types, list):
        return {}
    return {str(r.get("type", "")): _typed(r.get("properties")) for r in rel_types}


def _format_edges(schema: Mapping[str, Any], label: str) -> list[str]:
    """Relationships touching *label*, each with its far endpoint and edge properties."""
    rel_props = _relationship_props(schema)
    lines: list[str] = []
    for rel in schema.get("relationships") or []:
        rel_type = str(rel.get("type", "")).strip()
        src = str(rel.get("source", "")).strip()
        dst = str(rel.get("target", "")).strip()
        if not rel_type:
            continue
        if src == label:
            edge = f"  (:{label})-[:{rel_type}]->(:{dst})"
        elif dst == label:
            edge = f"  (:{src})-[:{rel_type}]->(:{label})"
        else:
            continue
        extra = rel_props.get(rel_type)
        lines.append(f"{edge}  {{{extra}}}" if extra else edge)
    return lines


def _format_label_detail(schema: Mapping[str, Any], label: str) -> str:
    """Everything the schema says about one label: typed properties, edges, vectors."""
    node_types = [n for n in schema.get("node_types") or [] if isinstance(n, dict)]
    item = next((n for n in node_types if str(n.get("label", "")) == label), None)
    if item is None:
        known = ", ".join(sorted(str(n.get("label", "")) for n in node_types))
        raise ValueError(f"Unknown CROssBAR label {label!r}; known labels: {known}")
    search_prop = item.get("search_property")
    alias = SEARCH_LABEL_ALIASES.get(label)
    if search_prop:
        search = f"search_entities(label={label!r}) matches on {search_prop}"
    elif alias in _searchable_labels(node_types):
        search = f"search_entities(label={label!r}) searches the {alias} index"
    else:
        search = "not full-text searchable; reach it through relationships or Cypher"
    lines = [f"{label} ({search})", f"Properties: {_typed(item.get('properties'))}"]
    edges = _format_edges(schema, label)
    lines.append("Relationships {edge properties}:" if edges else "Relationships: none")
    lines.extend(edges)
    vectors = [v for v in schema.get("vector_indexes") or [] if v.get("label") == label]
    lines.extend(
        f"Vector index: {v.get('index_name')} ({v.get('property')}, {v.get('dimensions')}d)"
        for v in vectors
    )
    return "\n".join(lines)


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
        if not self.rows:
            return (
                f"{head} — if you expected matches, check every label, relationship type "
                "and property against schema_summary(label): Cypher matches nothing, "
                "without an error, for names the graph does not have."
            )
        if not self.truncated:
            return head
        return (
            f"{head} — TRUNCATED at the row limit; these rows are NOT the full answer. "
            f"Page through it in one query: add ORDER BY and SKIP $skip LIMIT {MAX_ROWS}, "
            f"and repeat with skip += {MAX_ROWS} until a page is short."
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

    def schema_summary(self, label: str | None = None) -> str:
        """Compact index of every label's properties and relationship type; pass ``label`` for detail."""
        schema = self.schema()
        if label is None:
            return _format_schema_summary(schema)
        return _format_label_detail(schema, _require_non_empty(label, "label"))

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

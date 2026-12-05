"""Reading a directory of benchmark runs back as one table.

Every run already writes a ``run.json``. Turning those into the table a
comparison is actually argued from was, until now, a thing done by hand each
time — which is how a stale number survives into a README. This is the one
place that reads them, so a claim about the benchmark can be regenerated
rather than remembered.

Money, not only tokens: tokens are the right unit for comparing two systems
and the wrong one for a budget, because output costs several times input and
a cached input token a fraction of a fresh one.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bioagents.core.pricing import price_for

#: Shown when a run predates cost tracking, or used a model with no price.
UNPRICED = "unpriced"


@dataclass(frozen=True)
class Row:
    """One case's outcome, in the units a reader compares on."""

    case: str
    outcome: str
    wall_sec: float
    model_sec: float
    sandbox_sec: float
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    calls: int | None
    cost_usd: float | None
    missing: tuple[str, ...]

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cache_share(self) -> float | None:
        if not self.input_tokens:
            return None
        return self.cached_tokens / self.input_tokens


def estimate_cost(row: Row, model: str) -> float | None:
    """What *row* would cost at *model*'s rates, for a run recorded without one.

    An upper bound when the cache split was never recorded: every input token
    is priced as fresh. Reported separately from a measured cost, because a
    bound presented as a measurement is the kind of number that ends up in a
    table nobody can defend.
    """
    price = price_for(model)
    if price is None:
        return None
    return price.of(row.input_tokens, row.output_tokens, row.cached_tokens)


def read_runs(root: Path) -> list[Row]:
    """Every ``run.json`` under *root*, in directory order."""
    rows: list[Row] = []
    for path in sorted(root.glob("*/run.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for result in payload.get("results", []):
            rows.append(_row(result))
    return rows


def _row(result: dict[str, Any]) -> Row:
    usage = result.get("token_usage") or {}
    timing = result.get("time_breakdown") or {}
    return Row(
        case=str(result.get("use_case_id", "?")),
        outcome=str(result.get("failure_mode", "?")),
        wall_sec=float(result.get("execution_time") or 0.0),
        model_sec=float(timing.get("model_sec") or 0.0),
        sandbox_sec=float(timing.get("sandbox_sec") or 0.0),
        input_tokens=int(usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
        cached_tokens=int(usage.get("cached_tokens") or 0),
        calls=usage.get("calls"),
        cost_usd=usage.get("cost_usd"),
        missing=tuple(result.get("missing_deliverables") or ()),
    )


def render(rows: list[Row], *, estimate_with: str | None = None) -> str:
    """The table, as aligned text."""
    header = (
        "case",
        "outcome",
        "wall",
        "model",
        "sandbox",
        "in",
        "out",
        "cached",
        "calls",
        "cost",
        "missing",
    )
    body: list[tuple[str, ...]] = []
    for row in rows:
        cost = row.cost_usd
        marker = ""
        if cost is None and estimate_with:
            cost = estimate_cost(row, estimate_with)
            marker = "≤"
        body.append(
            (
                row.case,
                row.outcome,
                f"{row.wall_sec:.0f}s",
                f"{row.model_sec:.0f}s",
                f"{row.sandbox_sec:.0f}s",
                f"{row.input_tokens:,}",
                f"{row.output_tokens:,}",
                "-" if row.cache_share is None else f"{row.cache_share:.0%}",
                "-" if row.calls is None else str(row.calls),
                UNPRICED if cost is None else f"{marker}${cost:.4f}",
                ", ".join(row.missing) or "-",
            )
        )

    widths = [
        max(len(h), *(len(r[i]) for r in body)) if body else len(h) for i, h in enumerate(header)
    ]
    lines = [
        " | ".join(h.ljust(w) for h, w in zip(header, widths, strict=True)),
        "-+-".join("-" * w for w in widths),
    ]
    lines += [" | ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in body]

    priced = [
        row.cost_usd if row.cost_usd is not None else estimate_cost(row, estimate_with or "")
        for row in rows
    ]
    known = [c for c in priced if c is not None]
    if known:
        bound = "≤" if any(row.cost_usd is None for row in rows) else ""
        lines.append("")
        lines.append(
            f"{len(rows)} cases, {sum(r.total_tokens for r in rows):,} tokens, "
            f"{bound}${sum(known):.4f}"
            + (f" ({len(rows) - len(known)} unpriced)" if len(known) < len(rows) else "")
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bioagents-table", description="Summarise a directory of benchmark runs."
    )
    parser.add_argument("directory", type=Path, help="A --out directory from bioagents-bench.")
    parser.add_argument(
        "--estimate-with",
        metavar="MODEL",
        help=(
            "Price runs that recorded no cost at this model's rates. Marked with "
            "an upper-bound sign: without a recorded cache split every input "
            "token is priced as fresh."
        ),
    )
    arguments = parser.parse_args(argv)
    rows = read_runs(arguments.directory)
    if not rows:
        parser.error(f"no run.json under {arguments.directory}")
    print(render(rows, estimate_with=arguments.estimate_with))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

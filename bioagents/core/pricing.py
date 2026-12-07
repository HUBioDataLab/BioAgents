"""What a run cost in money, not only in tokens.

Tokens are the honest unit for comparing two systems, but they are not the
unit anyone budgets in, and a token is not a fixed price: a cached input
token on this project's default model costs a fifth of a fresh one, and an
output token costs more than three times one. A run reported in tokens alone
hides both.

Prices come from the provider, never from this file's guesses. litellm knows
the major hosted models; OpenRouter publishes a price list for everything it
serves, which litellm often does not have. A model neither can price is
reported as unpriced rather than as free — a zero here would quietly become a
claim in a benchmark table.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

#: OpenRouter's public catalogue. No key, no user data: a price list.
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

#: Where the fetched list is kept, so a benchmark does not re-fetch per run.
CACHE_PATH = Path(
    os.environ.get("BIOAGENTS_PRICE_CACHE")
    or Path.home() / ".cache" / "bioagents" / "openrouter-prices.json"
)

#: How long a cached price list is trusted. Prices move; a week-old number
#: quoted to four decimal places would be worse than no number.
CACHE_TTL_SEC = 7 * 24 * 3600

#: Seconds to wait for the catalogue. It is an optimisation, not a dependency.
FETCH_TIMEOUT_SEC = 10.0

_catalogue: dict[str, Price] | None = None


@dataclass(frozen=True)
class Price:
    """USD per token, by kind. Cached input is usually much cheaper."""

    input_usd: float
    output_usd: float
    cached_input_usd: float = 0.0

    def of(self, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> float:
        """What those tokens cost.

        ``cached_tokens`` is a subset of ``prompt_tokens`` — every provider
        reports it that way — so the fresh input is the difference. Treating
        them as separate additions would bill the cached ones twice.
        """
        fresh = max(0, prompt_tokens - cached_tokens)
        return (
            fresh * self.input_usd
            + cached_tokens * self.cached_input_usd
            + completion_tokens * self.output_usd
        )


#: OpenRouter's suffix for a variant that is genuinely free of charge.
FREE_SUFFIX = ":free"


def _from_litellm(model: str) -> Price | None:
    try:
        import litellm

        info = litellm.get_model_info(model)
    except Exception:  # unmapped models raise; that is an answer, not an error  # noqa: BLE001
        return None
    inp = info.get("input_cost_per_token")
    out = info.get("output_cost_per_token")
    if not isinstance(inp, int | float) or not isinstance(out, int | float):
        return None
    if inp == 0 and out == 0 and not model.endswith(FREE_SUFFIX):
        # litellm lists paid models it has no rate for at 0/0. Taken at face
        # value that bills a run at $0.00, which reads as a measurement.
        return None
    cached = info.get("cache_read_input_token_cost")
    return Price(
        input_usd=float(inp),
        output_usd=float(out),
        cached_input_usd=float(cached) if isinstance(cached, int | float) else float(inp),
    )


def _read_cache() -> dict[str, dict[str, str]] | None:
    try:
        if time.time() - CACHE_PATH.stat().st_mtime > CACHE_TTL_SEC:
            return None
        payload = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _fetch_openrouter() -> dict[str, dict[str, str]] | None:
    # Checked rather than assumed: urlopen will happily open file:// and
    # ftp://, and the URL above is a module constant anyone can edit. The
    # guard is what makes this call safe; the constant only makes it correct.
    if not OPENROUTER_MODELS_URL.startswith("https://"):
        logger.warning("refusing to fetch prices over %r", OPENROUTER_MODELS_URL.split(":")[0])
        return None
    request = urllib.request.Request(OPENROUTER_MODELS_URL, headers={"Accept": "application/json"})
    try:
        # Scheme verified as https:// directly above.
        with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_SEC) as response:  # nosec B310
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as error:
        logger.info("could not fetch OpenRouter prices (%s); runs will be unpriced", error)
        return None
    prices = {
        entry["id"]: entry["pricing"]
        for entry in body.get("data", [])
        if isinstance(entry, dict) and isinstance(entry.get("pricing"), dict) and entry.get("id")
    }
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(prices), encoding="utf-8")
    except OSError:
        pass  # a cache that cannot be written is slower, not wrong
    return prices


def _openrouter_catalogue() -> dict[str, Price]:
    global _catalogue  # process-wide memo  # noqa: PLW0603
    if _catalogue is not None:
        return _catalogue
    raw = _read_cache()
    if raw is None:
        raw = _fetch_openrouter() or {}
    catalogue: dict[str, Price] = {}
    for name, pricing in raw.items():
        try:
            inp = float(pricing["prompt"])
            out = float(pricing["completion"])
        except (KeyError, TypeError, ValueError):
            continue
        try:
            cached = float(pricing.get("input_cache_read", inp))
        except (TypeError, ValueError):
            cached = inp
        catalogue[name] = Price(input_usd=inp, output_usd=out, cached_input_usd=cached)
    _catalogue = catalogue
    return catalogue


def forget_prices() -> None:
    """Drop the in-process catalogue. For tests."""
    global _catalogue  # process-wide memo  # noqa: PLW0603
    _catalogue = None


def price_for(model: str) -> Price | None:
    """What one token of *model* costs, or None if nobody will say.

    litellm first, because it is already a dependency and covers the hosted
    models directly. Then OpenRouter's catalogue, which prices the models
    litellm has not mapped — this project's default among them.
    """
    direct = _from_litellm(model)
    if direct is not None:
        return direct
    catalogue = _openrouter_catalogue()
    # "openrouter/z-ai/glm-5.3-flash" is litellm's name for "z-ai/glm-5.3-flash".
    for candidate in (model, model.removeprefix("openrouter/")):
        found = catalogue.get(candidate)
        if found is not None:
            return found
    return None


def cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0
) -> float | None:
    """What one call cost, or None when the model has no published price."""
    price = price_for(model)
    if price is None:
        return None
    return price.of(prompt_tokens, completion_tokens, cached_tokens)


__all__ = [
    "CACHE_PATH",
    "CACHE_TTL_SEC",
    "OPENROUTER_MODELS_URL",
    "Price",
    "cost_usd",
    "forget_prices",
    "price_for",
]

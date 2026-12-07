"""Model access: one small protocol, a litellm-backed default, tiered routing.

The previous tree reached models through langchain chat wrappers, a rate
limiter, a timeout runnable and a smolagents adapter stacked on top of each
other. Four layers, each of which could time a call out, and the benchmark
showed them disagreeing about deadlines.

What a run actually needs is: send messages, get text back, know what it cost.
That is :class:`Chat`. Everything else — retries, routing, budgeting — is
built on top rather than buried inside.

Routing is by tier, not by name. ``plan`` and ``execute`` get the strong model;
``retrieve`` and ``assure`` get the cheap one. Cost falls because the
high-volume narrow work no longer pays strong-model prices for every token it
reads, which is the one place multi-agent genuinely beats a single loop.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from bioagents.core.pricing import cost_usd

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

#: Model per tier, overridable by environment. The defaults name the tiers'
#: intent rather than hiding it in a config file nobody reads.
#: Which variable configures each tier, and what it falls back to. Read when
#: a model is asked for rather than when this module loads: the console
#: scripts load ``.env`` after the first import, so a table built here froze
#: the defaults below and a filled-in ``.env`` was ignored in silence.
TIER_SETTINGS: dict[str, tuple[str, str]] = {
    "plan": ("BIOAGENTS_MODEL_STRONG", "gpt-5.1"),
    "execute": ("BIOAGENTS_MODEL_STRONG", "gpt-5.1"),
    "report": ("BIOAGENTS_MODEL_MID", "gpt-5.1-mini"),
    "retrieve": ("BIOAGENTS_MODEL_CHEAP", "gpt-5.1-mini"),
    "assure": ("BIOAGENTS_MODEL_CHEAP", "gpt-5.1-mini"),
}

DEFAULT_TIMEOUT_SEC = 180.0

#: Reasoning efforts the providers accept. ``off`` is not among them: asked
#: to disable reasoning entirely, OpenRouter answers "Reasoning is mandatory"
#: for this model.
REASONING_EFFORTS = frozenset({"low", "medium", "high"})


def reasoning_options() -> dict[str, Any]:
    """Request options for ``BIOAGENTS_REASONING_EFFORT``, or none at all.

    Reasoning is where this system's output budget goes. Measured on the
    benchmark's own model, a 66-token prompt returned 24,842 completion
    tokens of which 23,344 were reasoning the caller never sees, and across
    every recorded run the code an agent actually writes is between 3.5%
    and 20% of output tokens. At ``low`` the same prompt cost 313 tokens
    rather than 2,355.

    Unset sends nothing, which is the default: cheaper reasoning may also
    be worse reasoning, and that is a question for a measured comparison
    rather than for a default. Until one is run, a request made with this
    unset is byte-identical to one made before it existed.

    Raises:
        ValueError: for an effort no provider accepts. Sending one would
            fail every call in the run, a long way from the line that set
            it.
    """
    import os

    effort = (os.getenv("BIOAGENTS_REASONING_EFFORT") or "").strip().lower()
    if not effort:
        return {}
    if effort not in REASONING_EFFORTS:
        raise ValueError(
            f"BIOAGENTS_REASONING_EFFORT={effort!r} is not one of "
            f"{', '.join(sorted(REASONING_EFFORTS))}"
        )
    return {"extra_body": {"reasoning": {"effort": effort}}}


@dataclass(frozen=True)
class Message:
    """One turn. ``role`` is ``system``, ``user`` or ``assistant``."""

    role: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Reply:
    """What a model returned, with what it cost in tokens and in seconds."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    #: How long the call took. Tokens say what a run cost; this says why it
    #: took as long as it did, which is a different question and the one the
    #: benchmark kept raising.
    elapsed_sec: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Chat(Protocol):
    """Send messages, get text back. The whole model interface."""

    def __call__(
        self, messages: Sequence[Message], *, model: str, timeout: float = DEFAULT_TIMEOUT_SEC
    ) -> Reply: ...


@dataclass
class Usage:
    """What a whole run spent, safe to update from several agents at once.

    Tokens and seconds both live here because they answer the two questions a
    run raises, and because every agent already holds this object. The time
    split is what turns "we are slower than the single-agent baseline" from an
    opinion into a measurement: if the model hours dominate, the fix is fewer
    or cheaper calls; if the sandbox does, the fix is the sandbox.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    calls: int = 0
    #: Seconds spent waiting for models, summed across threads.
    model_sec: float = 0.0
    #: Seconds spent running code in the sandbox, summed across threads.
    sandbox_sec: float = 0.0
    by_model: dict[str, int] = field(default_factory=dict)
    #: USD, summed per call at that call's model and cache split. Tokens do
    #: not convert to money at one rate: an output token costs several times
    #: an input one and a cached input token a fraction of a fresh one, so a
    #: run's price cannot be recovered from its totals afterwards.
    cost_usd: float = 0.0
    #: Calls whose model has no published price. A run with any of these
    #: reports a floor, not a cost, and says so rather than rounding to zero.
    unpriced_calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, reply: Reply) -> None:
        # Priced outside the lock: it may consult a catalogue, and no other
        # thread's accounting should wait on that.
        spent = cost_usd(
            reply.model, reply.prompt_tokens, reply.completion_tokens, reply.cached_tokens
        )
        with self._lock:
            self.prompt_tokens += reply.prompt_tokens
            self.completion_tokens += reply.completion_tokens
            self.cached_tokens += reply.cached_tokens
            self.calls += 1
            self.model_sec += reply.elapsed_sec
            self.by_model[reply.model] = self.by_model.get(reply.model, 0) + reply.total_tokens
            if spent is None:
                self.unpriced_calls += 1
            else:
                self.cost_usd += spent

    def add_sandbox(self, seconds: float) -> None:
        """Record time spent executing a cell."""
        with self._lock:
            self.sandbox_sec += seconds

    def breakdown(self, wall_sec: float) -> dict[str, float]:
        """Where *wall_sec* went.

        Nodes run in parallel, so the parts can add up to more than the whole:
        four agents each waiting ten seconds spend forty seconds of model time
        in ten seconds of wall-clock. ``other_sec`` is therefore clamped at
        zero rather than going negative, and a share above 1.0 is the signal
        that the run really was parallel.
        """
        accounted = self.model_sec + self.sandbox_sec
        return {
            "wall_sec": wall_sec,
            "model_sec": self.model_sec,
            "sandbox_sec": self.sandbox_sec,
            "other_sec": max(0.0, wall_sec - accounted),
            "model_share": (self.model_sec / wall_sec) if wall_sec > 0 else 0.0,
            "sandbox_share": (self.sandbox_sec / wall_sec) if wall_sec > 0 else 0.0,
        }

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def summary(self) -> str:
        cached = (
            f", {self.cached_tokens:,} cached ({self.cached_tokens / self.prompt_tokens:.0%})"
            if self.prompt_tokens
            else ""
        )
        price = f"${self.cost_usd:.4f}" + (
            f"+ ({self.unpriced_calls} calls unpriced)" if self.unpriced_calls else ""
        )
        return (
            f"{self.calls} calls, {self.total_tokens:,} tokens "
            f"({self.prompt_tokens:,} in / {self.completion_tokens:,} out{cached}), "
            f"{price}, {self.model_sec:.1f}s model / {self.sandbox_sec:.1f}s sandbox"
        )


def model_for(tier: str) -> str:
    """The model a tier routes to.

    Read from the environment on every call, so configuration loaded after
    this module was imported still applies.

    Raises:
        KeyError: for an unknown tier, rather than silently falling back to the
            strong model — a mis-tiered role would then quietly cost 20x.
    """
    variable, default = TIER_SETTINGS[tier]
    # `or default`, not getenv's default: a variable exported empty is an
    # unset variable, not a request for a model with no name.
    return os.getenv(variable) or default


def tier_models() -> dict[str, str]:
    """What every tier routes to right now, for showing in the admin UI."""
    return {tier: model_for(tier) for tier in TIER_SETTINGS}


class LitellmChat:
    """The default :class:`Chat`, over litellm so any provider works.

    litellm is already a dependency and speaks OpenAI, Anthropic, Gemini and
    the rest from one call signature, so provider choice stays an environment
    variable rather than four wrapper classes.
    """

    def __init__(self, *, api_base: str | None = None, extra: dict[str, Any] | None = None) -> None:
        self.api_base = api_base
        # An explicit `extra` wins: a caller that named the parameter meant
        # it, and the environment is the default, not an override.
        self.extra = dict(extra) if extra else reasoning_options()

    def __call__(
        self, messages: Sequence[Message], *, model: str, timeout: float = DEFAULT_TIMEOUT_SEC
    ) -> Reply:
        import litellm

        started = time.monotonic()
        response = litellm.completion(
            model=model,
            messages=[m.as_dict() for m in messages],
            timeout=timeout,
            api_base=self.api_base,
            **self.extra,
        )
        elapsed = time.monotonic() - started
        usage = getattr(response, "usage", None)
        details = getattr(usage, "prompt_tokens_details", None)
        return Reply(
            text=response.choices[0].message.content or "",
            model=model,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            cached_tokens=int(getattr(details, "cached_tokens", 0) or 0),
            elapsed_sec=elapsed,
        )


__all__ = [
    "DEFAULT_TIMEOUT_SEC",
    "TIER_SETTINGS",
    "Chat",
    "LitellmChat",
    "Message",
    "Reply",
    "Usage",
    "model_for",
    "reasoning_options",
    "tier_models",
]

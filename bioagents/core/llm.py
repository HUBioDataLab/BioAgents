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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

#: Model per tier, overridable by environment. The defaults name the tiers'
#: intent rather than hiding it in a config file nobody reads.
TIER_MODELS: dict[str, str] = {
    "plan": os.getenv("BIOAGENTS_MODEL_STRONG", "gpt-5.1"),
    "execute": os.getenv("BIOAGENTS_MODEL_STRONG", "gpt-5.1"),
    "report": os.getenv("BIOAGENTS_MODEL_MID", "gpt-5.1-mini"),
    "retrieve": os.getenv("BIOAGENTS_MODEL_CHEAP", "gpt-5.1-mini"),
    "assure": os.getenv("BIOAGENTS_MODEL_CHEAP", "gpt-5.1-mini"),
}

DEFAULT_TIMEOUT_SEC = 180.0


@dataclass(frozen=True)
class Message:
    """One turn. ``role`` is ``system``, ``user`` or ``assistant``."""

    role: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Reply:
    """What a model returned, with what it cost."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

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
    """Running token count for a whole run, safe to update from several agents."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    calls: int = 0
    by_model: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, reply: Reply) -> None:
        with self._lock:
            self.prompt_tokens += reply.prompt_tokens
            self.completion_tokens += reply.completion_tokens
            self.cached_tokens += reply.cached_tokens
            self.calls += 1
            self.by_model[reply.model] = self.by_model.get(reply.model, 0) + reply.total_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def summary(self) -> str:
        cached = (
            f", {self.cached_tokens:,} cached ({self.cached_tokens / self.prompt_tokens:.0%})"
            if self.prompt_tokens
            else ""
        )
        return (
            f"{self.calls} calls, {self.total_tokens:,} tokens "
            f"({self.prompt_tokens:,} in / {self.completion_tokens:,} out{cached})"
        )


def model_for(tier: str) -> str:
    """The model a tier routes to.

    Raises:
        KeyError: for an unknown tier, rather than silently falling back to the
            strong model — a mis-tiered role would then quietly cost 20x.
    """
    return TIER_MODELS[tier]


class LitellmChat:
    """The default :class:`Chat`, over litellm so any provider works.

    litellm is already a dependency and speaks OpenAI, Anthropic, Gemini and
    the rest from one call signature, so provider choice stays an environment
    variable rather than four wrapper classes.
    """

    def __init__(self, *, api_base: str | None = None, extra: dict[str, Any] | None = None) -> None:
        self.api_base = api_base
        self.extra = dict(extra or {})

    def __call__(
        self, messages: Sequence[Message], *, model: str, timeout: float = DEFAULT_TIMEOUT_SEC
    ) -> Reply:
        import litellm

        response = litellm.completion(
            model=model,
            messages=[m.as_dict() for m in messages],
            timeout=timeout,
            api_base=self.api_base,
            **self.extra,
        )
        usage = getattr(response, "usage", None)
        details = getattr(usage, "prompt_tokens_details", None)
        return Reply(
            text=response.choices[0].message.content or "",
            model=model,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            cached_tokens=int(getattr(details, "cached_tokens", 0) or 0),
        )


__all__ = [
    "DEFAULT_TIMEOUT_SEC",
    "TIER_MODELS",
    "Chat",
    "LitellmChat",
    "Message",
    "Reply",
    "Usage",
    "model_for",
]

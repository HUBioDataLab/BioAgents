"""Translating v2 run events into the frames the browser already understands.

The client is the contract. ``app.js`` dispatches on ``data.type`` in a single
switch, and a type that switch does not name is dropped in silence — nothing
renders and nothing errors. So the vocabulary is written down here, and a test
checks it against the switch parsed out of the shipped file.

The translation is deliberately one-way and stateless except for what the code
panel needs. v1 had the agents themselves build UI payloads, which meant the
orchestration and the presentation could not be changed independently; here the
runtime emits what happened, and this module decides how it looks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Every ``data.type`` ``app.js`` handles, checked against the file in tests.
#: The set is deliberately small: eleven of the client's branches handled
#: frames the v2 server has no way to send — tool approvals, engagement
#: prompts, a tool-policy strip — and a branch that cannot fire is a feature
#: a reader believes in.
CLIENT_VOCABULARY: frozenset[str] = frozenset(
    {
        "agent_update",
        "message",
        "artifact",
        "complete",
        "error",
        "log",
        "code_execution",
        "steering_received",
    }
)

#: Progress is a percentage; a plan that grows must not overflow the bar.
FULL_PROGRESS = 100.0


@dataclass
class _Panel:
    """The code panel's steps for one agent."""

    agent: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    pending_thought: str = ""

    def step(self, number: int) -> dict[str, Any]:
        for existing in self.steps:
            if existing["step"] == number:
                return existing
        fresh: dict[str, Any] = {"step": number}
        self.steps.append(fresh)
        return fresh


class EventTranslator:
    """Turns one run's events into client frames, in order.

    Args:
        total_nodes: How many nodes the plan holds, for the progress bar. Zero
            means progress is reported as zero rather than dividing by it.
    """

    def __init__(self, total_nodes: int = 0) -> None:
        self.total_nodes = total_nodes
        self._roles: dict[str, str] = {}
        self._panels: dict[str, _Panel] = {}
        self._done = 0

    # -- helpers --------------------------------------------------------

    def _agent(self, node_id: str) -> str:
        """The client renders by agent name, falling back to the node's id."""
        return self._roles.get(node_id, node_id)

    def _progress(self) -> float:
        if self.total_nodes <= 0:
            return 0.0
        return min(FULL_PROGRESS, self._done / self.total_nodes * FULL_PROGRESS)

    def _panel(self, node_id: str) -> _Panel:
        agent = self._agent(node_id)
        panel = self._panels.get(node_id)
        if panel is None:
            panel = _Panel(agent=agent)
            self._panels[node_id] = panel
        return panel

    @staticmethod
    def _render(panel: _Panel) -> dict[str, Any]:
        return {"type": "code_execution", "agent": panel.agent, "steps": list(panel.steps)}

    # -- translation ----------------------------------------------------

    def feed(self, kind: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Frames for one event. An unknown event yields none, by design."""
        handler = getattr(self, f"_on_{kind}", None)
        if handler is None:
            return []
        frames: list[dict[str, Any]] = handler(payload)
        return frames

    def _on_plan_ready(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        nodes = (payload.get("plan") or {}).get("nodes") or []
        if nodes:
            self.total_nodes = len(nodes)
        return [{"type": "log", "message": f"Plan: {payload.get('summary', '')}"}]

    def _on_run_started(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"type": "log", "message": f"Goal: {payload.get('goal', '')}"}]

    def _on_node_started(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        node_id = str(payload.get("node_id") or "")
        role = str(payload.get("role") or node_id)
        self._roles[node_id] = role
        return [
            {
                "type": "agent_update",
                "agent": role,
                "progress": self._progress(),
                "goal": payload.get("goal", ""),
                "node_id": node_id,
            }
        ]

    def _on_thought(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        # Held until it has code to belong to: the panel renders steps, and a
        # thought on its own is not one.
        self._panel(str(payload.get("node_id") or "")).pending_thought = str(
            payload.get("text") or ""
        )
        return []

    def _on_code(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        panel = self._panel(str(payload.get("node_id") or ""))
        step = panel.step(int(payload.get("step") or len(panel.steps) + 1))
        if panel.pending_thought:
            step["thought"] = panel.pending_thought
            panel.pending_thought = ""
        step["code"] = str(payload.get("code") or "")
        return [self._render(panel)]

    def _on_output(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        panel = self._panel(str(payload.get("node_id") or ""))
        panel.step(int(payload.get("step") or len(panel.steps) or 1))["output"] = str(
            payload.get("text") or ""
        )
        return [self._render(panel)]

    def _on_node_retry(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        node_id = str(payload.get("node_id") or "")
        return [
            {
                "type": "log",
                "message": (
                    f"{self._agent(node_id)} retrying {node_id} "
                    f"(attempt {payload.get('attempt')}): {payload.get('reason')}"
                ),
            }
        ]

    def _on_node_finished(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        node_id = str(payload.get("node_id") or "")
        self._done += 1
        return [
            {
                "type": "message",
                "agent": self._agent(node_id),
                "content": str(payload.get("detail") or ""),
            }
        ]

    def _on_node_failed(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        node_id = str(payload.get("node_id") or "")
        self._done += 1
        return [{"type": "error", "message": f"{node_id} failed: {payload.get('detail')}"}]

    def _on_node_skipped(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        node_id = str(payload.get("node_id") or "")
        self._done += 1
        return [{"type": "log", "message": f"{node_id} skipped: {payload.get('reason')}"}]

    def _on_run_finished(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"type": "log", "message": str(payload.get("summary") or "")}]

    def _on_answer(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        # Attributed to the role that wrote it. "summary" was not a role, so
        # the UI looked it up in its roster, missed, and labelled the run's
        # one visible answer with a name no agent has.
        return [
            {"type": "message", "agent": "synthesizer", "content": str(payload.get("text") or "")},
            {"type": "complete"},
        ]


__all__ = ["CLIENT_VOCABULARY", "FULL_PROGRESS", "EventTranslator"]

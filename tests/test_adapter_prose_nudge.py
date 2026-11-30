"""LangChainModelAdapter must not turn prose into a false final_answer (issue #99)."""

from langchain_core.messages import AIMessage
from smolagents import ChatMessage, MessageRole

from bioagents.llms.adapters import LangChainModelAdapter


class _ScriptedModel:
    """Minimal LangChain stand-in returning scripted replies."""

    def __init__(self, replies):
        self._replies = list(replies)

    def bind(self, **_kwargs):
        return self

    def invoke(self, _messages, **_kwargs):
        return AIMessage(content=self._replies.pop(0))


def _user(text="Compute the RMSD"):
    return ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": text}])


def _observation(text):
    return ChatMessage(role=MessageRole.TOOL_RESPONSE, content=[{"type": "text", "text": text}])


def test_prose_after_only_a_nudge_is_not_wrapped_as_final_answer():
    adapter = LangChainModelAdapter(
        _ScriptedModel(["I will compute it.", "The RMSD is 1.893 A.", "The RMSD is 1.893 A."])
    )
    history = [_user()]

    first = adapter.generate(history)
    assert "REMINDER" in first.content

    # The reminder print() cell produced an observation, but no model code ran.
    history += [first, _observation("REMINDER: ...")]
    second = adapter.generate(history)

    assert "REMINDER" in second.content
    assert "1.893" not in second.content

    history += [second, _observation("REMINDER: ...")]
    third = adapter.generate(history)  # nudges exhausted -> explicit failure
    assert "empty_response" in third.content


def test_prose_after_real_execution_becomes_final_answer():
    adapter = LangChainModelAdapter(
        _ScriptedModel(["```python\nprint(1.2)\n```", "The RMSD is 1.2 A."])
    )
    history = [_user()]

    code_step = adapter.generate(history)
    history += [code_step, _observation("1.2")]
    answer = adapter.generate(history)

    assert "final_answer('The RMSD is 1.2 A.')" in answer.content


def test_result_text_matching_planning_regex_is_kept_after_execution():
    reply = "First, I will summarise: loaded 120 structures; mean RMSD 1.2 A."
    adapter = LangChainModelAdapter(
        _ScriptedModel(["```python\nprint('ok')\n```", reply, reply, reply])
    )
    history = [_user()]
    history += [adapter.generate(history), _observation("ok")]

    outputs = [adapter.generate(history) for _ in range(3)]

    assert "REMINDER" in outputs[0].content
    assert "empty_response" not in outputs[-1].content
    assert "mean RMSD 1.2 A." in outputs[-1].content

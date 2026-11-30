"""Tool-layer resilience: result delivery, NCBI backoff, ESM fallback, genmol hygiene.

Covers issues #88 (every tool call is answered), #96 (HuggingFace auth fallback),
#97 (Retry-After honoured) and #98/#100 (genmol hygiene, enum normalisation).
"""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from requests.structures import CaseInsensitiveDict

import bioagents.truncating_tool_node as ttn
from bioagents.tools import tool_universe as tu
from bioagents.tools.literature_tools import _retry_after_seconds

REAL_403 = (
    "HTTP 403 from facebook/esm1b_t33_650M_UR50S: This authentication method does not "
    "have sufficient permissions to call Inference Providers on behalf of user X"
)


@tool
def sample_tool(x: str) -> str:
    """Echo x."""
    return x


def _node_allowing_everything():
    node = ttn.TruncatingToolRunnable([sample_tool])
    node._selection = Mock()
    node._selection.allows = Mock(return_value=True)
    return node


def _state(*calls):
    msg = AIMessage(content="")
    msg.tool_calls = [
        {"name": name, "args": {"x": "1"}, "id": cid, "type": "tool_call"} for name, cid in calls
    ]
    return {"messages": [msg]}


# -- #88: every tool call receives a ToolMessage ---------------------------------------
def test_tool_node_exception_still_answers_every_call():
    node = _node_allowing_everything()
    node._inner = Mock()
    node._inner.invoke = Mock(side_effect=RuntimeError("gateway exploded"))

    out = node.invoke(_state(("sample_tool", "c1"), ("sample_tool", "c2")))

    assert [m.tool_call_id for m in out["messages"]] == ["c1", "c2"]
    assert all(m.status == "error" for m in out["messages"])
    assert "gateway exploded" in out["messages"][0].content


def test_async_tool_node_exception_still_answers_every_call():
    import asyncio

    node = _node_allowing_everything()
    node._inner = Mock()

    async def boom(*_args, **_kwargs):
        raise RuntimeError("async gateway exploded")

    node._inner.ainvoke = boom

    out = asyncio.run(node.ainvoke(_state(("sample_tool", "c1"))))

    assert [m.tool_call_id for m in out["messages"]] == ["c1"]
    assert "async gateway exploded" in out["messages"][0].content


def test_partially_answered_batch_is_completed():
    node = _node_allowing_everything()
    node._inner = Mock()
    node._inner.invoke = Mock(
        return_value={
            "messages": [ToolMessage(content="ok", tool_call_id="c1", name="sample_tool")]
        }
    )

    out = node.invoke(_state(("sample_tool", "c1"), ("sample_tool", "c2")))

    assert [m.tool_call_id for m in out["messages"]] == ["c1", "c2"]
    assert "missing_tool_result" in out["messages"][1].content


def test_exception_without_tool_calls_still_propagates():
    node = _node_allowing_everything()
    node._inner = Mock()
    node._inner.invoke = Mock(side_effect=RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        node.invoke({"messages": [AIMessage(content="no tool calls")]})


# -- #97: Retry-After on real requests headers -----------------------------------------
@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (CaseInsensitiveDict({"retry-after": "7"}), 7.0),
        (CaseInsensitiveDict({"Retry-After": "0"}), 0.0),
        (CaseInsensitiveDict({"Retry-After": "soon"}), None),
        (CaseInsensitiveDict({}), None),
        (None, None),
    ],
)
def test_retry_after_reads_case_insensitive_headers(headers, expected):
    assert _retry_after_seconds(headers) == expected


def test_retry_after_accepts_an_http_date():
    headers = CaseInsensitiveDict({"Retry-After": "Wed, 21 Oct 2099 07:28:00 GMT"})

    assert _retry_after_seconds(headers) > 0


# -- #96: HuggingFace auth detection and expiry ----------------------------------------
@pytest.mark.parametrize(
    "result",
    [
        {"status": "error", "error": REAL_403},
        REAL_403,
        "HTTP 401 Unauthorized",
    ],
)
def test_hf_auth_errors_are_detected(result):
    assert tu._is_hf_inference_auth_error(result) is True


@pytest.mark.parametrize(
    "result",
    [
        {"status": "success", "message": "Scored via HuggingFace Inference Providers"},
        {"status": "success", "message": "checked authentication metadata"},
        {"status": "success", "score": -1.2},
        {"status": "error", "error": "HTTP 500 internal error"},
        {"status": "success", "message": "found PMID 40312403 on authentication"},
        None,
    ],
)
def test_successful_or_unrelated_results_are_not_auth_errors(result):
    assert tu._is_hf_inference_auth_error(result) is False


def test_remembered_auth_failure_expires(monkeypatch):
    tu._reset_hf_inference_auth_failure()
    assert tu._hf_inference_auth_blocked() is False

    tu._remember_hf_inference_auth_failure()
    assert tu._hf_inference_auth_blocked() is True

    # A rotated token must not stay locked out forever.
    import time as _time

    later = _time.monotonic() + tu._HF_AUTH_FAILURE_TTL_SEC + 1
    monkeypatch.setattr(tu.time, "monotonic", lambda: later)
    assert tu._hf_inference_auth_blocked() is False
    tu._reset_hf_inference_auth_failure()


# -- #98: genmol output hygiene ---------------------------------------------------------
def test_genmol_postprocessing_separates_degenerate_from_unparsable():
    result = tu._postprocess_genmol_result(
        {"molecules": ["CCO", "CCO", "Cl", "[Na+]", "not-a-smiles", "c1ccccc1"]}
    )

    assert result["molecules"] == ["CCO", "c1ccccc1"]
    summary = result["genmol_quality_summary"]
    assert summary["degenerate_filtered_count"] == 2
    assert summary["unparsable_filtered_count"] == 1
    assert summary["duplicate_count"] == 1
    assert "mode_collapse_warning" not in summary


def test_genmol_mode_collapse_is_flagged():
    result = tu._postprocess_genmol_result({"molecules": ["CCO"] * 30 + ["Cl"] * 10})

    assert "mode_collapse_warning" in result["genmol_quality_summary"]


def test_drug_like_smiles_survive_filtering():
    keep = ["CC(=O)Oc1ccccc1C(=O)O", "C#N", "CCO", "c1ccccc1"]

    result = tu._postprocess_genmol_result({"molecules": list(keep)})

    assert result["molecules"] == keep


# -- #100: enum normalisation -----------------------------------------------------------
def test_enum_arguments_are_case_normalised_against_the_schema():
    schema = {"properties": {"scoring": {"enum": ["QED", "LogP"]}}}

    assert tu._normalize_schema_enum_args({"scoring": "qed"}, schema) == {"scoring": "QED"}
    assert tu._normalize_schema_enum_args({"scoring": "logp"}, schema) == {"scoring": "LogP"}
    assert tu._normalize_schema_enum_args({"scoring": "unknown"}, schema) == {"scoring": "unknown"}

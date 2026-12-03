"""Offline unit tests for DeepSearch query validation (Issue #102)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.agents import query_validator as qv_module
from backend.app.agents.query_validator import QueryValidation, query_validator


def test_empty_and_short_queries_rejected_before_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("invoke_structured should not be called for <3 word queries")

    monkeypatch.setattr(qv_module, "invoke_structured", fail_if_called)

    assert query_validator({"query": "   "})["status"] == "error"
    assert query_validator({"query": "hello"})["status"] == "error"
    assert query_validator({"query": "mRNA vaccines"})["status"] == "error"
    assert not called


def test_three_word_query_reaches_llm_and_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_queries: list[str] = []

    def fake_invoke(llm, schema, messages):
        seen_queries.append(messages[-1].content)
        return QueryValidation(is_valid=True, error_message=None)

    monkeypatch.setattr(qv_module, "invoke_structured", fake_invoke)

    result = query_validator({"query": "Explain mRNA vaccines"})

    assert result == {}
    assert len(seen_queries) == 1
    assert "Explain mRNA vaccines" in seen_queries[0]


def test_three_word_invalid_query_rejected_by_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_invoke(llm, schema, messages):
        return QueryValidation(is_valid=False, error_message="Greeting without topic.")

    monkeypatch.setattr(qv_module, "invoke_structured", fake_invoke)

    result = query_validator({"query": "hello there friend"})

    assert result == {"status": "error", "error": "Greeting without topic."}


def test_auth_error_returns_api_key_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_auth(llm, schema, messages):
        raise RuntimeError("401 Unauthorized: invalid API key")

    monkeypatch.setattr(qv_module, "invoke_structured", fail_auth)

    result = query_validator({"query": "Explain mRNA vaccines"})

    assert result["status"] == "error"
    assert "API key" in result["error"]

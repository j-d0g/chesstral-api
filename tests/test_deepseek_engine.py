"""Unit tests for DeepSeekEngine with aiohttp mocked (B-16).

DeepSeek talks to its HTTP API via aiohttp.ClientSession. We replace the
session with a fake async-context-manager pair so no network is touched, then
assert the JSON payload is built correctly and the response parsed into a move.
"""

import json as _json
from unittest.mock import MagicMock

import chess
import pytest

import engines.deepseek_engine as deepseek_module
from conftest import run_async
from core.types import MoveRequest, EngineType
from engines.deepseek_engine import DeepSeekEngine


class _FakeResponse:
    def __init__(self, status, payload):
        self.status = status
        self._payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self):
        return self._payload

    async def text(self):
        return _json.dumps(self._payload)


class _FakeSession:
    """Captures the POST kwargs and returns a queued response."""

    last_post_kwargs = None

    def __init__(self, responses):
        # Hold a reference (not a copy) so a queue shared across sessions drains
        # correctly across DeepSeek's per-attempt session creation.
        self._responses = responses

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, **kwargs):
        _FakeSession.last_post_kwargs = {"url": url, **kwargs}
        if not self._responses:
            raise AssertionError("no more queued responses")
        return self._responses.pop(0)


def _payload(content):
    return {"choices": [{"message": {"content": content}}]}


def _install_fake_session(monkeypatch, responses):
    # DeepSeek opens a fresh ClientSession per attempt, so the response queue is
    # shared across every session instance the factory hands back.
    shared = list(responses)

    def factory():
        return _FakeSession(shared)

    monkeypatch.setattr(deepseek_module.aiohttp, "ClientSession", factory)


def _make_engine():
    engine = DeepSeekEngine("deepseek-chat")
    engine.api_key = "test-key"
    engine.available = True
    return engine


def test_deepseek_get_move_parses_response(monkeypatch):
    _install_fake_session(monkeypatch, [_FakeResponse(200, _payload("e4"))])
    engine = _make_engine()
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.DEEPSEEK, temperature=0.5
    )
    response = run_async(engine.get_move(request))
    assert response.move == "e4"


def test_deepseek_request_payload_built_correctly(monkeypatch):
    _install_fake_session(monkeypatch, [_FakeResponse(200, _payload("Nf3"))])
    engine = _make_engine()
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.DEEPSEEK, temperature=0.5
    )
    run_async(engine.get_move(request))

    post = _FakeSession.last_post_kwargs
    assert post["url"].endswith("/chat/completions")
    assert post["headers"]["Authorization"] == "Bearer test-key"
    body = post["json"]
    assert body["model"] == "deepseek-chat"
    assert body["max_tokens"] == 50
    roles = [m["role"] for m in body["messages"]]
    assert "system" in roles and "user" in roles


def test_deepseek_retries_on_illegal_then_succeeds(monkeypatch):
    _install_fake_session(
        monkeypatch,
        [_FakeResponse(200, _payload("e5")), _FakeResponse(200, _payload("Nf3"))],
    )
    engine = _make_engine()
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.DEEPSEEK, temperature=0.5
    )
    response = run_async(engine.get_move(request))
    assert response.move == "Nf3"


def test_deepseek_api_error_status_raises(monkeypatch):
    _install_fake_session(monkeypatch, [_FakeResponse(500, {"error": "boom"})])
    engine = _make_engine()
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.DEEPSEEK, temperature=0.5
    )
    with pytest.raises(Exception):
        run_async(engine.get_move(request))


def test_deepseek_unavailable_raises():
    engine = DeepSeekEngine("deepseek-chat")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.DEEPSEEK, temperature=0.5
    )
    with pytest.raises(Exception):
        run_async(engine.get_move(request))


def test_deepseek_initialize_without_key_marks_unavailable(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    engine = DeepSeekEngine("deepseek-chat")
    run_async(engine.initialize())
    assert engine.available is False

"""Unit tests for GeminiEngine with the google-generativeai SDK mocked (B-16).

The GenerativeModel client is replaced with a mock whose generate_content
returns a canned object exposing ``.text``. We assert the request carries the
prompt and generation config, and that the response is parsed into a move.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import chess
import pytest

from conftest import run_async
from core.types import MoveRequest, EngineType
from engines.gemini_engine import GeminiEngine


def _make_engine_with_mock_client(text="e4", model="gemini-2.0-flash"):
    engine = GeminiEngine(model)
    client = MagicMock()
    # generate_content is invoked synchronously inside asyncio.to_thread.
    client.generate_content = MagicMock(return_value=SimpleNamespace(text=text))
    engine.client = client
    engine.available = True
    return engine, client


def test_gemini_get_move_parses_response():
    engine, client = _make_engine_with_mock_client(text="e4")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.GEMINI, temperature=0.5
    )
    response = run_async(engine.get_move(request))
    assert response.move == "e4"
    assert client.generate_content.call_count >= 1


def test_gemini_request_includes_prompt_and_config():
    engine, client = _make_engine_with_mock_client(text="Nf3")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.GEMINI, temperature=0.5
    )
    run_async(engine.get_move(request))

    args, kwargs = client.generate_content.call_args
    # First positional arg is the prompt text.
    prompt = args[0]
    assert "FEN:" in prompt
    assert "best move" in prompt.lower()
    # GenerationConfig is passed.
    assert "generation_config" in kwargs
    assert kwargs["generation_config"].max_output_tokens == 50


def test_gemini_retries_on_illegal_then_succeeds():
    engine, client = _make_engine_with_mock_client()
    # First call returns an illegal move, second a legal one.
    client.generate_content = MagicMock(
        side_effect=[SimpleNamespace(text="e5"), SimpleNamespace(text="Nf3")]
    )
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.GEMINI, temperature=0.5
    )
    response = run_async(engine.get_move(request))
    assert response.move == "Nf3"
    assert client.generate_content.call_count == 2


def test_gemini_unavailable_raises():
    engine = GeminiEngine("gemini-2.0-flash")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.GEMINI, temperature=0.5
    )
    with pytest.raises(Exception):
        run_async(engine.get_move(request))


def test_gemini_initialize_without_key_marks_unavailable(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    engine = GeminiEngine("gemini-2.0-flash")
    run_async(engine.initialize())
    assert engine.available is False

"""Integration tests for the FastAPI app using TestClient.

We avoid running the real lifespan (which would create a real EngineFactory and
probe every engine). Instead we import the app module and substitute a fake
engine factory on the module global, then drive the routes with a plain
TestClient (no ``with`` block, so the lifespan startup is not triggered).
"""

import chess
import pytest
from fastapi.testclient import TestClient

import main
from core.types import MoveResponse, EvaluationResponse


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _FakeEngine:
    def __init__(self, name="fake", move="e4"):
        self.name = name
        self._move = move

    async def get_move(self, request):
        board = chess.Board(request.fen)
        # Return a guaranteed-legal move so the endpoint's final validation
        # passes; default to the engine's configured move if legal, else the
        # first legal move.
        try:
            board.parse_san(self._move)
            move = self._move
        except Exception:
            move = board.san(list(board.legal_moves)[0])
        return MoveResponse(move=move, raw_response=move, thoughts="fake")

    async def evaluate(self, request):
        return EvaluationResponse(evaluation=0.3, best_move="e4", analysis={"depth": 10})


class _FakeFactory:
    def __init__(self, availability=None, engine=None):
        self._availability = availability or {
            "nanogpt": False,
            "stockfish": False,
            "openai": True,
            "anthropic": False,
            "gemini": False,
            "deepseek": False,
        }
        self._engine = engine or _FakeEngine()

    def get_available_engines(self):
        return dict(self._availability)

    def is_engine_available(self, engine_type):
        return self._availability.get(engine_type, False)

    async def get_engine(self, engine_type, model=None):
        return self._engine


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "engine_factory", _FakeFactory())
    return TestClient(main.app)


@pytest.fixture
def client_no_factory(monkeypatch):
    monkeypatch.setattr(main, "engine_factory", None)
    return TestClient(main.app)


# ---------------------------------------------------------------------------
# /api/health
# ---------------------------------------------------------------------------

def test_health_ok_shape(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["version"] == "2.0.0"
    assert "engines_available" in body
    assert "engine_details" in body


def test_health_without_factory(client_no_factory):
    resp = client_no_factory.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert "factory not initialized" in body["engines_available"]


# ---------------------------------------------------------------------------
# /api/engines
# ---------------------------------------------------------------------------

def test_list_engines_shape(client):
    resp = client.get("/api/engines")
    assert resp.status_code == 200
    body = resp.json()
    assert "engines" in body
    names = {e["name"] for e in body["engines"]}
    assert {"nanogpt", "stockfish", "openai", "anthropic", "gemini", "deepseek"} <= names
    # openai is marked available in our fake factory.
    openai = next(e for e in body["engines"] if e["name"] == "openai")
    assert openai["status"] == "available"
    nanogpt = next(e for e in body["engines"] if e["name"] == "nanogpt")
    assert nanogpt["status"] == "unavailable"


def test_list_engines_empty_without_factory(client_no_factory):
    resp = client_no_factory.get("/api/engines")
    assert resp.status_code == 200
    assert resp.json() == {"engines": []}


# ---------------------------------------------------------------------------
# /api/keys/status
# ---------------------------------------------------------------------------

def test_keys_status_shape(client, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    resp = client.get("/api/keys/status")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "DEEPSEEK_API_KEY",
    }
    assert body["OPENAI_API_KEY"] is False
    assert body["ANTHROPIC_API_KEY"] is True


# ---------------------------------------------------------------------------
# /api/move
# ---------------------------------------------------------------------------

def test_move_with_mocked_engine(client):
    payload = {
        "fen": chess.Board().fen(),
        "pgn": [],
        "engine": "openai",
        "model": "gpt-4o-mini",
        "temperature": 0.5,
    }
    resp = client.post("/api/move", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["move"] == "e4"
    assert body["engine_status"] == "success"


def test_move_rejects_unavailable_engine(client):
    payload = {
        "fen": chess.Board().fen(),
        "pgn": [],
        "engine": "nanogpt",  # unavailable in the fake factory
        "model": "small-16",
        "temperature": 0.5,
    }
    resp = client.post("/api/move", json=payload)
    assert resp.status_code == 400
    assert resp.json()["detail"]["error_type"] == "engine_unavailable"


def test_move_rejects_invalid_fen(client):
    payload = {
        "fen": "not-a-real-fen",
        "pgn": [],
        "engine": "openai",
        "model": "gpt-4o-mini",
        "temperature": 0.5,
    }
    resp = client.post("/api/move", json=payload)
    assert resp.status_code == 400


def test_move_rejects_game_over_position(client):
    # Fool's mate final position: black has been checkmated.
    fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    payload = {
        "fen": fen,
        "pgn": [],
        "engine": "openai",
        "model": "gpt-4o-mini",
        "temperature": 0.5,
    }
    resp = client.post("/api/move", json=payload)
    assert resp.status_code == 400
    assert resp.json()["detail"]["error_type"] == "game_over"


# ---------------------------------------------------------------------------
# /api/rate_move
# ---------------------------------------------------------------------------

def test_rate_move_success(client):
    payload = {"fen": chess.Board().fen(), "move": "e4", "rating": 5}
    resp = client.post("/api/rate_move", json=payload)
    assert resp.status_code == 200
    assert "rated 5/5" in resp.json()["message"]


def test_rate_move_invalid_rating(client):
    payload = {"fen": chess.Board().fen(), "move": "e4", "rating": 9}
    resp = client.post("/api/rate_move", json=payload)
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# /api/eval
# ---------------------------------------------------------------------------

def test_eval_with_mocked_engine(client):
    payload = {"fen": chess.Board().fen(), "depth": 10}
    resp = client.post("/api/eval", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["evaluation"] == pytest.approx(0.3)
    assert body["best_move"] == "e4"


def test_eval_without_factory(client_no_factory):
    payload = {"fen": chess.Board().fen(), "depth": 10}
    resp = client_no_factory.post("/api/eval", json=payload)
    assert resp.status_code == 503


# ---------------------------------------------------------------------------
# Global exception handler (TB-API-2)
# ---------------------------------------------------------------------------

def test_global_exception_handler_returns_json_500():
    """An unhandled exception must be serialized as a JSON 500 Response.

    Regression for TB-API-2: the handler previously *returned* an
    ``HTTPException`` (an exception object, not a Starlette ``Response``), so
    the framework could not serialize it -- the client received a 500 with an
    empty body and no content-type. The fixed handler returns a
    ``JSONResponse`` carrying a JSON error body.
    """
    # Register a route that raises a generic (non-HTTP) exception so the
    # global Exception handler is exercised.
    @main.app.get("/api/_boom_tb_api_2")
    async def _boom():  # pragma: no cover - body raises before returning
        raise RuntimeError("kaboom")

    # raise_server_exceptions=False so the TestClient surfaces the handler's
    # response instead of re-raising the original error.
    client = TestClient(main.app, raise_server_exceptions=False)
    resp = client.get("/api/_boom_tb_api_2")

    assert resp.status_code == 500
    assert resp.headers["content-type"].startswith("application/json")
    body = resp.json()  # must be valid JSON, not an empty body
    assert "detail" in body
    assert body["detail"] == "Internal server error"

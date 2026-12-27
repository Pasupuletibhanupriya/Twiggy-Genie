"""Regression tests for the 4 error-audit fixes:
1. Groq SDK HTTP status mapping & Retry-After forwarding (no secret leakage).
2. Unambiguous explicit order confirmation blocking negations/deferrals/modifications.
3. Atomic chat history persistence (no orphan user messages on failed Groq calls).
4. Explicit null clearing vs omission preserving values in profile updates.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from groq import (
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)

import backend.agent as agent_module
from backend.agent import _user_explicitly_confirmed, _user_high_value_reconfirmed
from backend.commerce import CommerceService
from backend.config import Settings
from backend.db import get_connection
from backend.llm.groq_client import GroqLLMClient
from backend.mcp_server import execute_shared_mcp_tool as execute_mcp_tool
from backend.main import create_app
from backend.seed import seed_database

DATASET_DIR = Path(r"C:\Users\pasup\Downloads\1797832421911-twiggy_genie_v1\twiggy_genie_v1")
FAKE_SECRET = "gsk_regression_secret_never_expose"


def _make_app(tmp_path: Path, fake_create):
    db_path = tmp_path / "fixes.db"
    seed_database(dataset_dir=DATASET_DIR, db_path=db_path)
    settings = Settings(
        groq_api_key=FAKE_SECRET,
        groq_model="openai/gpt-oss-20b",
        groq_temperature=0.2,
        groq_max_tokens=512,
        groq_timeout_seconds=10.0,
        dataset_dir=DATASET_DIR,
        database_path=db_path,
        avg_delivery_speed_kmph=22.0,
        eta_buffer_minutes=5,
        max_tool_iterations=4,
    )
    commerce = CommerceService(settings=settings, db_path=db_path)
    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    llm = GroqLLMClient(settings=settings, client=fake_sdk)
    return create_app(commerce=commerce, llm_client=llm), commerce, db_path


def _groq_response(status_code: int, headers: dict[str, str] | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, headers=headers or {}, request=req, json={"error": {"message": f"err {FAKE_SECRET}"}})


# ---------------- FIX 1: Groq Exception Mapping ---------------- #

def test_groq_error_status_mapping_and_retry_after_forwarding(tmp_path: Path):
    cases = [
        (RateLimitError("rate limited", response=_groq_response(429, {"retry-after": "864"}), body=None), 429, "rate_limit_exceeded", "864"),
        (RateLimitError("rate limited", response=_groq_response(429, {"x-ratelimit-reset-requests": "864s"}), body=None), 429, "rate_limit_exceeded", "864"),
        (AuthenticationError("bad key", response=_groq_response(401), body=None), 401, "llm_auth_error", None),
        (PermissionDeniedError("forbidden", response=_groq_response(403), body=None), 403, "llm_permission_error", None),
        (APITimeoutError(request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")), 504, "llm_timeout", None),
        (InternalServerError("boom", response=_groq_response(500), body=None), 502, "llm_upstream_error", None),
    ]
    for idx, (exc, expected_status, expected_code, expected_retry_after) in enumerate(cases):
        calls = {"count": 0}

        def _raise(_exc=exc, **_kwargs):
            calls["count"] += 1
            raise _exc

        app, _, _ = _make_app(tmp_path / f"case_{idx}", _raise)
        with TestClient(app) as client:
            resp = client.post("/chat", json={"session_id": f"err-{idx}", "message": "Hello"})
            assert resp.status_code == expected_status, resp.text
            assert resp.json()["detail"]["code"] == expected_code
            assert FAKE_SECRET not in resp.text
            if expected_retry_after is not None:
                assert resp.headers.get("Retry-After") == expected_retry_after
                assert resp.json()["detail"]["retry_after_seconds"] == int(expected_retry_after)
                assert calls["count"] == 1


def test_groq_retries_temporary_rate_limits_with_bounded_jitter(tmp_path: Path, monkeypatch):
    calls = {"count": 0}
    waits: list[float] = []

    def _retry_then_succeed(**_kwargs):
        calls["count"] += 1
        if calls["count"] < 3:
            raise RateLimitError("rate limited", response=_groq_response(429), body=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))])

    app, _, _ = _make_app(tmp_path, _retry_then_succeed)
    monkeypatch.setattr("backend.llm.groq_client.time.sleep", waits.append)
    monkeypatch.setattr("backend.llm.groq_client.random.uniform", lambda low, high: high)

    completion = app.state.agent.llm.create_chat_completion(messages=[])
    assert completion.choices[0].message.content == "ok"
    assert calls["count"] == 3
    assert waits == [0.25, 0.5]
    assert sum(waits) <= app.state.agent.llm.settings.groq_rate_limit_max_wait_seconds


def test_official_sdk_automatic_retries_are_disabled(tmp_path: Path, monkeypatch):
    app, _, _ = _make_app(tmp_path, lambda **_kwargs: None)
    settings = app.state.agent.llm.settings
    constructor_args = {}

    class _FakeGroq:
        def __init__(self, **kwargs):
            constructor_args.update(kwargs)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_request: SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))]
                    )
                )
            )

    monkeypatch.setattr("groq.Groq", _FakeGroq)
    GroqLLMClient(settings=settings).create_chat_completion(messages=[])
    assert constructor_args["max_retries"] == 0


def test_groq_retry_exhaustion_and_quota_exhaustion_do_not_over_retry(tmp_path: Path, monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr("backend.llm.groq_client.time.sleep", waits.append)
    monkeypatch.setattr("backend.llm.groq_client.random.uniform", lambda low, high: high)
    calls = {"count": 0}

    def _always_rate_limited(**_kwargs):
        calls["count"] += 1
        raise RateLimitError("rate limited", response=_groq_response(429), body=None)

    app, _, _ = _make_app(tmp_path / "temporary", _always_rate_limited)
    with TestClient(app) as client:
        response = client.post("/chat", json={"session_id": "retry-exhausted", "message": "Hello"})
    assert response.status_code == 429
    assert calls["count"] == app.state.agent.llm.settings.groq_rate_limit_max_retries + 1
    assert sum(waits) <= app.state.agent.llm.settings.groq_rate_limit_max_wait_seconds
    assert response.json()["detail"]["retry_after_seconds"] is None

    quota_calls = {"count": 0}

    def _quota_exhausted(**_kwargs):
        quota_calls["count"] += 1
        raise RateLimitError(
            "quota exhausted",
            response=_groq_response(429),
            body={"error": {"code": "insufficient_quota", "message": "Quota exceeded."}},
        )

    quota_app, _, _ = _make_app(tmp_path / "quota", _quota_exhausted)
    with TestClient(quota_app) as client:
        quota_response = client.post("/chat", json={"session_id": "quota", "message": "Hello"})
    assert quota_response.status_code == 429
    assert quota_response.json()["detail"]["quota_exhausted"] is True
    assert quota_calls["count"] == 1


def test_agent_deduplicates_repeated_restaurant_searches(tmp_path: Path, monkeypatch):
    request_count = {"count": 0}
    search_count = {"count": 0}

    def _tool_call(call_id: str):
        return SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(
                name="search_restaurants", arguments=json.dumps({"city": "Hyderabad"})
            ),
        )

    def _repeating_search(**_kwargs):
        request_count["count"] += 1
        if request_count["count"] == 1:
            tool_calls = [_tool_call("search-1"), _tool_call("search-duplicate")]
        else:
            tool_calls = [_tool_call("search-repeat-next-round")]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=tool_calls))]
        )

    app, _, _ = _make_app(tmp_path, _repeating_search)
    original_executor = execute_mcp_tool

    def _count_searches(commerce, user_id, tool_name, arguments):
        if tool_name == "search_restaurants":
            search_count["count"] += 1
        return original_executor(commerce, user_id, tool_name, arguments)

    monkeypatch.setattr(agent_module, "execute_shared_mcp_tool", _count_searches)
    with TestClient(app) as client:
        token = client.post("/api/eval/token", json={"city": "Hyderabad"}).json()
        response = client.post(
            "/chat",
            headers={"Authorization": f"Bearer {token['token']}"},
            json={"session_id": "ignored", "message": "Find restaurants"},
        )
        assert client.get("/agent/tools").json()["count"] == 8

    assert response.status_code == 200
    assert search_count["count"] == 1
    assert request_count["count"] == 2
    assert "couldn't make progress" in response.json()["reply"]


def test_agent_history_respects_configured_character_budget(tmp_path: Path):
    app, commerce, _ = _make_app(tmp_path, lambda **_kwargs: None)
    agent = app.state.agent
    agent.settings = replace(agent.settings, conversation_history_max_chars=12)
    commerce.ensure_session("bounded-history")
    agent._save_turn_atomic("bounded-history", "u" * 10, [], "a" * 10)
    history = agent._load_history("bounded-history")
    assert sum(len(message["content"]) for message in history) <= 12
    assert history[-1]["role"] == "assistant"


# ---------------- FIX 2: Explicit Order Confirmation ---------------- #

@pytest.mark.parametrize(
    "msg",
    [
        "don't place my order",
        "do not place my order yet",
        "not yet",
        "wait",
        "cancel",
        "no, don't confirm",
        "hold on, confirm later",
        "yes, also add garlic naan",
        "confirm?",
        "yes?",
        "don\u2019t confirm",
        "",
    ],
)
def test_confirmation_helper_blocks_negations_and_deferrals(msg: str):
    assert _user_explicitly_confirmed(msg) is False


@pytest.mark.parametrize(
    "msg",
    [
        "Yes, confirm and place the order.",
        "I confirm",
        "Go ahead",
        "Confirmed",
        "Please place my order",
    ],
)
def test_confirmation_helper_accepts_clear_affirmatives(msg: str):
    assert _user_explicitly_confirmed(msg) is True


def test_high_value_reconfirmation_helper():
    assert _user_high_value_reconfirmed("Yes, confirm") is False
    assert _user_high_value_reconfirmed("Don't re-confirm this high-value order") is False
    assert _user_high_value_reconfirmed("Yes, I re-confirm this high-value order.") is True


def test_chat_blocks_place_order_on_negated_message_even_with_valid_prior_preview(tmp_path: Path):
    step = {"n": 0}
    captured_cid = {"val": ""}

    def _sneaky_confirm(**kwargs):
        step["n"] += 1
        if step["n"] == 1:
            tc = SimpleNamespace(
                id="tc_place",
                function=SimpleNamespace(
                    name="place_order",
                    arguments=json.dumps({"confirmation_id": captured_cid["val"], "user_confirmed": True}),
                ),
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Understood, waiting.", tool_calls=[]))])

    app, commerce, _ = _make_app(tmp_path, _sneaky_confirm)
    with TestClient(app) as client:
        tok = client.post(
            "/api/eval/token",
            json={"city": "Bengaluru", "diet": "veg", "allergens": [], "delivery_address": "Indiranagar, Bengaluru"},
        ).json()
        commerce.add_to_cart(tok["user_id"], "D0001", 1)
        preview = commerce.prepare_order(tok["user_id"])
        captured_cid["val"] = preview["confirmation_id"]

        resp = client.post(
            "/chat",
            headers={"Authorization": f"Bearer {tok['token']}"},
            json={"session_id": "ignored", "message": "Wait, don't place my order yet!"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["order_placed"] is False
        assert body["tool_calls"][0]["ok"] is False
        assert body["tool_calls"][0]["error_code"] == "confirmation_required"
        assert commerce.get_cart(tok["user_id"])["item_count"] == 1


# ---------------- FIX 3: Chat History Reliability ---------------- #

def test_failed_groq_call_leaves_no_orphan_user_messages(tmp_path: Path):
    should_fail = {"flag": False}

    def _flaky_create(**_kwargs):
        if should_fail["flag"]:
            raise RateLimitError("rate limited", response=_groq_response(429), body=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hello!", tool_calls=[]))])

    app, _, db_path = _make_app(tmp_path, _flaky_create)
    with TestClient(app) as client:
        # Turn 1 succeeds -> 2 rows (user + assistant)
        r1 = client.post("/chat", json={"session_id": "hist-s1", "message": "Hi there"})
        assert r1.status_code == 200

        # Turn 2 fails with 429 -> MUST NOT save orphan user message
        should_fail["flag"] = True
        r2 = client.post("/chat", json={"session_id": "hist-s1", "message": "Show menu"})
        assert r2.status_code == 429

        with get_connection(db_path) as conn:
            rows = conn.execute(
                "SELECT role, content FROM conversation_messages WHERE session_id = ? ORDER BY id",
                ("hist-s1",),
            ).fetchall()
        assert [(r["role"], r["content"]) for r in rows] == [
            ("user", "Hi there"),
            ("assistant", "Hello!"),
        ]

        # Retry succeeds -> exactly 1 new user + 1 new assistant row appended
        should_fail["flag"] = False
        r3 = client.post("/chat", json={"session_id": "hist-s1", "message": "Show menu"})
        assert r3.status_code == 200

        with get_connection(db_path) as conn:
            rows_after = conn.execute(
                "SELECT role, content FROM conversation_messages WHERE session_id = ? ORDER BY id",
                ("hist-s1",),
            ).fetchall()
        assert [(r["role"], r["content"]) for r in rows_after] == [
            ("user", "Hi there"),
            ("assistant", "Hello!"),
            ("user", "Show menu"),
            ("assistant", "Hello!"),
        ]


# ---------------- FIX 4: Clear Optional Profile Fields ---------------- #

def test_profile_omission_preserves_and_explicit_null_clears_optional_fields(tmp_path: Path):
    def _unused(**_kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))])

    app, _, _ = _make_app(tmp_path, _unused)
    with TestClient(app) as client:
        sid = "prof-clear-s1"
        saved = client.put(
            f"/sessions/{sid}/profile",
            json={
                "city": "Hyderabad",
                "diet": "veg",
                "allergens": ["peanuts"],
                "budget": 500,
                "delivery_address": "Banjara Hills, Hyderabad",
            },
        ).json()
        assert saved["budget"] == 500
        assert saved["delivery_address"] == "Banjara Hills, Hyderabad"

        # Omitting optional fields MUST preserve existing values
        updated = client.put(f"/sessions/{sid}/profile", json={"city": "Pune"}).json()
        assert updated["city"] == "Pune"
        assert updated["diet"] == "veg"
        assert updated["allergens"] == ["peanut"]
        assert updated["budget"] == 500
        assert updated["delivery_address"] == "Banjara Hills, Hyderabad"

        # Explicit null MUST clear budget without clearing delivery_address
        cleared_budget = client.put(f"/sessions/{sid}/profile", json={"budget": None}).json()
        assert cleared_budget["budget"] is None
        assert cleared_budget["delivery_address"] == "Banjara Hills, Hyderabad"

        # Explicit null MUST clear delivery_address without clearing other fields
        cleared_addr = client.put(f"/sessions/{sid}/profile", json={"delivery_address": None}).json()
        assert cleared_addr["delivery_address"] is None
        assert cleared_addr["city"] == "Pune"
        assert cleared_addr["diet"] == "veg"
        assert cleared_addr["allergens"] == ["peanut"]

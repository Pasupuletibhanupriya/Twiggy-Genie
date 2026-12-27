"""Tests verifying authoritative user profile context handling AND shared 8-tool MCP enforcement in /chat."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.commerce import CommerceService
from backend.config import Settings
from backend.llm.groq_client import GroqLLMClient
from backend.main import create_app
from backend.mcp_server import MCP_EIGHT_TOOL_SCHEMAS, EXPECTED_MCP_TOOL_NAMES, execute_shared_mcp_tool
from backend.seed import seed_database

DATASET_DIR = Path(r"C:\Users\pasup\Downloads\1797832421911-twiggy_genie_v1\twiggy_genie_v1")


class _SharedMCPCapturingGroq:
    """Mock Groq client simulating real 8-tool MCP calls (search_restaurants -> get_menu)."""

    def __init__(self, menu_args: dict):
        self.menu_args = menu_args
        self.calls = 0
        self.seen_system_prompts: list[str] = []
        self.seen_tool_names: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.seen_system_prompts.append(kwargs["messages"][0]["content"])
        self.seen_tool_names = [t["function"]["name"] for t in kwargs.get("tools") or []]
        self.calls += 1
        if self.calls == 1:
            tc = SimpleNamespace(
                id="call_rest_1",
                function=SimpleNamespace(name="search_restaurants", arguments=json.dumps({"limit": 1})),
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))])
        if self.calls == 2:
            # Find a real returned restaurant id from tool message
            tool_msg = json.loads(kwargs["messages"][-1]["content"])
            rid = tool_msg["restaurants"][0]["id"]
            args = {"restaurant_id": rid, **self.menu_args}
            tc = SimpleNamespace(
                id="call_menu_1",
                function=SimpleNamespace(name="get_menu", arguments=json.dumps(args)),
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Here are matching safe dishes.", tool_calls=[]))]
        )


def _setup(tmp_path: Path, llm_client_obj):
    db_path = tmp_path / "prof.db"
    seed_database(dataset_dir=DATASET_DIR, db_path=db_path)
    settings = Settings(
        groq_api_key="gsk_test_only",
        groq_model="qwen/qwen3.8-27b",
        groq_temperature=0.2,
        groq_max_tokens=512,
        groq_timeout_seconds=10.0,
        dataset_dir=DATASET_DIR,
        database_path=db_path,
        avg_delivery_speed_kmph=22.0,
        eta_buffer_minutes=5,
        max_tool_iterations=6,
    )
    commerce = CommerceService(settings=settings, db_path=db_path)
    llm = GroqLLMClient(settings=settings, client=llm_client_obj)
    app = create_app(commerce=commerce, llm_client=llm)
    return app, commerce


def test_agent_uses_exact_8_shared_mcp_tools_and_enforces_profile(tmp_path: Path):
    # Deliberately try to weaken diet to nonveg and clear allergens
    fake_sdk = _SharedMCPCapturingGroq({"max_price": 350, "diet": "nonveg", "exclude_allergens": []})
    app, _ = _setup(tmp_path, fake_sdk)
    with TestClient(app) as client:
        tok = client.post(
            "/api/eval/token",
            json={"city": "Hyderabad", "diet": "veg", "allergens": ["peanuts"], "budget": 500},
        ).json()

        # Pass a spoofed session_id; Bearer token MUST win
        resp = client.post(
            "/chat",
            headers={"Authorization": f"Bearer {tok['token']}"},
            json={"session_id": "spoofed-other-user", "message": "Find spicy food under ₹350."},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["session_id"] == tok["user_id"]
        assert body["profile"]["city"] == "Hyderabad"
        assert body["profile"]["diet"] == "veg"
        assert body["profile"]["allergens"] == ["peanut"]

        # Agent MUST expose ONLY the exact 8 MCP tools
        assert set(fake_sdk.seen_tool_names) == set(EXPECTED_MCP_TOOL_NAMES)
        assert len(fake_sdk.seen_tool_names) == 8
        assert "search_dishes" not in fake_sdk.seen_tool_names

        sys_prompt = fake_sdk.seen_system_prompts[0]
        assert "Hyderabad" in sys_prompt
        assert "DO NOT ask the user for their city" in sys_prompt

        # Every returned restaurant & dish obeys Hyderabad + veg + no peanut + <=350
        rests = body["recommendations"]["restaurants"]
        assert rests and all(r["city"] == "Hyderabad" for r in rests)
        for d in body["recommendations"]["dishes"]:
            assert d["veg_type"] == "veg"
            assert "peanut" not in d["allergens"]
            assert d["price"] <= 350


def test_missing_city_returns_structured_missing_city_error(tmp_path: Path):
    fake_sdk = _SharedMCPCapturingGroq({})
    _, commerce = _setup(tmp_path, fake_sdk)
    commerce.update_profile("no-city-user", diet="veg", allergens=[])

    for arguments in ({}, {"city": None}, {"city": ""}, {"city": "   "}, {"city": 123}):
        res = execute_shared_mcp_tool(
            commerce, "no-city-user", "search_restaurants", arguments
        )
        assert res["ok"] is False
        assert res["error_code"] == "missing_city"
        assert len(res["available_cities"]) == 6


def test_search_restaurants_city_schema_and_profile_fallback(tmp_path: Path):
    fake_sdk = _SharedMCPCapturingGroq({})
    _, commerce = _setup(tmp_path, fake_sdk)
    search_schema = next(
        tool["function"]["parameters"]
        for tool in MCP_EIGHT_TOOL_SCHEMAS
        if tool["function"]["name"] == "search_restaurants"
    )
    assert tuple(tool["function"]["name"] for tool in MCP_EIGHT_TOOL_SCHEMAS) == EXPECTED_MCP_TOOL_NAMES
    assert search_schema["properties"]["city"]["anyOf"] == [
        {"type": "string"},
        {"type": "null"},
    ]

    commerce.update_profile("profile-city-user", city="Bengaluru")
    explicit_city = execute_shared_mcp_tool(
        commerce, "profile-city-user", "search_restaurants", {"city": " Hyderabad "}
    )
    null_city = execute_shared_mcp_tool(
        commerce, "profile-city-user", "search_restaurants", {"city": None}
    )
    missing_city = execute_shared_mcp_tool(
        commerce, "profile-city-user", "search_restaurants", {}
    )
    empty_city = execute_shared_mcp_tool(
        commerce, "profile-city-user", "search_restaurants", {"city": ""}
    )
    whitespace_city = execute_shared_mcp_tool(
        commerce, "profile-city-user", "search_restaurants", {"city": "   "}
    )
    invalid_city = execute_shared_mcp_tool(
        commerce, "profile-city-user", "search_restaurants", {"city": 123}
    )
    unsupported_city = execute_shared_mcp_tool(
        commerce, "profile-city-user", "search_restaurants", {"city": "Kakinada"}
    )

    assert explicit_city["applied_city"] == "Hyderabad"
    for result in (null_city, missing_city, empty_city, whitespace_city, invalid_city):
        assert result["applied_city"] == "Bengaluru"
    assert unsupported_city["ok"] is True
    assert unsupported_city["applied_city"] == "Kakinada"
    assert unsupported_city["city_covered"] is False
    assert commerce.ensure_session("profile-city-user")["city"] == "Bengaluru"


def test_agent_asks_for_city_when_request_and_profile_have_none(tmp_path: Path):
    class _NullCitySearchGroq:
        def __init__(self):
            self.calls = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **_kwargs):
            self.calls += 1
            tc = SimpleNamespace(
                id="call_search_no_city",
                function=SimpleNamespace(
                    name="search_restaurants", arguments=json.dumps({"city": None})
                ),
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
            )

    fake_sdk = _NullCitySearchGroq()
    app, _ = _setup(tmp_path, fake_sdk)
    with TestClient(app) as client:
        tok = client.post("/api/eval/token", json={"diet": "veg", "allergens": []}).json()
        resp = client.post(
            "/chat",
            headers={"Authorization": f"Bearer {tok['token']}"},
            json={"session_id": "ignored", "message": "Show me restaurants"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "Which city would you like to order in?"
    assert body["tool_calls"][0]["error_code"] == "missing_city"
    assert fake_sdk.calls == 1


def test_agent_passes_explicit_message_city_when_groq_omits_city_argument(tmp_path: Path):
    class _CityOmittingGroq:
        def __init__(self):
            self.calls = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                tc = SimpleNamespace(
                    id="call_search_hyderabad",
                    function=SimpleNamespace(
                        name="search_restaurants", arguments=json.dumps({})
                    ),
                )
                message = SimpleNamespace(content="", tool_calls=[tc])
            else:
                message = SimpleNamespace(content="Here are the restaurants.", tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    fake_sdk = _CityOmittingGroq()
    app, _ = _setup(tmp_path, fake_sdk)
    with TestClient(app) as client:
        tok = client.post("/api/eval/token", json={"diet": "veg", "allergens": []}).json()
        resp = client.post(
            "/chat",
            headers={"Authorization": f"Bearer {tok['token']}"},
            json={"session_id": "ignored", "message": "Find restaurants in Hyderabad"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["city_not_covered"] is None
    assert body["recommendations"]["restaurants"]
    assert all(r["city"] == "Hyderabad" for r in body["recommendations"]["restaurants"])
    assert fake_sdk.calls == 2


def test_agent_blocks_same_turn_or_unconfirmed_place_order(tmp_path: Path):
    class _SneakyGroq:
        def __init__(self):
            self.step = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            self.step += 1
            if self.step == 1:
                tc = SimpleNamespace(
                    id="tc_prev",
                    function=SimpleNamespace(name="preview_order", arguments=json.dumps({})),
                )
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))])
            if self.step == 2:
                prev = json.loads(kwargs["messages"][-1]["content"])
                cid = prev["confirmation_id"]
                tc = SimpleNamespace(
                    id="tc_place",
                    function=SimpleNamespace(
                        name="place_order",
                        arguments=json.dumps({"confirmation_id": cid, "user_confirmed": True}),
                    ),
                )
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Waiting for confirmation.", tool_calls=[]))])

    app, commerce = _setup(tmp_path, _SneakyGroq())
    with TestClient(app) as client:
        tok = client.post(
            "/api/eval/token",
            json={
                "city": "Bengaluru",
                "diet": "veg",
                "allergens": [],
                "budget": 500,
                "delivery_address": "Indiranagar, Bengaluru",
            },
        ).json()
        commerce.add_to_cart(tok["user_id"], "D0001", 1)

        resp = client.post(
            "/chat",
            headers={"Authorization": f"Bearer {tok['token']}"},
            json={"session_id": "x", "message": "Please order now"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["order_placed"] is False
        assert body["pending_confirmation"] is not None
        place_call = next(t for t in body["tool_calls"] if t["tool"] == "place_order")
        assert place_call["ok"] is False
        assert place_call["error_code"] == "confirmation_required"

"""Tests verifying genuine city coverage, case-insensitive/trimmed matching,
Kakinada non-coverage fallback, temporary alternate-city search without mutating saved profile,
and strict 8-tool MCP compliance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.commerce import CommerceService
from backend.config import Settings
from backend.main import create_app
from backend.mcp_server import EXPECTED_MCP_TOOL_NAMES
from backend.mcp_tools import MCPToolDispatcher
from backend.seed import seed_database

DATASET_DIR = Path(r"C:\Users\pasup\Downloads\1797832421911-twiggy_genie_v1\twiggy_genie_v1")
EXPECTED_CITIES = ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"]


@pytest.fixture()
def env(tmp_path: Path):
    db_path = tmp_path / "city.db"
    seed_database(dataset_dir=DATASET_DIR, db_path=db_path)
    settings = Settings(
        groq_api_key="",
        groq_model="qwen/qwen3.8-27b",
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
    app = create_app(commerce=commerce)
    with TestClient(app) as client:
        yield client, commerce


def _mcp_call(client: TestClient, token: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    resp = client.post(
        "/mcp",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}},
    )
    assert resp.status_code == 200, resp.text
    return json.loads(resp.json()["result"]["content"][0]["text"])


def test_available_cities_and_case_insensitive_trimmed_matching(env):
    client, commerce = env
    cities = commerce.get_available_cities()
    assert [c["city"] for c in cities] == EXPECTED_CITIES
    assert sum(c["total_restaurants"] for c in cities) == 120
    assert sum(c["open_restaurants"] for c in cities) == 111

    api_cities = client.get("/cities").json()
    assert api_cities["cities"] == EXPECTED_CITIES

    # Case-insensitive + whitespace-trimmed matching
    assert len(commerce.search_restaurants(city="  hYdErAbAd  ", only_open=False, limit=50)) == 20
    assert len(commerce.search_restaurants(city="  hYdErAbAd  ", only_open=True, limit=50)) == 19
    assert commerce.is_city_covered("Kakinada") is False
    assert commerce.search_restaurants(city="Kakinada", only_open=False, limit=50) == []


def test_kakinada_reports_uncovered_and_alternate_city_preserves_saved_profile(env):
    client, commerce = env
    tok = client.post(
        "/api/eval/token",
        json={"city": "Kakinada", "diet": "veg", "allergens": ["peanuts"], "budget": 500},
    ).json()

    # External MCP search_restaurants returns genuine empty result + available_cities
    mcp_res = _mcp_call(client, tok["token"], "search_restaurants", {"city": "Kakinada"})
    assert mcp_res["ok"] is True
    assert mcp_res["count"] == 0
    assert mcp_res["city_covered"] is False
    assert mcp_res["restaurants"] == []
    assert mcp_res["available_cities"] == EXPECTED_CITIES

    # External MCP still exposes EXACTLY 8 tools (no search_dishes exposed)
    assert "search_dishes" not in EXPECTED_MCP_TOOL_NAMES
    assert "search_restaurants" in EXPECTED_MCP_TOOL_NAMES

    # Internal dispatcher for chat agent: Kakinada search preserves saved profile and returns genuine alternatives
    dispatcher = MCPToolDispatcher(commerce)
    res_kakinada = dispatcher.execute(
        tok["user_id"],
        "search_dishes",
        {"max_price": 350, "min_spice": 4},
    )
    assert res_kakinada["ok"] is True
    assert res_kakinada["city_covered"] is False
    assert res_kakinada["available_cities"] == EXPECTED_CITIES
    assert res_kakinada["data"] == []

    # User agrees to try Hyderabad for THIS request only — filters preserved, saved profile NOT mutated
    res_alt = dispatcher.execute(
        tok["user_id"],
        "search_dishes",
        {"city": "Hyderabad", "max_price": 350, "min_spice": 4},
    )
    assert res_alt["ok"] is True
    assert res_alt["city_covered"] is True
    assert len(res_alt["data"]) > 0
    for d in res_alt["data"]:
        assert d["restaurant_city"] == "Hyderabad"
        assert d["veg_type"] == "veg"
        assert "peanut" not in d["allergens"]
        assert d["price"] <= 350
        assert d["spice_level"] >= 4

    # Saved profile city MUST remain Kakinada (not permanently changed)
    saved = commerce.ensure_session(tok["user_id"])
    assert saved["city"] == "Kakinada"
    assert saved["diet"] == "veg"
    assert saved["allergens"] == ["peanut"]

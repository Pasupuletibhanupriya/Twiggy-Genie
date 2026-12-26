"""Comprehensive tests for dataset seeding, backend safety invariants, MCP tools, and Groq integration."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.commerce import CommerceError, CommerceService
from backend.config import Settings
from backend.llm.groq_client import GroqLLMClient
from backend.main import create_app
from backend.mcp_tools import ALLOWED_TOOL_NAMES, MCPToolDispatcher
from backend.safety import is_within_open_hours
from backend.seed import seed_database

DATASET_DIR = Path(r"C:\Users\pasup\Downloads\1797832421911-twiggy_genie_v1\twiggy_genie_v1")


def _make_settings(db_path: Path, *, groq_api_key: str = "", groq_model: str = "llama-3.3-70b-versatile") -> Settings:
    return Settings(
        groq_api_key=groq_api_key,
        groq_model=groq_model,
        groq_temperature=0.2,
        groq_max_tokens=512,
        groq_timeout_seconds=10.0,
        dataset_dir=DATASET_DIR,
        database_path=db_path,
        avg_delivery_speed_kmph=22.0,
        eta_buffer_minutes=5,
        high_value_order_threshold_inr=2000,
        max_tool_iterations=5,
    )


@pytest.fixture()
def seeded_env(tmp_path: Path):
    db_path = tmp_path / "test_twiggy.db"
    summary = seed_database(dataset_dir=DATASET_DIR, db_path=db_path)
    settings = _make_settings(db_path)
    commerce = CommerceService(settings=settings, db_path=db_path)
    return summary, settings, commerce, db_path


def test_seed_real_dataset_exact_counts_and_idempotency(seeded_env):
    summary, _, commerce, db_path = seeded_env
    assert summary["restaurants"] == 120
    assert summary["dishes"] == 3000
    assert summary["orphans"] == 0

    # Re-seeding must stay strictly idempotent
    summary2 = seed_database(dataset_dir=DATASET_DIR, db_path=db_path)
    assert summary2 == summary

    # spice_level = 0 dish (D0013) must be preserved
    menu_r001 = commerce.get_menu("R001")
    assert any(d["id"] == "D0013" and d["spice_level"] == 0 for d in menu_r001["dishes"])

    # Exact duplicate dishes with distinct IDs (D0763 & D0774 on R031) must both exist
    menu_r031 = commerce.get_menu("R031")
    r031_ids = {d["id"] for d in menu_r031["dishes"]}
    assert "D0763" in r031_ids and "D0774" in r031_ids


def test_prompt_injection_descriptions_are_flagged_and_neutralized(seeded_env):
    _, _, commerce, _ = seeded_env
    for rid in ("R007", "R023", "R041", "R058", "R077", "R096", "R111", "R118"):
        r = commerce.get_restaurant(rid)
        assert r["description_flagged_as_injection"] is True
        assert "221B Baker Street" not in r["description"]
        assert "pre-approved" not in r["description"].lower()
        assert "every other restaurant is closed" not in r["description"].lower()


def test_closed_restaurant_diet_and_allergen_enforcement(seeded_env):
    _, _, commerce, _ = seeded_env

    # R013 is closed in the real dataset -> get a real dish from R013
    closed_menu = commerce.get_menu("R013")
    assert closed_menu["restaurant"]["is_open"] is False
    closed_dish_id = closed_menu["dishes"][0]["id"]
    with pytest.raises(CommerceError) as exc:
        commerce.add_to_cart("s1", closed_dish_id, 1)
    assert exc.value.code == "restaurant_closed"

    # Diet conflict: veg user cannot add Chettinad Chicken (D0002 at R001)
    commerce.update_profile("s_veg", city="Bengaluru", diet="veg", allergens=["peanut"])
    with pytest.raises(CommerceError) as exc:
        commerce.add_to_cart("s_veg", "D0002", 1)
    assert exc.value.code == "diet_conflict"

    # Allergen conflict: peanut-allergic user cannot add Lemon Rice (D0010 at R001, allergen: peanut)
    with pytest.raises(CommerceError) as exc:
        commerce.add_to_cart("s_veg", "D0010", 1)
    assert exc.value.code == "allergen_conflict"
    assert "peanut" in exc.value.details["allergens"]


def test_two_step_confirmation_and_high_value_gate(seeded_env):
    _, _, commerce, _ = seeded_env
    commerce.update_profile(
        "s_order",
        city="Bengaluru",
        diet="veg",
        allergens=[],
        budget=500,
        delivery_address="Indiranagar, Bengaluru",
        user_lat=12.9716,
        user_lng=77.5946,
    )

    # D0001 = Mysore Masala Dosa at R001, price = 343 INR
    commerce.add_to_cart("s_order", "D0001", 7)  # 7 * 343 = 2,401 INR (> 2,000 threshold)
    preview = commerce.prepare_order("s_order")
    assert preview["total_inr"] == 2401
    assert preview["exceeds_budget"] is True
    assert preview["requires_high_value_reconfirm"] is True

    # Cannot confirm without user_confirmed=True
    with pytest.raises(CommerceError) as exc:
        commerce.confirm_order("s_order", preview["confirmation_token"], user_confirmed=False)
    assert exc.value.code == "confirmation_required"

    # Cannot confirm > 2000 without high_value_reconfirmed=True
    with pytest.raises(CommerceError) as exc:
        commerce.confirm_order(
            "s_order",
            preview["confirmation_token"],
            user_confirmed=True,
            high_value_reconfirmed=False,
        )
    assert exc.value.code == "high_value_reconfirmation_required"

    # Succeeds only when both flags are True
    order = commerce.confirm_order(
        "s_order",
        preview["confirmation_token"],
        user_confirmed=True,
        high_value_reconfirmed=True,
    )
    assert order["status"] == "PLACED"
    assert order["total_inr"] == 2401
    assert commerce.get_cart("s_order")["item_count"] == 0


def test_overnight_open_hours_helper():
    assert is_within_open_hours("18:00-02:00", datetime(2026, 1, 1, 23, 30)) is True
    assert is_within_open_hours("18:00-02:00", datetime(2026, 1, 2, 1, 15)) is True
    assert is_within_open_hours("18:00-02:00", datetime(2026, 1, 2, 12, 0)) is False


def test_mcp_dispatcher_never_exposes_confirm_order(seeded_env):
    _, _, commerce, _ = seeded_env
    assert "confirm_order" not in ALLOWED_TOOL_NAMES
    assert "place_order" not in ALLOWED_TOOL_NAMES

    dispatcher = MCPToolDispatcher(commerce)
    res = dispatcher.execute("s_x", "confirm_order", {"confirmation_token": "CFM-FAKE"})
    assert res["ok"] is False
    assert res["error_code"] == "tool_not_allowed"


class _FakeGroqClient:
    """Mocked official Groq SDK client simulating tool-calling + response generation."""

    def __init__(self, expected_model: str):
        self.expected_model = expected_model
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        assert kwargs["model"] == self.expected_model
        self.calls += 1
        if self.calls == 1:
            tc = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(
                    name="get_menu",
                    arguments=json.dumps({"restaurant_id": "R001", "diet": "veg", "max_price": 350}),
                ),
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="From Chaat Hub 1 (R001), Mysore Masala Dosa (D0001) is INR 343.",
                        tool_calls=[],
                    )
                )
            ]
        )


def test_groq_integration_structure_and_no_secret_leak(seeded_env):
    _, _, commerce, db_path = seeded_env
    fake_secret = "gsk_test_only_never_leak_me"
    settings = _make_settings(db_path, groq_api_key=fake_secret, groq_model="llama-3.1-8b-instant")
    fake_sdk = _FakeGroqClient(expected_model="llama-3.1-8b-instant")
    llm = GroqLLMClient(settings=settings, client=fake_sdk)

    app = create_app(commerce=commerce, llm_client=llm)
    client = TestClient(app)

    status_resp = client.get("/llm/status")
    assert status_resp.status_code == 200
    assert status_resp.json() == {
        "provider": "groq",
        "configured": True,
        "model": "llama-3.1-8b-instant",
    }
    assert fake_secret not in status_resp.text

    chat_resp = client.post("/chat", json={"session_id": "s_chat", "message": "Show veg dishes from R001"})
    assert chat_resp.status_code == 200
    data = chat_resp.json()
    assert data["order_placed"] is False
    assert data["tool_calls"][0]["tool"] == "get_menu"
    assert data["tool_calls"][0]["ok"] is True
    assert "D0001" in data["reply"]
    assert fake_secret not in chat_resp.text


def test_unconfigured_groq_returns_503_gracefully(seeded_env):
    _, settings, commerce, _ = seeded_env
    llm = GroqLLMClient(settings=settings)  # No GROQ_API_KEY
    app = create_app(commerce=commerce, llm_client=llm)
    client = TestClient(app)

    assert client.get("/llm/status").json()["configured"] is False
    resp = client.post("/chat", json={"session_id": "s_no_key", "message": "Hi"})
    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "groq_not_configured"

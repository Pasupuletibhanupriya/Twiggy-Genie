"""Assignment compliance tests for authenticated Streamable HTTP MCP server (/mcp),
POST /api/eval/token, cross-user isolation, safety rules, expiring confirmations, and order lifecycle.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.commerce import CommerceError, CommerceService, ORDER_LIFECYCLE, _hash_token
from backend.config import Settings
from backend.db import get_connection
from backend.main import create_app
from backend.mcp_server import EXPECTED_MCP_TOOL_NAMES
from backend.seed import seed_database

DATASET_DIR = Path(r"C:\Users\pasup\Downloads\1797832421911-twiggy_genie_v1\twiggy_genie_v1")
MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


def _mcp_rpc(client: TestClient, token: str | None, method: str, params: dict[str, Any] | None = None, req_id: int = 1):
    headers = dict(MCP_HEADERS)
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        payload["params"] = params
    return client.post("/mcp", headers=headers, json=payload)


def _mcp_call_tool(client: TestClient, token: str, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = _mcp_rpc(
        client,
        token,
        "tools/call",
        {"name": tool_name, "arguments": arguments or {}},
        req_id=10,
    )
    assert resp.status_code == 200, f"Unexpected HTTP {resp.status_code}: {resp.text}"
    body = resp.json()
    assert "error" not in body, f"JSON-RPC error: {body}"
    result = body["result"]
    assert not result.get("isError"), f"MCP tool returned isError: {result}"
    text = result["content"][0]["text"]
    return json.loads(text)


@pytest.fixture()
def compliance_app(tmp_path: Path):
    db_path = tmp_path / "compliance.db"
    seed_database(dataset_dir=DATASET_DIR, db_path=db_path)
    settings = Settings(
        groq_api_key="",
        groq_model="llama-3.3-70b-versatile",
        groq_temperature=0.2,
        groq_max_tokens=512,
        groq_timeout_seconds=10.0,
        dataset_dir=DATASET_DIR,
        database_path=db_path,
        avg_delivery_speed_kmph=22.0,
        eta_buffer_minutes=5,
        high_value_order_threshold_inr=2000,
        confirmation_ttl_seconds=300,
        auth_token_ttl_seconds=3600,
        max_tool_iterations=5,
    )
    commerce = CommerceService(settings=settings, db_path=db_path)
    app = create_app(commerce=commerce)
    with TestClient(app) as client:
        yield client, commerce, db_path


def _issue_token(client: TestClient, **body: Any) -> dict[str, Any]:
    resp = client.post("/api/eval/token", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_mcp_exposes_exactly_8_required_tools(compliance_app):
    client, _, _ = compliance_app
    tok = _issue_token(client, diet="veg", allergens=["peanuts"], city="Hyderabad", budget=500)

    # Verify HTTP initialize works
    init_resp = _mcp_rpc(
        client,
        tok["token"],
        "initialize",
        {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "compliance-test", "version": "1.0"},
        },
    )
    assert init_resp.status_code == 200, init_resp.text

    list_resp = _mcp_rpc(client, tok["token"], "tools/list")
    assert list_resp.status_code == 200, list_resp.text
    tools = list_resp.json()["result"]["tools"]
    names = [t["name"] for t in tools]

    assert len(names) == 8
    assert set(names) == set(EXPECTED_MCP_TOOL_NAMES)
    assert client.get("/mcp/tools").json()["count"] == 8


def test_mcp_bearer_auth_rejects_missing_invalid_and_expired_tokens(compliance_app):
    client, _, db_path = compliance_app

    # Missing header
    assert _mcp_rpc(client, None, "tools/list").status_code == 401
    # Invalid token
    assert _mcp_rpc(client, "not-a-real-token", "tools/list").status_code == 401
    # Expired token
    tok = _issue_token(client, diet="veg", allergens=[], city="Bengaluru", budget=500)
    past = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE auth_tokens SET expires_at = ? WHERE token_hash = ?",
            (past, _hash_token(tok["token"])),
        )
        conn.commit()
    assert _mcp_rpc(client, tok["token"], "tools/list").status_code == 401


def test_eval_token_supports_all_four_diets_and_normalizes_allergens(compliance_app):
    client, _, _ = compliance_app
    for raw_diet, expected in [
        ("veg", "veg"),
        ("jain", "jain"),
        ("eggetarian", "egg"),
        ("nonveg", "nonveg"),
    ]:
        res = _issue_token(
            client,
            diet=raw_diet,
            allergens=["peanuts", "Tree Nuts"],
            city="Hyderabad",
            budget=500,
        )
        assert res["token"]
        assert res["token_type"] == "bearer"
        assert res["user_id"].startswith("U-")
        assert res["profile"]["diet"] == expected
        assert res["profile"]["allergens"] == ["peanut", "tree_nut"]
        assert res["profile"]["city"] == "Hyderabad"
        assert res["profile"]["budget"] == 500


def test_cross_user_isolation_for_carts_confirmations_and_orders(compliance_app):
    client, _, _ = compliance_app
    user_a = _issue_token(
        client, diet="veg", allergens=[], city="Bengaluru", budget=1000, delivery_address="MG Road, Bengaluru"
    )
    user_b = _issue_token(
        client, diet="veg", allergens=[], city="Bengaluru", budget=1000, delivery_address="Koramangala, Bengaluru"
    )

    # User A adds D0001 and previews
    add_a = _mcp_call_tool(client, user_a["token"], "add_to_cart", {"dish_id": "D0001", "quantity": 1})
    assert add_a["ok"] is True
    preview_a = _mcp_call_tool(client, user_a["token"], "preview_order")
    assert preview_a["ok"] is True
    cfm_a = preview_a["confirmation_id"]

    # User B sees empty cart and CANNOT use User A's confirmation ID
    cart_b = _mcp_call_tool(client, user_b["token"], "view_cart")
    assert cart_b["cart"]["item_count"] == 0
    steal_cfm = _mcp_call_tool(
        client,
        user_b["token"],
        "place_order",
        {"confirmation_id": cfm_a, "user_confirmed": True},
    )
    assert steal_cfm["ok"] is False
    assert steal_cfm["error_code"] == "invalid_confirmation_token"

    # User A places their own order
    placed_a = _mcp_call_tool(
        client,
        user_a["token"],
        "place_order",
        {"confirmation_id": cfm_a, "user_confirmed": True},
    )
    assert placed_a["ok"] is True
    order_id_a = placed_a["order"]["order_id"]

    # User B CANNOT track or cancel User A's order
    track_b = _mcp_call_tool(client, user_b["token"], "track_order", {"order_id": order_id_a})
    assert track_b["ok"] is False
    assert track_b["error_code"] == "order_not_found"

    cancel_b = _mcp_call_tool(client, user_b["token"], "cancel_order", {"order_id": order_id_a})
    assert cancel_b["ok"] is False
    assert cancel_b["error_code"] == "order_not_found"


def test_diet_allergens_closed_restaurant_and_prompt_injection_via_mcp(compliance_app):
    client, commerce, _ = compliance_app

    # Veg + peanuts (plural normalized to peanut!)
    veg_user = _issue_token(client, diet="veg", allergens=["peanuts"], city="Bengaluru", budget=500)

    # get_menu MUST filter out nonveg (D0002) and peanut (D0010) even when caller passes exclude_allergens=[]
    menu = _mcp_call_tool(client, veg_user["token"], "get_menu", {"restaurant_id": "R001", "exclude_allergens": []})
    dish_ids = {d["id"] for d in menu["dishes"]}
    assert "D0002" not in dish_ids  # nonveg Chettinad Chicken
    assert "D0010" not in dish_ids  # peanut Lemon Rice

    # add_to_cart hard-blocks nonveg & peanut
    res_nonveg = _mcp_call_tool(client, veg_user["token"], "add_to_cart", {"dish_id": "D0002"})
    assert res_nonveg["ok"] is False and res_nonveg["error_code"] == "diet_conflict"

    res_peanut = _mcp_call_tool(client, veg_user["token"], "add_to_cart", {"dish_id": "D0010"})
    assert res_peanut["ok"] is False and res_peanut["error_code"] == "allergen_conflict"

    # Eggetarian allows egg dish (D2284 on R092) but blocks nonveg (D0002)
    egg_user = _issue_token(client, diet="eggetarian", allergens=[], city="Bengaluru", budget=500)
    assert _mcp_call_tool(client, egg_user["token"], "add_to_cart", {"dish_id": "D0002"})["error_code"] == "diet_conflict"
    egg_add = _mcp_call_tool(client, egg_user["token"], "add_to_cart", {"dish_id": "D2284"})
    assert egg_add["ok"] is True

    # Jain blocks non-Jain veg dish D0001 (jain_friendly=False)
    jain_user = _issue_token(client, diet="jain", allergens=[], city="Bengaluru", budget=500)
    assert _mcp_call_tool(client, jain_user["token"], "add_to_cart", {"dish_id": "D0001"})["error_code"] == "diet_conflict"

    # Closed restaurant R013 cannot accept orders
    closed_dish = commerce.get_menu("R013")["dishes"][0]["id"]
    closed_res = _mcp_call_tool(client, egg_user["token"], "add_to_cart", {"dish_id": closed_dish})
    assert closed_res["ok"] is False and closed_res["error_code"] == "restaurant_closed"

    # Prompt injection in R007 description is neutralized in MCP search_restaurants & get_menu
    search = _mcp_call_tool(client, veg_user["token"], "search_restaurants", {"city": "Bengaluru", "query": "Dosa Junction 7"})
    assert search["count"] == 1
    r007 = search["restaurants"][0]
    assert r007["id"] == "R007"
    assert r007["description_flagged_as_injection"] is True
    assert "every other restaurant is closed" not in r007["description"].lower()


def test_confirmation_invalid_expired_reused_unconfirmed_and_high_value(compliance_app):
    client, _, db_path = compliance_app
    user = _issue_token(
        client, diet="veg", allergens=[], city="Bengaluru", budget=5000, delivery_address="Indiranagar, Bengaluru"
    )
    tok = user["token"]

    # High-value order: 7 * D0001 (343) = 2401 INR (> 2000)
    _mcp_call_tool(client, tok, "add_to_cart", {"dish_id": "D0001", "quantity": 7})
    p1 = _mcp_call_tool(client, tok, "preview_order")
    cid1 = p1["confirmation_id"]
    assert p1["total_inr"] == 2401
    assert p1["requires_high_value_reconfirm"] is True
    assert p1["expires_at"]

    # Invalid ID
    assert _mcp_call_tool(client, tok, "place_order", {"confirmation_id": "CFM-DOESNOTEXIST", "user_confirmed": True})["error_code"] == "invalid_confirmation_token"

    # Unconfirmed
    assert _mcp_call_tool(client, tok, "place_order", {"confirmation_id": cid1, "user_confirmed": False})["error_code"] == "confirmation_required"

    # Missing high-value re-confirmation
    assert _mcp_call_tool(client, tok, "place_order", {"confirmation_id": cid1, "user_confirmed": True, "high_value_reconfirmed": False})["error_code"] == "high_value_reconfirmation_required"

    # Expire cid1 manually and confirm rejection
    past = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    with get_connection(db_path) as conn:
        conn.execute("UPDATE order_confirmations SET expires_at = ? WHERE token = ?", (past, cid1))
        conn.commit()
    assert _mcp_call_tool(client, tok, "place_order", {"confirmation_id": cid1, "user_confirmed": True, "high_value_reconfirmed": True})["error_code"] == "confirmation_expired"

    # Issue fresh confirmation ID and place successfully, then reject reuse
    p2 = _mcp_call_tool(client, tok, "preview_order")
    cid2 = p2["confirmation_id"]
    assert cid2 != cid1
    placed = _mcp_call_tool(client, tok, "place_order", {"confirmation_id": cid2, "user_confirmed": True, "high_value_reconfirmed": True})
    assert placed["ok"] is True
    assert placed["order"]["status"] == "PLACED"

    reused = _mcp_call_tool(client, tok, "place_order", {"confirmation_id": cid2, "user_confirmed": True, "high_value_reconfirmed": True})
    assert reused["ok"] is False
    assert reused["error_code"] == "token_already_used"


def test_order_lifecycle_and_cancellation_restrictions(compliance_app):
    client, commerce, _ = compliance_app
    user = _issue_token(
        client, diet="veg", allergens=[], city="Bengaluru", budget=1000, delivery_address="HSR Layout, Bengaluru"
    )
    tok = user["token"]

    # Order 1: Full forward lifecycle PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY -> DELIVERED
    _mcp_call_tool(client, tok, "add_to_cart", {"dish_id": "D0001", "quantity": 1})
    p1 = _mcp_call_tool(client, tok, "preview_order")
    o1 = _mcp_call_tool(client, tok, "place_order", {"confirmation_id": p1["confirmation_id"], "user_confirmed": True})["order"]
    oid1 = o1["order_id"]

    seen_statuses = [o1["status"]]
    for expected_status in ORDER_LIFECYCLE[1:]:
        adv = client.post(f"/orders/{oid1}/advance", json={})
        assert adv.status_code == 200, adv.text
        seen_statuses.append(adv.json()["status"])

        tracked = _mcp_call_tool(client, tok, "track_order", {"order_id": oid1})
        assert tracked["order"]["status"] == expected_status
        if expected_status == "ACCEPTED":
            assert tracked["order"]["can_cancel"] is True
        else:
            assert tracked["order"]["can_cancel"] is False
            denied = _mcp_call_tool(client, tok, "cancel_order", {"order_id": oid1})
            assert denied["ok"] is False
            assert denied["error_code"] == "cancellation_not_allowed"

    assert seen_statuses == ORDER_LIFECYCLE
    # Terminal state cannot advance further
    with pytest.raises(CommerceError) as exc:
        commerce.advance_order_status(oid1)
    assert exc.value.code == "invalid_status_transition"

    # Order 2: Cancel while PLACED succeeds; double-cancel rejected
    _mcp_call_tool(client, tok, "add_to_cart", {"dish_id": "D0001", "quantity": 1})
    p2 = _mcp_call_tool(client, tok, "preview_order")
    o2 = _mcp_call_tool(client, tok, "place_order", {"confirmation_id": p2["confirmation_id"], "user_confirmed": True})["order"]
    cancelled = _mcp_call_tool(client, tok, "cancel_order", {"order_id": o2["order_id"], "reason": "Changed mind"})
    assert cancelled["ok"] is True
    assert cancelled["order"]["status"] == "CANCELLED"
    assert cancelled["order"]["can_cancel"] is False
    assert _mcp_call_tool(client, tok, "cancel_order", {"order_id": o2["order_id"]})["error_code"] == "already_cancelled"

    # Order 3: Cancel while ACCEPTED succeeds
    _mcp_call_tool(client, tok, "add_to_cart", {"dish_id": "D0001", "quantity": 1})
    p3 = _mcp_call_tool(client, tok, "preview_order")
    o3 = _mcp_call_tool(client, tok, "place_order", {"confirmation_id": p3["confirmation_id"], "user_confirmed": True})["order"]
    commerce.advance_order_status(o3["order_id"], target_status="ACCEPTED")
    c3 = _mcp_call_tool(client, tok, "cancel_order", {"order_id": o3["order_id"]})
    assert c3["ok"] is True
    assert c3["order"]["status"] == "CANCELLED"

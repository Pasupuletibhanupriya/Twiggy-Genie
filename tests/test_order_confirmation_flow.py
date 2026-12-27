"""Regression tests for the Twiggy Genie order confirmation flow.

Verifies:
1. Clicking "Preview Order & Confirm" opens the Order Preview modal (never Profile & Food Preferences).
2. Profile & Food Preferences modal is only triggered by Profile, Location, or Edit Preferences buttons.
3. Missing delivery address is collected inline inside the Order Preview modal without overwriting profile fields.
4. Full backend flow: add -> prepare (fails without address) -> save only delivery_address -> prepare ->
   reject unconfirmed -> confirm -> visible in My Orders -> cancel works.
5. High-value orders (> ₹2,000) require explicit second confirmation.
"""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from backend.commerce import CommerceService
from backend.config import Settings
from backend.llm.groq_client import GroqLLMClient
from backend.main import create_app
from backend.seed import seed_database

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = Path(r"C:\Users\pasup\Downloads\1797832421911-twiggy_genie_v1\twiggy_genie_v1")


def _build_client(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "order_flow.db"
    seed_database(dataset_dir=DATASET_DIR, db_path=db_path)
    settings = Settings(
        groq_api_key="",
        groq_model="openai/gpt-oss-20b",
        groq_temperature=0.2,
        groq_max_tokens=512,
        groq_timeout_seconds=10.0,
        dataset_dir=DATASET_DIR,
        database_path=db_path,
        avg_delivery_speed_kmph=22.0,
        eta_buffer_minutes=5,
        confirmation_ttl_seconds=300,
        high_value_order_threshold_inr=2000,
    )
    commerce = CommerceService(settings=settings, db_path=db_path)
    app = create_app(commerce=commerce, llm_client=GroqLLMClient(settings=settings))
    return TestClient(app)


def _extract_js_function(source: str, name: str) -> str:
    marker = f"function {name}("
    idx = source.find(marker)
    assert idx != -1, f"Missing JS function: {name}"
    start = source.find("{", idx)
    depth = 0
    for i in range(start, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[idx : i + 1]
    raise AssertionError(f"Unclosed JS function: {name}")


def test_preview_order_button_opens_preview_modal_not_profile_modal():
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")
    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")

    # Wiring check
    assert 'getElementById("previewOrderBtn").addEventListener("click", handlePreviewOrder)' in js
    assert 'getElementById("confirmPlaceOrderBtn").addEventListener("click", handleConfirmOrder)' in js
    assert 'id="previewModal"' in html
    assert 'id="confirmPlaceOrderBtn"' in html

    # Profile modal must ONLY be opened by the Profile button
    profile_modal_calls = re.findall(r'.*openProfileModal.*', js)
    non_def_calls = [
        line.strip()
        for line in profile_modal_calls
        if not re.match(r"^(async\s+)?function\s+openProfileModal\s*\(", line.strip())
    ]
    assert non_def_calls == [
        'document.getElementById("headerProfileBtn").addEventListener("click", openProfileModal);'
    ], f"Unexpected openProfileModal callers: {non_def_calls}"
    assert 'id="editProfileBtn"' not in html

    # handlePreviewOrder and requestOrderPreview must NEVER call openProfileModal
    preview_fn = _extract_js_function(js, "handlePreviewOrder")
    req_preview_fn = _extract_js_function(js, "requestOrderPreview")
    addr_step_fn = _extract_js_function(js, "renderPreviewAddressStep")
    render_preview_fn = _extract_js_function(js, "renderPreviewModal")
    confirm_fn = _extract_js_function(js, "handleConfirmOrder")
    success_fn = _extract_js_function(js, "renderOrderSuccessModal")

    assert "openProfileModal" not in preview_fn
    assert "openProfileModal" not in req_preview_fn
    assert "openProfileModal" not in addr_step_fn
    assert "renderPreviewAddressStep(" in preview_fn
    assert "requestOrderPreview(" in preview_fn
    assert 'openModal("previewModal")' in addr_step_fn
    assert 'openModal("previewModal")' in render_preview_fn

    # Both preview states must show restaurant, items, quantities, subtotal, and total
    for fn_src, label in ((addr_step_fn, "address step"), (render_preview_fn, "confirmation step")):
        assert "Restaurant" in fn_src, f"Restaurant missing in {label}"
        assert "Subtotal" in fn_src, f"Subtotal missing in {label}"
        assert "Total" in fn_src, f"Total missing in {label}"
        assert "i.quantity" in fn_src, f"Quantities missing in {label}"

    # Address step keeps Confirm button disabled and saves only delivery_address
    assert "confirmBtn.disabled = true" in addr_step_fn
    assert "delivery_address: addr" in addr_step_fn
    assert "previewDeliveryAddressInput" in addr_step_fn

    # Confirmation step keeps Confirm button disabled until explicit confirmation checkbox(es) checked
    assert "confirmBtn.disabled = true" in render_preview_fn
    assert "chkExplicitConfirm" in render_preview_fn
    assert "chkHighValueConfirm" in render_preview_fn

    # Order Placed Successfully screen and My Orders integration
    assert 'id="orderSuccessModal"' in html
    assert "Order Placed Successfully!" in html
    assert 'id="viewMyOrdersBtn"' in html
    assert "My Orders" in html
    assert 'openModal("orderSuccessModal")' in success_fn

    # Success screen and toast must only happen AFTER backend returns status === "PLACED"
    assert 'order.status !== "PLACED"' in confirm_fn
    check_pos = confirm_fn.index('order.status !== "PLACED"')
    success_pos = confirm_fn.index("renderOrderSuccessModal(order)")
    toast_pos = confirm_fn.index("placed successfully!")
    assert check_pos < success_pos
    assert check_pos < toast_pos
    assert "renderRecentOrdersList()" in confirm_fn


def test_complete_order_confirmation_and_inline_address_backend_flow(tmp_path: Path):
    client = _build_client(tmp_path)
    sid = "sess-order-flow-1"

    # 1. Create profile with city, diet, allergens, budget, and NO delivery_address
    r = client.put(
        f"/sessions/{sid}/profile",
        json={"city": "Hyderabad", "diet": "veg", "allergens": ["peanut"], "budget": 1000},
    )
    assert r.status_code == 200
    assert r.json()["delivery_address"] is None

    # 2. Pick a real open restaurant and a real compatible dish
    rests = client.get("/restaurants", params={"city": "Hyderabad", "only_open": "true", "limit": 5}).json()
    assert rests
    chosen_dish = None
    chosen_rest = None
    for rest in rests:
        menu = client.get(
            f"/restaurants/{rest['id']}/menu",
            params={"diet": "veg", "exclude_allergens": "peanut", "limit": 10},
        ).json()["dishes"]
        if menu:
            chosen_rest = rest
            chosen_dish = menu[0]
            break
    assert chosen_dish is not None and chosen_rest is not None

    # 3. Add dish to cart
    cart_resp = client.post("/cart/add", json={"session_id": sid, "dish_id": chosen_dish["id"], "quantity": 2})
    assert cart_resp.status_code == 200
    cart = cart_resp.json()
    assert cart["item_count"] == 2
    assert cart["subtotal_inr"] == chosen_dish["price"] * 2

    # 4. Preparing order without delivery address returns missing_address
    prep_fail = client.post("/orders/prepare", json={"session_id": sid})
    assert prep_fail.status_code == 400
    assert prep_fail.json()["detail"]["code"] == "missing_address"

    # 5. Inline address update saves ONLY delivery_address and preserves all other profile fields
    addr_resp = client.put(
        f"/sessions/{sid}/profile",
        json={"delivery_address": "12 Park Avenue, Jubilee Hills"},
    )
    assert addr_resp.status_code == 200
    prof = addr_resp.json()
    assert prof["delivery_address"] == "12 Park Avenue, Jubilee Hills"
    assert prof["city"] == "Hyderabad"
    assert prof["diet"] == "veg"
    assert prof["allergens"] == ["peanut"]
    assert prof["budget"] == 1000

    # 6. Prepare order now succeeds and returns full preview details
    prep = client.post(
        "/orders/prepare",
        json={"session_id": sid, "delivery_address": prof["delivery_address"]},
    )
    assert prep.status_code == 200
    preview = prep.json()
    assert preview["confirmation_id"].startswith("CFM-")
    assert preview["restaurant_name"] == chosen_rest["name"]
    assert preview["items"][0]["quantity"] == 2
    assert preview["total_inr"] == chosen_dish["price"] * 2
    assert preview["status"] == "awaiting_user_confirmation"

    # 7. Unconfirmed placement is rejected; cart remains intact
    bad_confirm = client.post(
        "/orders/confirm",
        json={
            "session_id": sid,
            "confirmation_token": preview["confirmation_id"],
            "user_confirmed": False,
        },
    )
    assert bad_confirm.status_code == 400
    assert client.get(f"/sessions/{sid}/cart").json()["item_count"] == 2

    # 8. Explicit user confirmation places order and clears cart
    confirm = client.post(
        "/orders/confirm",
        json={
            "session_id": sid,
            "confirmation_token": preview["confirmation_id"],
            "user_confirmed": True,
            "high_value_reconfirmed": bool(preview["requires_high_value_reconfirm"]),
        },
    )
    assert confirm.status_code == 200
    order = confirm.json()
    assert order["status"] == "PLACED"
    assert order["restaurant_name"] == chosen_rest["name"]
    assert order["total_inr"] == chosen_dish["price"] * 2
    assert client.get(f"/sessions/{sid}/cart").json()["item_count"] == 0

    # 9. Order is retrievable in My Orders and cancellable while PLACED
    fetched = client.get(f"/orders/{order['order_id']}", params={"session_id": sid})
    assert fetched.status_code == 200
    assert fetched.json()["order_id"] == order["order_id"]
    assert fetched.json()["can_cancel"] is True

    cancelled = client.post(
        f"/orders/{order['order_id']}/cancel",
        json={"session_id": sid, "reason": "Customer changed mind"},
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "CANCELLED"


def test_high_value_order_requires_second_confirmation(tmp_path: Path):
    client = _build_client(tmp_path)
    sid = "sess-order-flow-hv"
    client.put(
        f"/sessions/{sid}/profile",
        json={"city": "Hyderabad", "diet": "nonveg", "allergens": [], "delivery_address": "10 Main Road"},
    )
    rests = client.get("/restaurants", params={"city": "Hyderabad", "only_open": "true", "limit": 5}).json()
    dish = None
    for rest in rests:
        menu = client.get(f"/restaurants/{rest['id']}/menu", params={"limit": 10}).json()["dishes"]
        if menu:
            dish = max(menu, key=lambda d: d["price"])
            break
    assert dish is not None
    qty = max(2, (2100 // dish["price"]) + 1)
    assert client.post("/cart/add", json={"session_id": sid, "dish_id": dish["id"], "quantity": qty}).status_code == 200

    preview = client.post("/orders/prepare", json={"session_id": sid}).json()
    assert preview["requires_high_value_reconfirm"] is True
    assert preview["total_inr"] > 2000

    # Reject without high-value reconfirmation
    rejected = client.post(
        "/orders/confirm",
        json={
            "session_id": sid,
            "confirmation_token": preview["confirmation_id"],
            "user_confirmed": True,
            "high_value_reconfirmed": False,
        },
    )
    assert rejected.status_code == 400
    assert rejected.json()["detail"]["code"] == "high_value_reconfirmation_required"

    # Succeed with both confirmations
    accepted = client.post(
        "/orders/confirm",
        json={
            "session_id": sid,
            "confirmation_token": preview["confirmation_id"],
            "user_confirmed": True,
            "high_value_reconfirmed": True,
        },
    )
    assert accepted.status_code == 200
    assert accepted.json()["status"] == "PLACED"

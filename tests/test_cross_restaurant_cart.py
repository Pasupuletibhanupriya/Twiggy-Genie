"""Regression tests for the cross-restaurant cart replacement experience.

Verifies:
1. Backend never exposes internal restaurant IDs (e.g., R077, R058) in the error message.
2. Error details carry real current and newly selected restaurant names.
3. Confirming replacement (POST /cart/replace) atomically clears the old cart and adds the new item.
4. Cancelling (not calling replace) preserves the existing cart completely.
5. Duplicate replacement calls do not double-add quantities.
6. Closed restaurants, diet conflicts, and allergen conflicts are rejected WITHOUT wiping the existing cart.
7. Cross-user cart isolation is preserved.
8. Frontend modal copy, buttons, duplicate-click guard, ID scrubbing, and mobile CSS are wired properly.
"""

from __future__ import annotations

import re
import shutil
import subprocess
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
    db_path = tmp_path / "cross_rest.db"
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


def _find_two_open_restaurants_with_compatible_dishes(client: TestClient, diet: str = "veg", exclude: str = ""):
    rests = client.get("/restaurants", params={"city": "Hyderabad", "only_open": "true", "limit": 20}).json()
    found = []
    for rest in rests:
        params = {"diet": diet, "limit": 10}
        if exclude:
            params["exclude_allergens"] = exclude
        dishes = client.get(f"/restaurants/{rest['id']}/menu", params=params).json()["dishes"]
        if dishes:
            found.append((rest, dishes[0]))
        if len(found) == 2:
            return found[0], found[1]
    raise AssertionError("Could not find two compatible open restaurants in dataset")


def test_cross_restaurant_error_hides_ids_and_supports_keep_and_replace(tmp_path: Path):
    client = _build_client(tmp_path)
    sid_a = "sess-cross-a"
    sid_b = "sess-cross-b"
    client.put(f"/sessions/{sid_a}/profile", json={"city": "Hyderabad", "diet": "veg", "allergens": []})
    client.put(f"/sessions/{sid_b}/profile", json={"city": "Hyderabad", "diet": "veg", "allergens": []})

    (rest1, dish1), (rest2, dish2) = _find_two_open_restaurants_with_compatible_dishes(client)

    # Seed User A and User B carts from restaurant 1
    assert client.post("/cart/add", json={"session_id": sid_a, "dish_id": dish1["id"], "quantity": 2}).status_code == 200
    assert client.post("/cart/add", json={"session_id": sid_b, "dish_id": dish1["id"], "quantity": 1}).status_code == 200

    # User A tries adding from restaurant 2 -> must fail cleanly with NO internal IDs
    conflict = client.post("/cart/add", json={"session_id": sid_a, "dish_id": dish2["id"], "quantity": 1})
    assert conflict.status_code == 400
    detail = conflict.json()["detail"]
    assert detail["code"] == "multiple_restaurants"
    assert detail["message"] == "Your cart contains items from another restaurant. Would you like to replace your cart?"
    assert not re.search(r"\bR\d{3}\b", detail["message"]), f"Internal ID leaked: {detail['message']}"
    assert detail["details"]["current_restaurant_name"] == rest1["name"]
    assert detail["details"]["new_restaurant_name"] == rest2["name"]
    assert detail["details"]["dish_name"] == dish2["name"]

    # CANCEL action ("No, Keep my existing cart"): existing cart must remain untouched
    kept_cart = client.get(f"/sessions/{sid_a}/cart").json()
    assert kept_cart["restaurant_id"] == rest1["id"]
    assert kept_cart["restaurant_name"] == rest1["name"]
    assert kept_cart["item_count"] == 2
    assert kept_cart["items"][0]["dish_id"] == dish1["id"]

    # REPLACE action ("Yes, Replace my cart"): atomically clears old cart & adds new dish
    replaced = client.post("/cart/replace", json={"session_id": sid_a, "dish_id": dish2["id"], "quantity": 1})
    assert replaced.status_code == 200
    new_cart = replaced.json()
    assert new_cart["restaurant_id"] == rest2["id"]
    assert new_cart["restaurant_name"] == rest2["name"]
    assert new_cart["item_count"] == 1
    assert new_cart["items"][0]["dish_id"] == dish2["id"]

    # Duplicate replace call must NOT double-add the item quantity
    replaced_again = client.post("/cart/replace", json={"session_id": sid_a, "dish_id": dish2["id"], "quantity": 1})
    assert replaced_again.status_code == 200
    assert replaced_again.json()["item_count"] == 1
    assert replaced_again.json()["items"][0]["quantity"] == 1

    # Cross-user isolation: User B's cart is completely unaffected
    cart_b = client.get(f"/sessions/{sid_b}/cart").json()
    assert cart_b["restaurant_id"] == rest1["id"]
    assert cart_b["item_count"] == 1


def test_replace_cart_preserves_existing_cart_when_validation_fails(tmp_path: Path):
    client = _build_client(tmp_path)
    sid = "sess-cross-safety"
    client.put(
        f"/sessions/{sid}/profile",
        json={"city": "Hyderabad", "diet": "veg", "allergens": ["peanut"]},
    )

    (rest1, dish1), _ = _find_two_open_restaurants_with_compatible_dishes(client, diet="veg", exclude="peanut")
    assert client.post("/cart/add", json={"session_id": sid, "dish_id": dish1["id"], "quantity": 2}).status_code == 200

    # Find a closed restaurant dish from dataset
    all_rests_resp = client.get("/restaurants", params={"only_open": "false", "limit": 50})
    assert all_rests_resp.status_code == 200
    all_rests = all_rests_resp.json()
    closed_rest = next(r for r in all_rests if not r["is_open"])
    closed_dish = client.get(f"/restaurants/{closed_rest['id']}/menu", params={"limit": 1}).json()["dishes"][0]

    bad_closed = client.post("/cart/replace", json={"session_id": sid, "dish_id": closed_dish["id"], "quantity": 1})
    assert bad_closed.status_code == 400
    assert bad_closed.json()["detail"]["code"] == "restaurant_closed"

    # Find a nonveg dish in an open restaurant
    open_rests_resp = client.get("/restaurants", params={"only_open": "true", "limit": 50})
    assert open_rests_resp.status_code == 200
    open_rests = open_rests_resp.json()
    nonveg_dish = None
    for rest in open_rests:
        if rest["id"] == rest1["id"]:
            continue
        menu = client.get(f"/restaurants/{rest['id']}/menu", params={"limit": 25}).json()["dishes"]
        nonveg_dish = next((d for d in menu if d["veg_type"] == "nonveg"), None)
        if nonveg_dish:
            break
    assert nonveg_dish is not None

    bad_diet = client.post("/cart/replace", json={"session_id": sid, "dish_id": nonveg_dish["id"], "quantity": 1})
    assert bad_diet.status_code == 400
    assert bad_diet.json()["detail"]["code"] == "diet_conflict"

    # Find a peanut allergen dish in an open restaurant
    peanut_dish = None
    for rest in open_rests:
        if rest["id"] == rest1["id"]:
            continue
        menu = client.get(f"/restaurants/{rest['id']}/menu", params={"diet": "veg", "limit": 25}).json()["dishes"]
        peanut_dish = next((d for d in menu if "peanut" in d.get("allergens", [])), None)
        if peanut_dish:
            break
    assert peanut_dish is not None

    bad_allergen = client.post("/cart/replace", json={"session_id": sid, "dish_id": peanut_dish["id"], "quantity": 1})
    assert bad_allergen.status_code == 400
    assert bad_allergen.json()["detail"]["code"] == "allergen_conflict"

    # Original valid cart MUST remain completely intact after all rejected replace attempts
    cart = client.get(f"/sessions/{sid}/cart").json()
    assert cart["restaurant_id"] == rest1["id"]
    assert cart["item_count"] == 2
    assert cart["items"][0]["dish_id"] == dish1["id"]


def test_frontend_replace_cart_modal_and_friendly_errors():
    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")
    css = (ROOT / "frontend/styles.css").read_text(encoding="utf-8")

    # Modal elements and exact required customer copy
    assert 'id="replaceCartModal"' in html
    assert "Your cart contains items from another restaurant. Would you like to replace your cart?" in html
    assert 'id="replaceCurrentRestaurantName"' in html
    assert 'id="replaceNewRestaurantName"' in html
    assert "Yes, Replace my cart" in html
    assert "No, Keep my existing cart" in html
    assert 'id="confirmReplaceCartBtn"' in html
    assert 'id="keepCartBtn"' in html

    # Event wiring & duplicate prevention
    assert 'cartActionInFlight' in js
    assert 'openReplaceCartModal(' in js
    assert 'handleConfirmReplaceCart' in js
    assert 'handleKeepExistingCart' in js
    assert 'api("/cart/replace"' in js

    # Responsive CSS for mobile stacking
    assert ".replace-cart-actions" in css
    assert "flex-direction: column-reverse;" in css

    # Verify JS scrubs R077/R058 style restaurant IDs via Node
    node = shutil.which("node")
    assert node is not None
    syntax = subprocess.run([node, "--check", str(ROOT / "frontend/app.js")], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    harness = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[1], 'utf8');
const idx = src.indexOf('function friendlyErrorMessage(');
let depth = 0, start = src.indexOf('{', idx), i = start;
for (; i < src.length; i++) {
  if (src[i] === '{') depth++;
  else if (src[i] === '}') { depth--; if (depth === 0) break; }
}
eval(src.slice(idx, i + 1));

const m1 = friendlyErrorMessage({ code: 'multiple_restaurants', message: 'Cart already contains items from R077.' });
if (m1.includes('R077') || !m1.includes('another restaurant')) throw new Error('Bad multiple_restaurants message: ' + m1);

const m2 = friendlyErrorMessage({ code: 'restaurant_closed', message: 'Spice Hub (R058) is currently closed.' });
if (m2.includes('R058')) throw new Error('Internal ID leaked: ' + m2);

console.log('CROSS_REST_ERROR_CLEAN_OK');
"""
    res = subprocess.run([node, "-e", harness, str(ROOT / "frontend/app.js")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout
    assert "CROSS_REST_ERROR_CLEAN_OK" in res.stdout

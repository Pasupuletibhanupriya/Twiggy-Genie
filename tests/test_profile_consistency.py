"""Regression tests for user profile consistency, isolation, and logout/login switching.

Verifies:
1. Authenticated profile endpoints return only the active user's profile data.
2. Two users have completely separate profiles and orders (Bearer auth blocks cross-user reads/writes with 403).
3. Profile updates (name, email, city, diet, allergens, budget, delivery_address) persist correctly and validate email.
4. Logout (POST /api/auth/logout) revokes the bearer token so stale tokens are rejected (401).
5. Existing SQLite databases migrate cleanly to add display_name and email columns.
6. Frontend Profile modal, Preferences panel, and logout/session-switch code never display hardcoded or stale data.
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from backend.commerce import CommerceService
from backend.config import Settings
from backend.db import init_db
from backend.llm.groq_client import GroqLLMClient
from backend.main import create_app
from backend.seed import seed_database

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = Path(r"C:\Users\pasup\Downloads\1797832421911-twiggy_genie_v1\twiggy_genie_v1")


def _build_client(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "profile_consistency.db"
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


def test_two_users_isolated_profiles_and_orders_with_bearer_auth(tmp_path: Path):
    client = _build_client(tmp_path)

    user_a = client.post(
        "/api/eval/token",
        json={
            "display_name": "Asha Rao",
            "email": "asha@example.com",
            "city": "Hyderabad",
            "diet": "veg",
            "allergens": ["peanut"],
            "budget": 450,
            "delivery_address": "12 Jubilee Road",
        },
    ).json()
    user_b = client.post(
        "/api/eval/token",
        json={
            "display_name": "Vikram Nair",
            "email": "vikram@example.com",
            "city": "Pune",
            "diet": "nonveg",
            "allergens": ["dairy"],
            "budget": 900,
            "delivery_address": "88 Koregaon Park",
        },
    ).json()

    hdr_a = {"Authorization": f"Bearer {user_a['token']}"}
    hdr_b = {"Authorization": f"Bearer {user_b['token']}"}

    # Each user sees strictly their own profile via both /me and their own user_id
    prof_a = client.get("/sessions/me/profile", headers=hdr_a).json()
    assert prof_a["session_id"] == user_a["user_id"]
    assert prof_a["display_name"] == "Asha Rao"
    assert prof_a["email"] == "asha@example.com"
    assert prof_a["city"] == "Hyderabad"
    assert prof_a["diet"] == "veg"
    assert prof_a["allergens"] == ["peanut"]
    assert prof_a["budget"] == 450
    assert prof_a["delivery_address"] == "12 Jubilee Road"

    prof_b = client.get("/sessions/me/profile", headers=hdr_b).json()
    assert prof_b["session_id"] == user_b["user_id"]
    assert prof_b["display_name"] == "Vikram Nair"
    assert prof_b["email"] == "vikram@example.com"
    assert prof_b["city"] == "Pune"
    assert prof_b["diet"] == "nonveg"
    assert prof_b["allergens"] == ["dairy"]
    assert prof_b["budget"] == 900
    assert prof_b["delivery_address"] == "88 Koregaon Park"

    # Cross-user profile read/write and orders access MUST be rejected with 403
    assert client.get(f"/sessions/{user_a['user_id']}/profile", headers=hdr_b).status_code == 403
    assert client.put(f"/sessions/{user_a['user_id']}/profile", headers=hdr_b, json={"city": "Mumbai"}).status_code == 403
    assert client.get(f"/sessions/{user_a['user_id']}/orders", headers=hdr_b).status_code == 403

    # User A updates their profile -> persists and does NOT affect User B
    upd = client.put(
        f"/sessions/{user_a['user_id']}/profile",
        headers=hdr_a,
        json={"display_name": "Asha K. Rao", "budget": 600, "diet": "jain"},
    )
    assert upd.status_code == 200
    refreshed_a = client.get(f"/sessions/{user_a['user_id']}/profile", headers=hdr_a).json()
    assert refreshed_a["display_name"] == "Asha K. Rao"
    assert refreshed_a["email"] == "asha@example.com"  # preserved when omitted
    assert refreshed_a["budget"] == 600
    assert refreshed_a["diet"] == "jain"
    assert client.get("/sessions/me/profile", headers=hdr_b).json()["display_name"] == "Vikram Nair"

    # Invalid email rejected cleanly
    bad_email = client.put(
        f"/sessions/{user_a['user_id']}/profile",
        headers=hdr_a,
        json={"email": "not-an-email"},
    )
    assert bad_email.status_code == 400
    assert bad_email.json()["detail"]["code"] == "invalid_email"

    # Place an order for User A -> appears only in User A's order list, NOT User B's
    rests = client.get("/restaurants", params={"city": "Hyderabad", "only_open": "true", "limit": 10}).json()
    dish = None
    for rest in rests:
        dishes = client.get(
            f"/restaurants/{rest['id']}/menu",
            params={"diet": "jain", "exclude_allergens": "peanut", "limit": 5},
        ).json()["dishes"]
        if dishes:
            dish = dishes[0]
            break
    assert dish is not None
    assert client.post("/cart/add", json={"session_id": user_a["user_id"], "dish_id": dish["id"], "quantity": 1}).status_code == 200
    prep = client.post("/orders/prepare", json={"session_id": user_a["user_id"]}).json()
    placed = client.post(
        "/orders/confirm",
        json={
            "session_id": user_a["user_id"],
            "confirmation_token": prep["confirmation_id"],
            "user_confirmed": True,
            "high_value_reconfirmed": bool(prep["requires_high_value_reconfirm"]),
        },
    ).json()
    assert placed["status"] == "PLACED"

    orders_a = client.get("/sessions/me/orders", headers=hdr_a).json()
    orders_b = client.get("/sessions/me/orders", headers=hdr_b).json()
    assert [o["order_id"] for o in orders_a] == [placed["order_id"]]
    assert orders_b == []

    # Logout revokes User A's token; User B remains unaffected
    assert client.post("/api/auth/logout", headers=hdr_a).status_code == 200
    assert client.get("/sessions/me/profile", headers=hdr_a).status_code == 401
    assert client.get("/sessions/me/profile", headers=hdr_b).json()["display_name"] == "Vikram Nair"


def test_legacy_sessions_table_migrates_display_name_and_email(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                city TEXT,
                diet TEXT,
                allergens_json TEXT NOT NULL DEFAULT '[]',
                budget INTEGER,
                delivery_address TEXT,
                user_lat REAL,
                user_lng REAL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO sessions (session_id, city, diet, allergens_json, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("old-sess", "Hyderabad", "veg", "[]", "2026-01-01T00:00:00+00:00"),
        )
        conn.commit()

    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
    assert "display_name" in cols
    assert "email" in cols


def test_frontend_profile_sync_logout_and_no_stale_defaults():
    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")

    # Profile modal contains real optional identity header & inputs (no hardcoded names/emails)
    assert 'id="profileIdentitySummary"' in html
    assert 'id="profInputName"' in html
    assert 'id="profInputEmail"' in html
    assert 'id="profNameRow"' in html
    assert 'id="profEmailRow"' in html
    assert "@example.com" not in html and "@example.com" not in js
    assert "Asha Rao" not in html and "Asha Rao" not in js

    # Diet dropdown includes empty "All cuisines" option matching backend diet=null
    assert '<option value="">All cuisines</option>' in html
    assert 'p.diet === "egg" ? "eggetarian" : p.diet || ""' in js
    assert 'p.diet || "veg"' not in js

    # Profile modal fetches fresh profile from backend before rendering form
    assert "const fresh = await loadProfile();" in js
    assert "populateProfileForm(fresh);" in js

    # City dropdown never preserves stale previous DOM value across sessions
    assert "const currentVal = profSelect.value ||" not in js

    # Orders localStorage key is scoped per session ID
    assert "ordersStorageKey" in js
    assert "localStorage.removeItem(TOKEN_KEY)" in js
    assert "localStorage.removeItem(ordersStorageKey(oldSessionId))" in js
    assert 'fetch("/api/auth/logout"' in js
    assert "clearUserState();" in js

    # JS syntax validation
    node = shutil.which("node")
    assert node is not None
    res = subprocess.run([node, "--check", str(ROOT / "frontend/app.js")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_simplified_profile_ui_keeps_hidden_allergen_and_budget_enforcement(tmp_path: Path):
    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")

    # Removed from Profile modal and Your Preferences panel
    for removed in (
        "Allergens to Exclude",
        'id="allergenCheckboxes"',
        "Budget Limit",
        'id="profInputBudget"',
        'id="profAllergens"',
        'id="profBudgetRow"',
        'id="profBudget"',
    ):
        assert removed not in html, f"Removed UI element still present in index.html: {removed!r}"
        assert removed not in js, f"Removed UI element still referenced in app.js: {removed!r}"

    # Kept fields in Profile modal
    for kept in ('id="profInputName"', 'id="profInputEmail"', 'id="profInputCity"', 'id="profInputDiet"', 'id="profInputAddress"'):
        assert kept in html, f"Required profile field missing: {kept}"

    # Frontend menu fetch still sends hidden allergen exclusions
    assert 'params.set("exclude_allergens", state.profile.allergens.join(","))' in js

    # handleSaveProfile payload must omit allergens & budget so server preserves them
    idx = js.index("async function handleSaveProfile(")
    end = js.index("const saved = await api(", idx)
    save_snippet = js[idx:end]
    assert "allergens," not in save_snippet and "allergens:" not in save_snippet
    assert "budget:" not in save_snippet

    # Backend verification: editing only visible fields preserves hidden allergens & budget
    client = _build_client(tmp_path)
    user = client.post(
        "/api/eval/token",
        json={"city": "Hyderabad", "diet": "veg", "allergens": ["peanut"], "budget": 350},
    ).json()
    hdr = {"Authorization": f"Bearer {user['token']}"}

    # Simulated simplified Profile modal save (no allergens, no budget)
    upd = client.put(
        f"/sessions/{user['user_id']}/profile",
        headers=hdr,
        json={
            "display_name": "Kiran Patel",
            "email": "kiran@example.com",
            "city": "Hyderabad",
            "diet": "veg",
            "delivery_address": "22 Lake View",
        },
    )
    assert upd.status_code == 200
    saved = upd.json()
    assert saved["display_name"] == "Kiran Patel"
    assert saved["email"] == "kiran@example.com"
    assert saved["allergens"] == ["peanut"]
    assert saved["budget"] == 350

    # Find an open restaurant with at least one peanut dish (veg)
    rests = client.get("/restaurants", params={"city": "Hyderabad", "only_open": "true", "limit": 20}).json()
    peanut_dish = None
    target_rest = None
    for rest in rests:
        raw_menu = client.get(f"/restaurants/{rest['id']}/menu", params={"diet": "veg", "limit": 25}).json()["dishes"]
        match = next((d for d in raw_menu if "peanut" in d.get("allergens", [])), None)
        if match:
            peanut_dish = match
            target_rest = rest
            break
    assert peanut_dish is not None and target_rest is not None

    # Filtered menu excludes peanut dish
    filtered_menu = client.get(
        f"/restaurants/{target_rest['id']}/menu",
        params={"diet": "veg", "exclude_allergens": ",".join(saved["allergens"]), "limit": 25},
    ).json()["dishes"]
    assert all(d["id"] != peanut_dish["id"] for d in filtered_menu)
    assert all("peanut" not in d.get("allergens", []) for d in filtered_menu)

    # Adding peanut dish directly is still hard-blocked by backend
    blocked = client.post("/cart/add", json={"session_id": user["user_id"], "dish_id": peanut_dish["id"], "quantity": 1})
    assert blocked.status_code == 400
    assert blocked.json()["detail"]["code"] == "allergen_conflict"

    # Hidden budget limit still flags exceeds_budget when cart subtotal exceeds 350
    safe_dish = filtered_menu[0]
    qty = max(1, (351 // safe_dish["price"]) + 1)
    cart_resp = client.post("/cart/add", json={"session_id": user["user_id"], "dish_id": safe_dish["id"], "quantity": qty})
    assert cart_resp.status_code == 200
    assert cart_resp.json()["exceeds_budget"] is True
    assert cart_resp.json()["budget_inr"] == 350

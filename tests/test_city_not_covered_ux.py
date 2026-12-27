"""Backend and frontend tests for the dynamic 'City not covered' experience."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.commerce import CommerceService
from backend.config import Settings
from backend.llm.groq_client import GroqLLMClient
from backend.main import create_app
from backend.seed import seed_database

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = Path(r"C:\Users\pasup\Downloads\1797832421911-twiggy_genie_v1\twiggy_genie_v1")


def _make_city_app(tmp_path: Path, requested_city: str):
    db_path = tmp_path / "uncovered.db"
    seed_database(dataset_dir=DATASET_DIR, db_path=db_path)
    settings = Settings(
        groq_api_key="gsk_test_only",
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

    step = {"n": 0}

    def _fake_create(**_kwargs):
        step["n"] += 1
        if step["n"] == 1:
            tc = SimpleNamespace(
                id="tc_search",
                function=SimpleNamespace(name="search_restaurants", arguments=json.dumps({"city": requested_city})),
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=f"Sorry! {requested_city} is not available yet.",
                        tool_calls=[],
                    )
                )
            ]
        )

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))
    llm = GroqLLMClient(settings=settings, client=fake_sdk)
    return create_app(commerce=commerce, llm_client=llm), commerce


@pytest.mark.parametrize("unsupported_city", ["Kakinada", "Warangal", "Jaipur", "Mysuru"])
def test_chat_returns_dynamic_city_not_covered_payload_for_any_city(tmp_path: Path, unsupported_city: str):
    app, commerce = _make_city_app(tmp_path / unsupported_city, unsupported_city)
    with TestClient(app) as client:
        real_cities = client.get("/cities").json()["cities"]
        tok = client.post(
            "/api/eval/token",
            json={"city": unsupported_city, "diet": "jain", "allergens": ["peanuts"], "budget": 400},
        ).json()

        resp = client.post(
            "/chat",
            headers={"Authorization": f"Bearer {tok['token']}"},
            json={"session_id": "ignored", "message": f"Find restaurants in {unsupported_city}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        cnc = body["city_not_covered"]
        assert cnc is not None
        assert cnc["city_covered"] is False
        assert cnc["badge"] == "City not covered"
        assert cnc["requested_city"] == unsupported_city
        assert cnc["title"] == f"Sorry! {unsupported_city} is not available yet."
        assert cnc["message"] == f"Currently, we don't have restaurants listed in {unsupported_city}."
        assert cnc["prompt"] == "Would you like to explore restaurants in another city?"
        assert cnc["available_cities"] == real_cities
        assert len(cnc["available_cities_detail"]) == len(real_cities)

        # Saved profile and filters MUST NOT be modified or auto-switched
        saved = commerce.ensure_session(tok["user_id"])
        assert saved["city"] == unsupported_city
        assert saved["diet"] == "jain"
        assert saved["allergens"] == ["peanut"]
        assert saved["budget"] == 400

        # Direct REST endpoint confirms genuine 0 matches (no invented restaurants)
        assert client.get("/restaurants", params={"city": unsupported_city}).json() == []


def test_supported_city_returns_no_city_not_covered_banner(tmp_path: Path):
    app, _ = _make_city_app(tmp_path / "supported", "Hyderabad")
    with TestClient(app) as client:
        tok = client.post("/api/eval/token", json={"city": "Hyderabad", "diet": "veg", "allergens": []}).json()
        resp = client.post(
            "/chat",
            headers={"Authorization": f"Bearer {tok['token']}"},
            json={"session_id": "ignored", "message": "Show open restaurants in Hyderabad"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["city_not_covered"] is None
        assert len(body["recommendations"]["restaurants"]) > 0
        assert all(r["city"] == "Hyderabad" for r in body["recommendations"]["restaurants"])


def test_frontend_city_controls_are_dynamic_and_have_consent_flow():
    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")

    # Zero hardcoded city <option> entries inside filterCity or profInputCity
    prof_select = re.search(r'<select id="profInputCity"[^>]*>(.*?)</select>', html, re.S)
    assert prof_select is not None
    assert "Bengaluru" not in prof_select.group(1)
    assert "Hyderabad" not in prof_select.group(1)
    assert "Kakinada" not in prof_select.group(1)

    # Explore filterCity uses a dynamic datalist instead of hardcoded <select> options
    assert 'id="filterCity"' in html
    assert 'list="availableCitiesList"' in html
    assert 'id="availableCitiesList"' in html

    # JS loads available cities dynamically from /cities and renders exact required copy & consent UI
    assert 'api("/cities")' in js
    assert "City not covered" in js
    assert "Sorry! ${escapeHtml(safeCity)} is not available yet." in js
    assert "Currently, we don't have restaurants listed in ${escapeHtml(safeCity)}." in js
    assert "Would you like to explore restaurants in another city?" in js
    assert "data-consent-yes" in js
    assert "data-consent-no" in js
    assert "no other city search was performed" in js.lower()
    assert "Kakinada" not in js

    # Ensure every static getElementById in app.js resolves cleanly in index.html or dynamic JS templates
    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    js_ids = set(re.findall(r'\bid="([^"]+)"', js)) | set(re.findall(r'\.id\s*=\s*"([^"]+)"', js))
    refs = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    assert not (refs - (html_ids | js_ids))

    # JS syntax check if node is available
    node = shutil.which("node")
    if node:
        res = subprocess.run([node, "--check", str(ROOT / "frontend/app.js")], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr

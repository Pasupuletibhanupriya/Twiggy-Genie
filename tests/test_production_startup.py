"""Production dataset, startup seeding, and profile-city persistence regressions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.commerce import CommerceService
from backend.config import Settings, get_settings
from backend.llm.groq_client import GroqLLMClient
from backend.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACKAGED_DATASET = PROJECT_ROOT / "data" / "dataset"
EXPECTED_CITIES = ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"]


def _settings(db_path: Path) -> Settings:
    return Settings(
        groq_api_key="",
        groq_model="llama-3.3-70b-versatile",
        groq_temperature=0.2,
        groq_max_tokens=256,
        groq_timeout_seconds=5.0,
        dataset_dir=PACKAGED_DATASET,
        database_path=db_path,
        avg_delivery_speed_kmph=22.0,
        eta_buffer_minutes=5,
    )


def test_render_settings_use_packaged_dataset_and_persistent_disk(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("DATASET_DIR", r"C:\Users\developer\Downloads\twiggy-data")
    monkeypatch.delenv("DATABASE_PATH", raising=False)
    monkeypatch.delenv("RENDER_DISK_PATH", raising=False)

    settings = get_settings()

    assert settings.dataset_dir == PACKAGED_DATASET
    assert settings.database_path.as_posix().endswith("/var/data/twiggy_genie.db")
    assert (settings.dataset_dir / "restaurants.json").is_file()
    assert (settings.dataset_dir / "dishes.json").is_file()


def test_startup_seeds_packaged_dataset_and_cities_are_real(tmp_path: Path, caplog):
    settings = _settings(tmp_path / "production.db")
    commerce = CommerceService(settings=settings)
    app = create_app(commerce=commerce)
    caplog.set_level(logging.INFO, logger="twiggy_genie")

    with TestClient(app) as client:
        cities_response = client.get("/cities")
        assert cities_response.status_code == 200
        assert cities_response.json()["cities"] == EXPECTED_CITIES
        assert sum(city["total_restaurants"] for city in cities_response.json()["details"]) == 120

        restaurants_response = client.get(
            "/restaurants", params={"city": "Hyderabad", "only_open": "false"}
        )
        assert restaurants_response.status_code == 200
        restaurants = restaurants_response.json()
        assert len(restaurants) == 20
        assert all(restaurant["city"] == "Hyderabad" for restaurant in restaurants)

    assert f"dataset_loading path={PACKAGED_DATASET}" in caplog.text
    assert "restaurants_file_exists=True dishes_file_exists=True" in caplog.text
    assert "source_restaurant_records=120 source_dish_records=3000" in caplog.text
    assert "restaurant_count=120 dish_count=3000" in caplog.text
    assert all(city in caplog.text for city in EXPECTED_CITIES)

    restarted_commerce = CommerceService(settings=settings)
    restarted_app = create_app(commerce=restarted_commerce)
    with TestClient(restarted_app) as client:
        cities_response = client.get("/cities")
        assert cities_response.json()["cities"] == EXPECTED_CITIES
        assert sum(city["total_restaurants"] for city in cities_response.json()["details"]) == 120


def test_startup_fails_clearly_when_dataset_files_are_missing(tmp_path: Path):
    settings = _settings(tmp_path / "missing.db")
    settings = Settings(
        **{
            **settings.__dict__,
            "dataset_dir": tmp_path / "missing-dataset",
        }
    )
    app = create_app(commerce=CommerceService(settings=settings))

    with pytest.raises(FileNotFoundError, match="restaurants.json, dishes.json"):
        with TestClient(app):
            pass


def test_saved_profile_city_survives_restart_and_drives_chat_search(tmp_path: Path):
    settings = _settings(tmp_path / "profiles.db")
    commerce = CommerceService(settings=settings)
    first_app = create_app(commerce=commerce)

    with TestClient(first_app) as client:
        token_data = client.post("/api/eval/token", json={"diet": "veg", "allergens": []}).json()
        headers = {"Authorization": f"Bearer {token_data['token']}"}
        update = client.put(
            f"/sessions/{token_data['user_id']}/profile",
            headers=headers,
            json={"city": "Hyderabad"},
        )
        assert update.status_code == 200
        assert update.json()["city"] == "Hyderabad"

    class _SearchWithoutCityGroq:
        def __init__(self):
            self.calls = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                tool_call = SimpleNamespace(
                    id="search-profile-city",
                    function=SimpleNamespace(
                        name="search_restaurants", arguments=json.dumps({"city": None})
                    ),
                )
                message = SimpleNamespace(content="", tool_calls=[tool_call])
            else:
                message = SimpleNamespace(content="Here are restaurants in your saved city.", tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    fake_groq = _SearchWithoutCityGroq()
    restarted_commerce = CommerceService(settings=settings)
    llm = GroqLLMClient(settings=settings, client=fake_groq)
    restarted_app = create_app(commerce=restarted_commerce, llm_client=llm)

    with TestClient(restarted_app) as client:
        headers = {"Authorization": f"Bearer {token_data['token']}"}
        profile = client.get(
            f"/sessions/{token_data['user_id']}/profile", headers=headers
        )
        assert profile.status_code == 200
        assert profile.json()["city"] == "Hyderabad"

        chat = client.post(
            "/chat",
            headers=headers,
            json={"session_id": "ignored", "message": "Show me restaurants"},
        )
        assert chat.status_code == 200
        body = chat.json()
        assert body["profile"]["city"] == "Hyderabad"
        assert body["recommendations"]["restaurants"]
        assert all(
            restaurant["city"] == "Hyderabad"
            for restaurant in body["recommendations"]["restaurants"]
        )
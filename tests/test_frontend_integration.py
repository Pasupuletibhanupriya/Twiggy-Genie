"""Frontend serving & integration checks against the real backend and dataset."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.commerce import CommerceService
from backend.config import Settings
from backend.llm.groq_client import GroqLLMClient
from backend.main import create_app
from backend.seed import seed_database

DATASET_DIR = Path(r"C:\Users\pasup\Downloads\1797832421911-twiggy_genie_v1\twiggy_genie_v1")
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class _RecFakeGroqClient:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **_kwargs):
        self.calls += 1
        if self.calls == 1:
            tc = SimpleNamespace(
                id="call_rec_1",
                function=SimpleNamespace(
                    name="get_menu",
                    arguments=json.dumps({"restaurant_id": "R001", "diet": "veg"}),
                ),
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Here are real veg dishes from Chaat Hub 1 (R001).",
                        tool_calls=[],
                    )
                )
            ]
        )


def test_frontend_static_assets_serve_and_contain_no_secrets(tmp_path: Path):
    db_path = tmp_path / "fe.db"
    seed_database(dataset_dir=DATASET_DIR, db_path=db_path)
    secret = "gsk_super_secret_should_never_appear"
    settings = Settings(
        groq_api_key=secret,
        groq_model="llama-3.3-70b-versatile",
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
    commerce = CommerceService(settings=settings, db_path=db_path)
    llm = GroqLLMClient(settings=settings, client=_RecFakeGroqClient())
    app = create_app(commerce=commerce, llm_client=llm)

    with TestClient(app) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert "Twiggy Genie" in index.text
        assert secret not in index.text

        css = client.get("/static/styles.css")
        assert css.status_code == 200
        assert "sidebar-right" in css.text

        js = client.get("/static/app.js")
        assert js.status_code == 200
        assert secret not in js.text
        assert "gsk_" not in js.text
        assert "api.groq.com" not in js.text

        # Chat returns grounded recommendations from real tool outputs
        chat = client.post("/chat", json={"session_id": "web-fe-test", "message": "Show veg dishes from R001"})
        assert chat.status_code == 200
        body = chat.json()
        assert body["recommendations"]["restaurants"][0]["id"] == "R001"
        assert len(body["recommendations"]["dishes"]) > 0
        assert secret not in chat.text

    # Also verify source JS file never embeds a key
    raw_js = (FRONTEND_DIR / "app.js").read_text(encoding="utf-8")
    assert "gsk_" not in raw_js
    assert "api.groq.com" not in raw_js

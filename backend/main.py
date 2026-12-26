"""Twiggy Genie FastAPI backend.

All Groq API calls stay strictly server-side. No endpoint ever returns GROQ_API_KEY.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.routing import Route

from backend.agent import TwiggyGenieAgent
from backend.commerce import CommerceError, CommerceService
from backend.config import get_settings
from backend.db import init_db
from backend.llm.groq_client import GroqLLMClient, GroqNotConfiguredError
from backend.mcp_server import EXPECTED_MCP_TOOL_NAMES, MCP_EIGHT_TOOL_SCHEMAS, build_mcp_server


class EvalTokenRequest(BaseModel):
    diet: str | None = None
    allergens: list[str] = Field(default_factory=list)
    city: str | None = None
    budget: int | None = Field(default=None, ge=0)
    delivery_address: str | None = None
    user_lat: float | None = None
    user_lng: float | None = None


class AdvanceOrderRequest(BaseModel):
    target_status: str | None = None
    note: str | None = None


class CancelOrderRequest(BaseModel):
    session_id: str
    reason: str | None = None


class ProfileUpdateRequest(BaseModel):
    city: str | None = None
    diet: str | None = None
    allergens: list[str] | None = None
    budget: int | None = None
    delivery_address: str | None = None
    user_lat: float | None = None
    user_lng: float | None = None


class CartAddRequest(BaseModel):
    session_id: str
    dish_id: str
    quantity: int = Field(default=1, ge=1, le=50)


class CartUpdateRequest(BaseModel):
    session_id: str
    dish_id: str
    quantity: int = Field(ge=0, le=50)


class PrepareOrderRequest(BaseModel):
    session_id: str
    delivery_address: str | None = None


class ConfirmOrderRequest(BaseModel):
    session_id: str
    confirmation_token: str
    user_confirmed: bool = False
    high_value_reconfirmed: bool = False


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=2000)


def create_app(
    *,
    commerce: CommerceService | None = None,
    llm_client: GroqLLMClient | None = None,
) -> FastAPI:
    settings = get_settings()
    svc = commerce or CommerceService(settings=settings)
    llm = llm_client or GroqLLMClient(settings=settings)
    agent = TwiggyGenieAgent(commerce=svc, llm_client=llm, settings=settings)
    mcp_server, mcp_session_manager, authenticated_mcp_asgi = build_mcp_server(svc)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        init_db(svc.db_path)
        async with mcp_session_manager.run():
            yield

    app = FastAPI(title="Twiggy Genie API", version="1.0.0", lifespan=lifespan)
    app.state.commerce = svc
    app.state.agent = agent
    app.state.mcp_server = mcp_server

    # Mount authenticated Streamable HTTP MCP server at exact path /mcp (no 307 redirect)
    app.router.routes.append(
        Route("/mcp", endpoint=authenticated_mcp_asgi, methods=["GET", "POST", "DELETE"])
    )

    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    if frontend_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_frontend() -> FileResponse:
            return FileResponse(str(frontend_dir / "index.html"))

    def _raise_http(exc: CommerceError) -> None:
        if exc.code == "unauthorized":
            status = 401
        elif exc.code in ("restaurant_not_found", "dish_not_found", "order_not_found", "cart_item_not_found"):
            status = 404
        else:
            status = 400
        raise HTTPException(
            status_code=status,
            detail={"code": exc.code, "message": str(exc), "details": exc.details},
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "llm": llm.status()}

    @app.get("/llm/status")
    def llm_status() -> dict[str, object]:
        """Safe status metadata only — NEVER exposes GROQ_API_KEY."""
        return llm.status()

    @app.get("/mcp/tools")
    def list_mcp_tools() -> dict[str, Any]:
        return {"tools": list(EXPECTED_MCP_TOOL_NAMES), "count": len(EXPECTED_MCP_TOOL_NAMES)}

    @app.get("/agent/tools")
    def list_agent_tools() -> dict[str, Any]:
        return {"tools": MCP_EIGHT_TOOL_SCHEMAS, "count": len(MCP_EIGHT_TOOL_SCHEMAS)}

    # --- Evaluation Token API ---
    @app.post("/api/eval/token")
    def create_eval_token(body: EvalTokenRequest) -> dict[str, Any]:
        """Create a fresh isolated user and return a bearer token valid for /mcp."""
        try:
            return svc.create_eval_user_and_token(
                diet=body.diet,
                allergens=body.allergens,
                city=body.city,
                budget=body.budget,
                delivery_address=body.delivery_address,
                user_lat=body.user_lat,
                user_lng=body.user_lng,
            )
        except CommerceError as exc:
            _raise_http(exc)

    # --- Restaurants & Menus ---
    @app.get("/cities")
    def list_cities() -> dict[str, Any]:
        cities = svc.get_available_cities()
        return {"cities": [c["city"] for c in cities], "details": cities}

    @app.get("/restaurants")
    def list_restaurants(
        city: str | None = None,
        cuisine: str | None = None,
        q: str | None = None,
        only_open: bool = True,
        min_rating: float | None = None,
        max_price_band: int | None = Query(default=None, ge=1, le=4),
        limit: int = Query(default=20, ge=1, le=50),
    ) -> list[dict[str, Any]]:
        return svc.search_restaurants(
            city=city,
            cuisine=cuisine,
            query=q,
            only_open=only_open,
            min_rating=min_rating,
            max_price_band=max_price_band,
            limit=limit,
        )

    @app.get("/restaurants/{restaurant_id}")
    def get_restaurant(restaurant_id: str) -> dict[str, Any]:
        try:
            return svc.get_restaurant(restaurant_id)
        except CommerceError as exc:
            _raise_http(exc)

    @app.get("/restaurants/{restaurant_id}/menu")
    def get_menu(
        restaurant_id: str,
        diet: str | None = None,
        exclude_allergens: str | None = Query(default=None, description="Comma-separated allergen list"),
        max_price: int | None = None,
        min_spice: int | None = Query(default=None, ge=0, le=5),
        max_spice: int | None = Query(default=None, ge=0, le=5),
        max_prep_minutes: int | None = None,
        q: str | None = None,
        limit: int = Query(default=25, ge=1, le=50),
    ) -> dict[str, Any]:
        allergens = [a.strip() for a in exclude_allergens.split(",")] if exclude_allergens else None
        try:
            return svc.get_menu(
                restaurant_id,
                diet=diet,
                exclude_allergens=allergens,
                max_price=max_price,
                min_spice=min_spice,
                max_spice=max_spice,
                max_prep_minutes=max_prep_minutes,
                query=q,
                limit=limit,
            )
        except CommerceError as exc:
            _raise_http(exc)

    @app.get("/restaurants/{restaurant_id}/eta")
    def get_eta(
        restaurant_id: str,
        user_lat: float,
        user_lng: float,
        prep_minutes: int | None = Query(default=None, ge=0),
    ) -> dict[str, Any]:
        try:
            return svc.estimate_eta(restaurant_id, user_lat, user_lng, prep_minutes=prep_minutes)
        except CommerceError as exc:
            _raise_http(exc)

    # --- Sessions & Profiles ---
    @app.get("/sessions/{session_id}/profile")
    def get_profile(session_id: str) -> dict[str, Any]:
        return svc.ensure_session(session_id)

    @app.put("/sessions/{session_id}/profile")
    def update_profile(session_id: str, body: ProfileUpdateRequest) -> dict[str, Any]:
        try:
            return svc.update_profile(
                session_id,
                city=body.city,
                diet=body.diet,
                allergens=body.allergens,
                budget=body.budget,
                delivery_address=body.delivery_address,
                user_lat=body.user_lat,
                user_lng=body.user_lng,
            )
        except CommerceError as exc:
            _raise_http(exc)

    # --- Cart ---
    @app.get("/sessions/{session_id}/cart")
    def get_cart(session_id: str) -> dict[str, Any]:
        return svc.get_cart(session_id)

    @app.post("/cart/add")
    def add_to_cart(body: CartAddRequest) -> dict[str, Any]:
        try:
            return svc.add_to_cart(body.session_id, body.dish_id, body.quantity)
        except CommerceError as exc:
            _raise_http(exc)

    @app.post("/cart/update")
    def update_cart(body: CartUpdateRequest) -> dict[str, Any]:
        try:
            return svc.update_cart_item(body.session_id, body.dish_id, body.quantity)
        except CommerceError as exc:
            _raise_http(exc)

    @app.delete("/sessions/{session_id}/cart")
    def clear_cart(session_id: str) -> dict[str, Any]:
        return svc.clear_cart(session_id)

    # --- Orders (Mandatory Explicit Confirmation Flow) ---
    @app.post("/orders/prepare")
    def prepare_order(body: PrepareOrderRequest) -> dict[str, Any]:
        try:
            return svc.prepare_order(body.session_id, delivery_address=body.delivery_address)
        except CommerceError as exc:
            _raise_http(exc)

    @app.post("/orders/confirm")
    def confirm_order(body: ConfirmOrderRequest) -> dict[str, Any]:
        try:
            return svc.confirm_order(
                body.session_id,
                body.confirmation_token,
                user_confirmed=body.user_confirmed,
                high_value_reconfirmed=body.high_value_reconfirmed,
            )
        except CommerceError as exc:
            _raise_http(exc)

    @app.get("/orders/{order_id}")
    def get_order(order_id: str, session_id: str | None = None) -> dict[str, Any]:
        try:
            return svc.get_order(order_id, session_id=session_id)
        except CommerceError as exc:
            _raise_http(exc)

    @app.post("/orders/{order_id}/advance")
    def advance_order(order_id: str, body: AdvanceOrderRequest) -> dict[str, Any]:
        try:
            return svc.advance_order_status(
                order_id,
                target_status=body.target_status,
                note=body.note,
            )
        except CommerceError as exc:
            _raise_http(exc)

    @app.post("/orders/{order_id}/cancel")
    def cancel_order(order_id: str, body: CancelOrderRequest) -> dict[str, Any]:
        try:
            return svc.cancel_order(body.session_id, order_id, reason=body.reason)
        except CommerceError as exc:
            _raise_http(exc)

    # --- Multi-turn Groq Agent Chat ---
    @app.post("/chat")
    def chat(
        body: ChatRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        resolved_session_id = body.session_id
        if authorization:
            parts = authorization.split(None, 1)
            if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
                raise HTTPException(
                    status_code=401,
                    detail={"code": "unauthorized", "message": "Malformed Authorization: Bearer <token> header."},
                )
            try:
                resolved_session_id = svc.authenticate_bearer_token(parts[1].strip())
            except CommerceError as exc:
                _raise_http(exc)

        try:
            return agent.run_turn(resolved_session_id, body.message)
        except GroqNotConfiguredError as exc:
            raise HTTPException(
                status_code=503,
                detail={"code": "groq_not_configured", "message": str(exc)},
            )
        except Exception as exc:
            # Never echo secrets or raw auth headers back to clients
            msg = llm.sanitize_output(str(exc))
            raise HTTPException(
                status_code=502,
                detail={"code": "llm_error", "message": f"Groq backend error: {msg}"},
            )

    return app


app = create_app()

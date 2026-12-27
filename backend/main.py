"""Twiggy Genie FastAPI backend.

All Groq API calls stay strictly server-side. No endpoint ever returns GROQ_API_KEY.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import math
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from groq import (
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import BaseModel, Field
from starlette.routing import Route

from backend.agent import TwiggyGenieAgent
from backend.commerce import _UNSET, CommerceError, CommerceService
from backend.config import get_settings
from backend.llm.groq_client import GroqLLMClient, GroqNotConfiguredError, GroqRateLimitError
from backend.mcp_server import EXPECTED_MCP_TOOL_NAMES, MCP_EIGHT_TOOL_SCHEMAS, build_mcp_server
from backend.seed import seed_database

logger = logging.getLogger("twiggy_genie")


class EvalTokenRequest(BaseModel):
    display_name: str | None = None
    email: str | None = None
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
    display_name: str | None = None
    email: str | None = None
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
    settings = commerce.settings if commerce is not None else get_settings()
    svc = commerce or CommerceService(settings=settings)
    llm = llm_client or GroqLLMClient(settings=settings)
    agent = TwiggyGenieAgent(commerce=svc, llm_client=llm, settings=settings)
    mcp_server, mcp_session_manager, authenticated_mcp_asgi = build_mcp_server(svc)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        seed_database(dataset_dir=settings.dataset_dir, db_path=svc.db_path)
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

    def _resolve_authorized_session(self_session_id: str, authorization: str | None) -> str:
        """If a Bearer token is provided, verify it and enforce ownership of session_id."""
        if not authorization:
            return self_session_id
        parts = authorization.split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            raise HTTPException(
                status_code=401,
                detail={"code": "unauthorized", "message": "Malformed Authorization: Bearer <token> header."},
            )
        try:
            token_session_id = svc.authenticate_bearer_token(parts[1].strip())
        except CommerceError as exc:
            _raise_http(exc)
        if self_session_id != "me" and self_session_id != token_session_id:
            raise HTTPException(
                status_code=403,
                detail={"code": "forbidden", "message": "Cannot access another user's profile or orders."},
            )
        return token_session_id

    # --- Evaluation Token API ---
    @app.post("/api/eval/token")
    def create_eval_token(body: EvalTokenRequest) -> dict[str, Any]:
        """Create a fresh isolated user and return a bearer token valid for /mcp."""
        try:
            return svc.create_eval_user_and_token(
                display_name=body.display_name,
                email=body.email,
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

    @app.post("/api/auth/logout")
    def logout(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        """Revoke the active bearer token (if supplied) on logout."""
        if authorization:
            parts = authorization.split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                svc.revoke_bearer_token(parts[1].strip())
        return {"status": "logged_out"}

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
    def get_profile(
        session_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        resolved = _resolve_authorized_session(session_id, authorization)
        return svc.ensure_session(resolved)

    @app.put("/sessions/{session_id}/profile")
    def update_profile(
        session_id: str,
        body: ProfileUpdateRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        resolved = _resolve_authorized_session(session_id, authorization)
        fields_set = body.model_fields_set
        try:
            return svc.update_profile(
                resolved,
                display_name=body.display_name if "display_name" in fields_set else _UNSET,
                email=body.email if "email" in fields_set else _UNSET,
                city=body.city if "city" in fields_set else _UNSET,
                diet=body.diet if "diet" in fields_set else _UNSET,
                allergens=body.allergens if "allergens" in fields_set else _UNSET,
                budget=body.budget if "budget" in fields_set else _UNSET,
                delivery_address=body.delivery_address if "delivery_address" in fields_set else _UNSET,
                user_lat=body.user_lat if "user_lat" in fields_set else _UNSET,
                user_lng=body.user_lng if "user_lng" in fields_set else _UNSET,
            )
        except CommerceError as exc:
            _raise_http(exc)

    @app.get("/sessions/{session_id}/orders")
    def list_session_orders(
        session_id: str,
        authorization: str | None = Header(default=None),
    ) -> list[dict[str, Any]]:
        resolved = _resolve_authorized_session(session_id, authorization)
        return svc.list_orders_for_session(resolved)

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

    @app.post("/cart/replace")
    def replace_cart(body: CartAddRequest) -> dict[str, Any]:
        try:
            return svc.replace_cart_with_item(body.session_id, body.dish_id, body.quantity)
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
            result = agent.run_turn(resolved_session_id, body.message)
            if result.get("tool_calls"):
                logger.info(
                    "chat_tool_trace session=%s tools=%s",
                    resolved_session_id,
                    [(t["tool"], t["ok"], t.get("error_code")) for t in result["tool_calls"]],
                )
            return result
        except GroqNotConfiguredError as exc:
            logger.warning("chat_groq_not_configured session=%s", resolved_session_id)
            raise HTTPException(
                status_code=503,
                detail={"code": "groq_not_configured", "message": str(exc)},
            )
        except (GroqRateLimitError, RateLimitError) as exc:
            headers: dict[str, str] = {}
            retry_after_seconds = getattr(exc, "retry_after_seconds", None)
            if retry_after_seconds is None:
                resp = getattr(exc, "response", None)
                if resp is not None:
                    raw_retry_after = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
                    try:
                        retry_after_seconds = max(0, math.ceil(float(raw_retry_after)))
                    except (TypeError, ValueError):
                        retry_after_seconds = None
            if retry_after_seconds is not None:
                headers["Retry-After"] = str(retry_after_seconds)
            quota_exhausted = bool(getattr(exc, "quota_exhausted", False))
            logger.warning(
                "chat_groq_rate_limit session=%s retry_after_seconds=%s quota_exhausted=%s",
                resolved_session_id,
                retry_after_seconds,
                quota_exhausted,
            )
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "rate_limit_exceeded",
                    "message": "The chat assistant is temporarily rate-limited. Please wait before trying again.",
                    "retry_after_seconds": retry_after_seconds,
                    "quota_exhausted": quota_exhausted,
                },
                headers=headers or None,
            )
        except AuthenticationError:
            logger.error("chat_groq_auth_error session=%s", resolved_session_id)
            raise HTTPException(
                status_code=401,
                detail={"code": "llm_auth_error", "message": "Groq authentication failed. Verify GROQ_API_KEY in server configuration."},
            )
        except PermissionDeniedError:
            logger.error("chat_groq_permission_error session=%s", resolved_session_id)
            raise HTTPException(
                status_code=403,
                detail={"code": "llm_permission_error", "message": "Groq API key does not have permission for the requested model or resource."},
            )
        except APITimeoutError:
            logger.warning("chat_groq_timeout session=%s", resolved_session_id)
            raise HTTPException(
                status_code=504,
                detail={"code": "llm_timeout", "message": "Groq API request timed out. Please try again."},
            )
        except InternalServerError:
            logger.error("chat_groq_internal_error session=%s", resolved_session_id)
            raise HTTPException(
                status_code=502,
                detail={"code": "llm_upstream_error", "message": "Groq API encountered an internal server error. Please try again."},
            )
        except Exception as exc:
            # Never echo secrets or raw auth headers back to clients
            msg = llm.sanitize_output(str(exc))
            logger.exception("chat_groq_error session=%s detail=%s", resolved_session_id, msg)
            raise HTTPException(
                status_code=502,
                detail={"code": "llm_error", "message": f"Groq backend error: {msg}"},
            )

    return app


app = create_app()

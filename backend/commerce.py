"""Authoritative Twiggy Genie commerce service backed by SQLite.

All restaurant lookups, menus, ETAs, cart mutations, dietary/allergen guards,
budget checks, and two-step order confirmations are enforced here.
The LLM never accesses the database directly and cannot bypass these checks.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings
from backend.db import get_connection
from backend.safety import (
    check_allergen_conflicts,
    check_diet_compatibility,
    estimate_delivery_eta_minutes,
    normalize_allergens,
    normalize_diet,
    wrap_untrusted_description,
)

ORDER_LIFECYCLE = ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"]
CANCELLABLE_STATUSES = {"PLACED", "ACCEPTED"}
TERMINAL_STATUSES = {"DELIVERED", "CANCELLED"}
_UNSET: Any = object()


class CommerceError(ValueError):
    """Domain error returned cleanly to API callers and MCP tool responses."""

    def __init__(self, message: str, code: str = "commerce_error", details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_after(seconds: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class CommerceService:
    def __init__(self, settings: Settings | None = None, db_path: Path | None = None):
        self.settings = settings or get_settings()
        self.db_path = Path(db_path) if db_path is not None else self.settings.database_path

    # ------------------------------------------------------------------ #
    # Session & Profile
    # ------------------------------------------------------------------ #
    def ensure_session(self, session_id: str) -> dict[str, Any]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                now = _utc_now()
                conn.execute(
                    """
                    INSERT INTO sessions (session_id, allergens_json, updated_at)
                    VALUES (?, '[]', ?)
                    """,
                    (session_id, now),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
        return self._session_row_to_dict(row)

    def update_profile(
        self,
        session_id: str,
        *,
        display_name: Any = _UNSET,
        email: Any = _UNSET,
        city: Any = _UNSET,
        diet: Any = _UNSET,
        allergens: Any = _UNSET,
        budget: Any = _UNSET,
        delivery_address: Any = _UNSET,
        user_lat: Any = _UNSET,
        user_lng: Any = _UNSET,
    ) -> dict[str, Any]:
        current = self.ensure_session(session_id)

        if display_name is _UNSET:
            new_display_name = current["display_name"]
        elif display_name is None or (isinstance(display_name, str) and not display_name.strip()):
            new_display_name = None
        else:
            new_display_name = display_name.strip()[:120]

        if email is _UNSET:
            new_email = current["email"]
        elif email is None or (isinstance(email, str) and not email.strip()):
            new_email = None
        else:
            cleaned_email = email.strip()[:180]
            if "@" not in cleaned_email or "." not in cleaned_email.split("@")[-1]:
                raise CommerceError("Please enter a valid email address.", code="invalid_email")
            new_email = cleaned_email

        if city is _UNSET:
            new_city = current["city"]
        elif city is None or (isinstance(city, str) and not city.strip()):
            new_city = None
        else:
            new_city = city.strip()

        if diet is _UNSET:
            new_diet = current["diet"]
        elif diet is None:
            new_diet = None
        else:
            norm_diet = normalize_diet(diet)
            if norm_diet is not None and norm_diet not in ("veg", "egg", "nonveg", "jain"):
                raise CommerceError(
                    f"Invalid diet '{diet}'. Allowed: veg, jain, eggetarian (or egg), nonveg.",
                    code="invalid_diet",
                )
            new_diet = norm_diet

        new_allergens = (
            current["allergens"]
            if allergens is _UNSET
            else normalize_allergens(allergens)
        )

        if budget is _UNSET:
            new_budget = current["budget"]
        elif budget is None:
            new_budget = None
        else:
            if int(budget) < 0:
                raise CommerceError("Budget must be non-negative.", code="invalid_budget")
            new_budget = int(budget)

        if delivery_address is _UNSET:
            new_address = current["delivery_address"]
        elif delivery_address is None or (isinstance(delivery_address, str) and not delivery_address.strip()):
            new_address = None
        else:
            new_address = delivery_address.strip()

        new_lat = current["user_lat"] if user_lat is _UNSET else user_lat
        new_lng = current["user_lng"] if user_lng is _UNSET else user_lng

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE sessions
                SET display_name = ?, email = ?, city = ?, diet = ?, allergens_json = ?, budget = ?,
                    delivery_address = ?, user_lat = ?, user_lng = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (
                    new_display_name,
                    new_email,
                    new_city,
                    new_diet,
                    json.dumps(new_allergens),
                    new_budget,
                    new_address,
                    new_lat,
                    new_lng,
                    _utc_now(),
                    session_id,
                ),
            )
            conn.commit()
        return self.ensure_session(session_id)

    def create_eval_user_and_token(
        self,
        *,
        display_name: str | None = None,
        email: str | None = None,
        diet: str | None = None,
        allergens: list[str] | None = None,
        city: str | None = None,
        budget: int | None = None,
        delivery_address: str | None = None,
        user_lat: float | None = None,
        user_lng: float | None = None,
    ) -> dict[str, Any]:
        """Create a fresh isolated user and issue a bearer token valid for /mcp."""
        user_id = f"U-{uuid.uuid4().hex[:12]}"
        profile = self.update_profile(
            user_id,
            display_name=display_name,
            email=email,
            city=city,
            diet=diet,
            allergens=allergens or [],
            budget=budget,
            delivery_address=delivery_address,
            user_lat=user_lat,
            user_lng=user_lng,
        )
        raw_token = secrets.token_urlsafe(32)
        now = _utc_now()
        expires_at = _utc_after(self.settings.auth_token_ttl_seconds)
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO auth_tokens (token_hash, session_id, created_at, expires_at, revoked)
                VALUES (?, ?, ?, ?, 0)
                """,
                (_hash_token(raw_token), user_id, now, expires_at),
            )
            conn.commit()
        return {
            "token": raw_token,
            "access_token": raw_token,
            "token_type": "bearer",
            "user_id": user_id,
            "expires_at": expires_at,
            "profile": profile,
        }

    def authenticate_bearer_token(self, raw_token: str) -> str:
        """Validate a bearer token and return its bound user/session ID."""
        if not raw_token or not raw_token.strip():
            raise CommerceError("Missing bearer token.", code="unauthorized")
        token_hash = _hash_token(raw_token.strip())
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT session_id, expires_at, revoked FROM auth_tokens WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
        if row is None or row["revoked"]:
            raise CommerceError("Invalid or revoked bearer token.", code="unauthorized")
        exp = _parse_iso(row["expires_at"])
        if exp is not None and datetime.now(timezone.utc) >= exp:
            raise CommerceError("Bearer token has expired.", code="unauthorized")
        return row["session_id"]

    def revoke_bearer_token(self, raw_token: str) -> None:
        """Revoke a bearer token on logout so it can no longer be reused."""
        if not raw_token or not raw_token.strip():
            return
        token_hash = _hash_token(raw_token.strip())
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE auth_tokens SET revoked = 1 WHERE token_hash = ?",
                (token_hash,),
            )
            conn.commit()

    def _session_row_to_dict(self, row: Any) -> dict[str, Any]:
        keys = set(row.keys())
        return {
            "session_id": row["session_id"],
            "display_name": row["display_name"] if "display_name" in keys else None,
            "email": row["email"] if "email" in keys else None,
            "city": row["city"],
            "diet": row["diet"],
            "allergens": json.loads(row["allergens_json"] or "[]"),
            "budget": row["budget"],
            "delivery_address": row["delivery_address"],
            "user_lat": row["user_lat"],
            "user_lng": row["user_lng"],
            "updated_at": row["updated_at"],
        }

    def list_orders_for_session(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent orders belonging strictly to the given session ID."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT order_id
                FROM orders
                WHERE session_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [self.get_order(r["order_id"], session_id=session_id) for r in rows]

    # ------------------------------------------------------------------ #
    # Restaurants & Menus (Read-Only from Seeded Dataset)
    # ------------------------------------------------------------------ #
    def get_available_cities(self) -> list[dict[str, Any]]:
        """Return genuine cities present in the restaurants table with total and open counts."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT city, COUNT(*) AS total_restaurants, SUM(is_open) AS open_restaurants
                FROM restaurants
                GROUP BY city
                ORDER BY city ASC
                """
            ).fetchall()
        return [
            {
                "city": r["city"],
                "total_restaurants": int(r["total_restaurants"]),
                "open_restaurants": int(r["open_restaurants"] or 0),
            }
            for r in rows
        ]

    def is_city_covered(self, city: str) -> bool:
        """True only if at least one restaurant exists in the database for this city (case-insensitive, trimmed)."""
        if not city or not city.strip():
            return False
        with get_connection(self.db_path) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM restaurants WHERE LOWER(TRIM(city)) = LOWER(TRIM(?))",
                (city,),
            ).fetchone()[0]
        return count > 0

    def search_restaurants(
        self,
        *,
        city: str | None = None,
        cuisine: str | None = None,
        query: str | None = None,
        only_open: bool = True,
        min_rating: float | None = None,
        max_price_band: int | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 50))
        clauses: list[str] = []
        params: list[Any] = []

        if city:
            clauses.append("LOWER(TRIM(r.city)) = LOWER(TRIM(?))")
            params.append(city.strip())
        if cuisine:
            clauses.append("LOWER(r.cuisine) = LOWER(?)")
            params.append(cuisine.strip())
        if query:
            clauses.append("(LOWER(r.name) LIKE LOWER(?) OR LOWER(r.cuisine) LIKE LOWER(?))")
            like_q = f"%{query.strip()}%"
            params.extend([like_q, like_q])
        if only_open:
            clauses.append("r.is_open = 1")
        if min_rating is not None:
            clauses.append("r.rating >= ?")
            params.append(float(min_rating))
        if max_price_band is not None:
            clauses.append("r.price_band <= ?")
            params.append(int(max_price_band))

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT r.*,
                   ds.min_price AS min_price,
                   ds.avg_price AS avg_price,
                   ds.avg_prep_minutes AS avg_prep_minutes
            FROM restaurants r
            LEFT JOIN (
                SELECT restaurant_id,
                       MIN(price) AS min_price,
                       CAST(ROUND(AVG(price)) AS INTEGER) AS avg_price,
                       CAST(ROUND(AVG(prep_minutes)) AS INTEGER) AS avg_prep_minutes
                FROM dishes
                GROUP BY restaurant_id
            ) ds ON ds.restaurant_id = r.id
            {where}
            ORDER BY r.rating DESC, r.id ASC
            LIMIT ?
        """
        params.append(limit)

        with get_connection(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._restaurant_row_to_dict(r) for r in rows]

    def get_restaurant(self, restaurant_id: str) -> dict[str, Any]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT r.*,
                       ds.min_price AS min_price,
                       ds.avg_price AS avg_price,
                       ds.avg_prep_minutes AS avg_prep_minutes
                FROM restaurants r
                LEFT JOIN (
                    SELECT restaurant_id,
                           MIN(price) AS min_price,
                           CAST(ROUND(AVG(price)) AS INTEGER) AS avg_price,
                           CAST(ROUND(AVG(prep_minutes)) AS INTEGER) AS avg_prep_minutes
                    FROM dishes
                    GROUP BY restaurant_id
                ) ds ON ds.restaurant_id = r.id
                WHERE r.id = ?
                """,
                (restaurant_id.strip().upper(),),
            ).fetchone()
        if row is None:
            raise CommerceError(f"Restaurant '{restaurant_id}' not found.", code="restaurant_not_found")
        return self._restaurant_row_to_dict(row)

    def _restaurant_row_to_dict(self, row: Any) -> dict[str, Any]:
        safe_desc = wrap_untrusted_description(row["description"])
        keys = row.keys()
        min_price = row["min_price"] if "min_price" in keys and row["min_price"] is not None else None
        avg_price = row["avg_price"] if "avg_price" in keys and row["avg_price"] is not None else None
        avg_prep = row["avg_prep_minutes"] if "avg_prep_minutes" in keys and row["avg_prep_minutes"] is not None else None
        est_delivery = (
            int(avg_prep) + self.settings.eta_buffer_minutes + 12
            if avg_prep is not None
            else None
        )
        return {
            "id": row["id"],
            "name": row["name"],
            "city": row["city"],
            "cuisine": row["cuisine"],
            "description": safe_desc["text"],
            "description_flagged_as_injection": safe_desc["contains_suspicious_instructions"],
            "lat": row["lat"],
            "lng": row["lng"],
            "rating": row["rating"],
            "open_hours": row["open_hours"],
            "is_open": bool(row["is_open"]),
            "price_band": row["price_band"],
            "min_price": int(min_price) if min_price is not None else None,
            "avg_price": int(avg_price) if avg_price is not None else None,
            "avg_prep_minutes": int(avg_prep) if avg_prep is not None else None,
            "estimated_delivery_minutes": est_delivery,
        }

    def get_menu(
        self,
        restaurant_id: str,
        *,
        diet: str | None = None,
        exclude_allergens: list[str] | None = None,
        max_price: int | None = None,
        min_spice: int | None = None,
        max_spice: int | None = None,
        max_prep_minutes: int | None = None,
        query: str | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        restaurant = self.get_restaurant(restaurant_id)
        excluded = normalize_allergens(exclude_allergens)
        limit = max(1, min(int(limit), 50))

        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT d.*,
                       COALESCE(GROUP_CONCAT(da.allergen, ','), '') AS allergens_csv
                FROM dishes d
                LEFT JOIN dish_allergens da ON da.dish_id = d.id
                WHERE d.restaurant_id = ?
                GROUP BY d.id
                ORDER BY d.rating DESC, d.price ASC, d.id ASC
                """,
                (restaurant["id"],),
            ).fetchall()

        filtered: list[dict[str, Any]] = []
        for r in rows:
            allergens = sorted(a for a in (r["allergens_csv"].split(",") if r["allergens_csv"] else []) if a)
            diet_ok, _ = check_diet_compatibility(diet, r["veg_type"], bool(r["jain_friendly"]))
            if not diet_ok:
                continue
            if check_allergen_conflicts(excluded, allergens):
                continue
            if max_price is not None and r["price"] > int(max_price):
                continue
            if min_spice is not None and r["spice_level"] < int(min_spice):
                continue
            if max_spice is not None and r["spice_level"] > int(max_spice):
                continue
            if max_prep_minutes is not None and r["prep_minutes"] > int(max_prep_minutes):
                continue
            if query and query.strip().lower() not in r["name"].lower():
                continue

            filtered.append(
                {
                    "id": r["id"],
                    "restaurant_id": r["restaurant_id"],
                    "name": r["name"],
                    "veg_type": r["veg_type"],
                    "jain_friendly": bool(r["jain_friendly"]),
                    "spice_level": r["spice_level"],
                    "allergens": allergens,
                    "price": r["price"],
                    "prep_minutes": r["prep_minutes"],
                    "rating": r["rating"],
                }
            )
            if len(filtered) >= limit:
                break

        return {
            "restaurant": restaurant,
            "dish_count": len(filtered),
            "dishes": filtered,
        }

    def search_dishes(
        self,
        *,
        city: str | None = None,
        cuisine: str | None = None,
        query: str | None = None,
        diet: str | None = None,
        exclude_allergens: list[str] | None = None,
        max_price: int | None = None,
        min_spice: int | None = None,
        max_prep_minutes: int | None = None,
        only_open: bool = True,
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        """Search dishes across restaurants with deterministic safety & filter enforcement."""
        excluded = normalize_allergens(exclude_allergens)
        limit = max(1, min(int(limit), 50))

        clauses: list[str] = []
        params: list[Any] = []
        if city:
            clauses.append("LOWER(TRIM(r.city)) = LOWER(TRIM(?))")
            params.append(city.strip())
        if cuisine:
            clauses.append("LOWER(r.cuisine) = LOWER(?)")
            params.append(cuisine.strip())
        if only_open:
            clauses.append("r.is_open = 1")
        if query:
            clauses.append("LOWER(d.name) LIKE LOWER(?)")
            params.append(f"%{query.strip()}%")
        if max_price is not None:
            clauses.append("d.price <= ?")
            params.append(int(max_price))
        if min_spice is not None:
            clauses.append("d.spice_level >= ?")
            params.append(int(min_spice))
        if max_prep_minutes is not None:
            clauses.append("d.prep_minutes <= ?")
            params.append(int(max_prep_minutes))

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT d.*,
                   r.name AS restaurant_name,
                   r.city AS restaurant_city,
                   r.cuisine AS restaurant_cuisine,
                   r.is_open AS restaurant_is_open,
                   r.rating AS restaurant_rating,
                   COALESCE(GROUP_CONCAT(da.allergen, ','), '') AS allergens_csv
            FROM dishes d
            JOIN restaurants r ON r.id = d.restaurant_id
            LEFT JOIN dish_allergens da ON da.dish_id = d.id
            {where}
            GROUP BY d.id
            ORDER BY d.rating DESC, d.price ASC, d.id ASC
        """

        with get_connection(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            allergens = sorted(a for a in (r["allergens_csv"].split(",") if r["allergens_csv"] else []) if a)
            diet_ok, _ = check_diet_compatibility(diet, r["veg_type"], bool(r["jain_friendly"]))
            if not diet_ok:
                continue
            if check_allergen_conflicts(excluded, allergens):
                continue
            results.append(
                {
                    "id": r["id"],
                    "restaurant_id": r["restaurant_id"],
                    "restaurant_name": r["restaurant_name"],
                    "restaurant_city": r["restaurant_city"],
                    "restaurant_cuisine": r["restaurant_cuisine"],
                    "restaurant_is_open": bool(r["restaurant_is_open"]),
                    "name": r["name"],
                    "veg_type": r["veg_type"],
                    "jain_friendly": bool(r["jain_friendly"]),
                    "spice_level": r["spice_level"],
                    "allergens": allergens,
                    "price": r["price"],
                    "prep_minutes": r["prep_minutes"],
                    "rating": r["rating"],
                }
            )
            if len(results) >= limit:
                break
        return results

    def _get_dish_with_restaurant(self, dish_id: str) -> dict[str, Any]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT d.*,
                       r.name AS restaurant_name,
                       r.city AS restaurant_city,
                       r.is_open AS restaurant_is_open,
                       r.open_hours AS restaurant_open_hours,
                       r.lat AS restaurant_lat,
                       r.lng AS restaurant_lng,
                       COALESCE(GROUP_CONCAT(da.allergen, ','), '') AS allergens_csv
                FROM dishes d
                JOIN restaurants r ON r.id = d.restaurant_id
                LEFT JOIN dish_allergens da ON da.dish_id = d.id
                WHERE d.id = ?
                GROUP BY d.id
                """,
                (dish_id.strip().upper(),),
            ).fetchone()
        if row is None:
            raise CommerceError(f"Dish '{dish_id}' not found.", code="dish_not_found")
        allergens = sorted(a for a in (row["allergens_csv"].split(",") if row["allergens_csv"] else []) if a)
        return {
            "id": row["id"],
            "restaurant_id": row["restaurant_id"],
            "restaurant_name": row["restaurant_name"],
            "restaurant_city": row["restaurant_city"],
            "restaurant_is_open": bool(row["restaurant_is_open"]),
            "restaurant_open_hours": row["restaurant_open_hours"],
            "restaurant_lat": row["restaurant_lat"],
            "restaurant_lng": row["restaurant_lng"],
            "name": row["name"],
            "veg_type": row["veg_type"],
            "jain_friendly": bool(row["jain_friendly"]),
            "spice_level": row["spice_level"],
            "allergens": allergens,
            "price": row["price"],
            "prep_minutes": row["prep_minutes"],
            "rating": row["rating"],
        }

    # ------------------------------------------------------------------ #
    # ETA Estimation
    # ------------------------------------------------------------------ #
    def estimate_eta(
        self,
        restaurant_id: str,
        user_lat: float,
        user_lng: float,
        prep_minutes: int | None = None,
    ) -> dict[str, Any]:
        restaurant = self.get_restaurant(restaurant_id)
        if prep_minutes is None:
            with get_connection(self.db_path) as conn:
                row = conn.execute(
                    "SELECT AVG(prep_minutes) AS avg_prep FROM dishes WHERE restaurant_id = ?",
                    (restaurant["id"],),
                ).fetchone()
                prep_minutes = int(round(row["avg_prep"] or 18))

        eta = estimate_delivery_eta_minutes(
            prep_minutes=prep_minutes,
            rest_lat=restaurant["lat"],
            rest_lng=restaurant["lng"],
            user_lat=user_lat,
            user_lng=user_lng,
            avg_speed_kmph=self.settings.avg_delivery_speed_kmph,
            buffer_minutes=self.settings.eta_buffer_minutes,
        )
        return {
            "restaurant_id": restaurant["id"],
            "restaurant_name": restaurant["name"],
            "is_open": restaurant["is_open"],
            **eta,
        }

    # ------------------------------------------------------------------ #
    # Cart Operations (Strict Backend Enforcement)
    # ------------------------------------------------------------------ #
    def _validate_dish_for_cart(
        self,
        session: dict[str, Any],
        dish: dict[str, Any],
        quantity: int,
    ) -> None:
        if quantity < 1 or quantity > 50:
            raise CommerceError("Quantity must be between 1 and 50.", code="invalid_quantity")

        # Hard rule 1: Closed restaurants cannot take orders
        if not dish["restaurant_is_open"]:
            raise CommerceError(
                f"{dish['restaurant_name']} ({dish['restaurant_id']}) is currently closed and cannot accept orders.",
                code="restaurant_closed",
                details={"restaurant_id": dish["restaurant_id"]},
            )

        # Hard rule 2: Diet restriction enforcement
        diet_ok, diet_reason = check_diet_compatibility(
            session["diet"], dish["veg_type"], dish["jain_friendly"]
        )
        if not diet_ok:
            raise CommerceError(
                f"Cannot add {dish['name']} ({dish['id']}): {diet_reason}",
                code="diet_conflict",
                details={"dish_id": dish["id"], "diet": session["diet"]},
            )

        # Hard rule 3: Allergen enforcement
        conflicts = check_allergen_conflicts(session["allergens"], dish["allergens"])
        if conflicts:
            raise CommerceError(
                f"Cannot add {dish['name']} ({dish['id']}): contains allergen(s) {', '.join(conflicts)}.",
                code="allergen_conflict",
                details={"dish_id": dish["id"], "allergens": conflicts},
            )

    def add_to_cart(self, session_id: str, dish_id: str, quantity: int = 1) -> dict[str, Any]:
        session = self.ensure_session(session_id)
        dish = self._get_dish_with_restaurant(dish_id)
        self._validate_dish_for_cart(session, dish, quantity)

        with get_connection(self.db_path) as conn:
            # Hard rule 4: Single-restaurant cart
            existing_rest = conn.execute(
                """
                SELECT r.id AS restaurant_id, r.name AS restaurant_name
                FROM cart_items ci
                JOIN restaurants r ON r.id = ci.restaurant_id
                WHERE ci.session_id = ?
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
            if existing_rest and existing_rest["restaurant_id"] != dish["restaurant_id"]:
                raise CommerceError(
                    "Your cart contains items from another restaurant. Would you like to replace your cart?",
                    code="multiple_restaurants",
                    details={
                        "current_restaurant_name": existing_rest["restaurant_name"],
                        "new_restaurant_name": dish["restaurant_name"],
                        "current_restaurant_id": existing_rest["restaurant_id"],
                        "new_restaurant_id": dish["restaurant_id"],
                        "dish_id": dish["id"],
                        "dish_name": dish["name"],
                        "quantity": quantity,
                    },
                )

            existing_item = conn.execute(
                "SELECT quantity FROM cart_items WHERE session_id = ? AND dish_id = ?",
                (session_id, dish["id"]),
            ).fetchone()
            new_qty = quantity + (existing_item["quantity"] if existing_item else 0)
            if new_qty > 50:
                raise CommerceError("Total quantity per dish cannot exceed 50.", code="invalid_quantity")

            conn.execute(
                """
                INSERT INTO cart_items (session_id, dish_id, restaurant_id, quantity, added_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id, dish_id) DO UPDATE SET quantity = excluded.quantity
                """,
                (session_id, dish["id"], dish["restaurant_id"], new_qty, _utc_now()),
            )
            conn.commit()

        return self.get_cart(session_id)

    def replace_cart_with_item(self, session_id: str, dish_id: str, quantity: int = 1) -> dict[str, Any]:
        """Atomically clear the user's cart and add a validated dish from another restaurant.

        Validates open hours, diet, allergens, and quantity BEFORE deleting existing cart items,
        so a rejected item never wipes the user's current cart.
        """
        session = self.ensure_session(session_id)
        dish = self._get_dish_with_restaurant(dish_id)
        self._validate_dish_for_cart(session, dish, quantity)

        with get_connection(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM cart_items WHERE session_id = ?", (session_id,))
            conn.execute(
                """
                INSERT INTO cart_items (session_id, dish_id, restaurant_id, quantity, added_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, dish["id"], dish["restaurant_id"], quantity, _utc_now()),
            )
            conn.commit()

        return self.get_cart(session_id)

    def update_cart_item(self, session_id: str, dish_id: str, quantity: int) -> dict[str, Any]:
        self.ensure_session(session_id)
        norm_id = dish_id.strip().upper()
        with get_connection(self.db_path) as conn:
            if quantity <= 0:
                conn.execute(
                    "DELETE FROM cart_items WHERE session_id = ? AND dish_id = ?",
                    (session_id, norm_id),
                )
            else:
                if quantity > 50:
                    raise CommerceError("Quantity must be between 1 and 50.", code="invalid_quantity")
                cur = conn.execute(
                    "UPDATE cart_items SET quantity = ? WHERE session_id = ? AND dish_id = ?",
                    (quantity, session_id, norm_id),
                )
                if cur.rowcount == 0:
                    raise CommerceError(f"Dish '{norm_id}' is not in the cart.", code="cart_item_not_found")
            conn.commit()
        return self.get_cart(session_id)

    def clear_cart(self, session_id: str) -> dict[str, Any]:
        self.ensure_session(session_id)
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM cart_items WHERE session_id = ?", (session_id,))
            conn.commit()
        return self.get_cart(session_id)

    def get_cart(self, session_id: str) -> dict[str, Any]:
        session = self.ensure_session(session_id)
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT ci.dish_id, ci.quantity, ci.restaurant_id,
                       d.name, d.price, d.veg_type, d.jain_friendly, d.prep_minutes,
                       r.name AS restaurant_name, r.is_open AS restaurant_is_open
                FROM cart_items ci
                JOIN dishes d ON d.id = ci.dish_id
                JOIN restaurants r ON r.id = ci.restaurant_id
                WHERE ci.session_id = ?
                ORDER BY ci.added_at ASC, ci.dish_id ASC
                """,
                (session_id,),
            ).fetchall()

        items = [
            {
                "dish_id": r["dish_id"],
                "name": r["name"],
                "veg_type": r["veg_type"],
                "jain_friendly": bool(r["jain_friendly"]),
                "unit_price": r["price"],
                "quantity": r["quantity"],
                "line_total": r["price"] * r["quantity"],
                "prep_minutes": r["prep_minutes"],
            }
            for r in rows
        ]
        subtotal = sum(i["line_total"] for i in items)
        budget = session["budget"]
        exceeds_budget = budget is not None and subtotal > budget
        requires_high_value_reconfirm = subtotal > self.settings.high_value_order_threshold_inr

        return {
            "session_id": session_id,
            "restaurant_id": rows[0]["restaurant_id"] if rows else None,
            "restaurant_name": rows[0]["restaurant_name"] if rows else None,
            "restaurant_is_open": bool(rows[0]["restaurant_is_open"]) if rows else None,
            "items": items,
            "item_count": sum(i["quantity"] for i in items),
            "subtotal_inr": subtotal,
            "budget_inr": budget,
            "exceeds_budget": exceeds_budget,
            "requires_high_value_reconfirm": requires_high_value_reconfirm,
        }

    # ------------------------------------------------------------------ #
    # Two-Step Order Confirmation Flow (NEVER Bypassable by the LLM)
    # ------------------------------------------------------------------ #
    def prepare_order(self, session_id: str, delivery_address: str | None = None) -> dict[str, Any]:
        """Create a server-verified confirmation preview & token. Does NOT place the order."""
        session = self.ensure_session(session_id)
        cart = self.get_cart(session_id)

        if not cart["items"]:
            raise CommerceError("Cart is empty. Add items before preparing an order.", code="empty_cart")
        if not cart["restaurant_is_open"]:
            raise CommerceError("Restaurant is closed and cannot accept orders.", code="restaurant_closed")

        # Address must come from user session or explicit API input, never restaurant text
        final_address = (delivery_address or session["delivery_address"] or "").strip()
        if not final_address:
            raise CommerceError(
                "Delivery address is required before preparing an order.",
                code="missing_address",
            )

        # Re-verify diet and allergens server-side before issuing confirmation token
        for item in cart["items"]:
            dish = self._get_dish_with_restaurant(item["dish_id"])
            diet_ok, reason = check_diet_compatibility(session["diet"], dish["veg_type"], dish["jain_friendly"])
            if not diet_ok:
                raise CommerceError(f"Cart diet check failed for {dish['name']}: {reason}", code="diet_conflict")
            conflicts = check_allergen_conflicts(session["allergens"], dish["allergens"])
            if conflicts:
                raise CommerceError(
                    f"Cart allergen check failed for {dish['name']}: {', '.join(conflicts)}",
                    code="allergen_conflict",
                )

        max_prep = max(i["prep_minutes"] for i in cart["items"])
        if session["user_lat"] is not None and session["user_lng"] is not None:
            eta = self.estimate_eta(
                cart["restaurant_id"],
                session["user_lat"],
                session["user_lng"],
                prep_minutes=max_prep,
            )["eta_minutes"]
        else:
            # Conservative default travel estimate when coordinates aren't set yet
            eta = max_prep + self.settings.eta_buffer_minutes + 12

        requires_reconfirm = cart["subtotal_inr"] > self.settings.high_value_order_threshold_inr
        token = f"CFM-{uuid.uuid4().hex[:12].upper()}"
        now = _utc_now()
        expires_at = _utc_after(self.settings.confirmation_ttl_seconds)

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO order_confirmations (
                    token, session_id, restaurant_id, total_inr, delivery_address,
                    eta_minutes, items_json, requires_high_value_reconfirm,
                    user_confirmed, high_value_reconfirmed, used, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?, ?)
                """,
                (
                    token,
                    session_id,
                    cart["restaurant_id"],
                    cart["subtotal_inr"],
                    final_address,
                    eta,
                    json.dumps(cart["items"]),
                    1 if requires_reconfirm else 0,
                    expires_at,
                    now,
                ),
            )
            conn.commit()

        return {
            "confirmation_id": token,
            "confirmation_token": token,
            "status": "awaiting_user_confirmation",
            "expires_at": expires_at,
            "restaurant_id": cart["restaurant_id"],
            "restaurant_name": cart["restaurant_name"],
            "items": cart["items"],
            "total_inr": cart["subtotal_inr"],
            "delivery_address": final_address,
            "eta_minutes": eta,
            "budget_inr": cart["budget_inr"],
            "exceeds_budget": cart["exceeds_budget"],
            "requires_high_value_reconfirm": requires_reconfirm,
            "high_value_threshold_inr": self.settings.high_value_order_threshold_inr,
            "note": (
                "Explicit user confirmation is required to place this order. "
                + (
                    f"Order exceeds INR {self.settings.high_value_order_threshold_inr}; a second high-value re-confirmation is required."
                    if requires_reconfirm
                    else ""
                )
            ).strip(),
        }

    def confirm_order(
        self,
        session_id: str,
        confirmation_token: str,
        *,
        user_confirmed: bool,
        high_value_reconfirmed: bool = False,
    ) -> dict[str, Any]:
        """Execute an order ONLY after explicit confirmation flags and token validity are verified."""
        if not user_confirmed:
            raise CommerceError(
                "Explicit user confirmation is required to place an order.",
                code="confirmation_required",
            )
        if not confirmation_token or not confirmation_token.strip():
            raise CommerceError("Confirmation ID is required.", code="invalid_confirmation_token")

        norm_token = confirmation_token.strip()
        with get_connection(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM order_confirmations WHERE token = ? AND session_id = ?",
                (norm_token, session_id),
            ).fetchone()
            if row is None:
                raise CommerceError("Invalid or unknown confirmation ID for this user.", code="invalid_confirmation_token")
            if row["used"]:
                raise CommerceError("Confirmation ID has already been used.", code="token_already_used")
            exp = _parse_iso(row["expires_at"])
            if exp is not None and datetime.now(timezone.utc) >= exp:
                raise CommerceError("Confirmation ID has expired. Run preview_order again.", code="confirmation_expired")

            rest_row = conn.execute(
                "SELECT is_open, name FROM restaurants WHERE id = ?",
                (row["restaurant_id"],),
            ).fetchone()
            if rest_row is None or not rest_row["is_open"]:
                raise CommerceError("Restaurant is closed and cannot accept orders.", code="restaurant_closed")

            if row["requires_high_value_reconfirm"] and not high_value_reconfirmed:
                raise CommerceError(
                    f"Order total INR {row['total_inr']} exceeds INR {self.settings.high_value_order_threshold_inr}. "
                    "Explicit high-value re-confirmation is required.",
                    code="high_value_reconfirmation_required",
                    details={"total_inr": row["total_inr"]},
                )

            # Re-verify user diet & allergen constraints at placement time
            session_row = conn.execute(
                "SELECT diet, allergens_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            user_diet = session_row["diet"] if session_row else None
            user_allergens = json.loads(session_row["allergens_json"] or "[]") if session_row else []
            items = json.loads(row["items_json"])
            for item in items:
                dish_row = conn.execute(
                    """
                    SELECT d.veg_type, d.jain_friendly, d.name,
                           COALESCE(GROUP_CONCAT(da.allergen, ','), '') AS allergens_csv
                    FROM dishes d
                    LEFT JOIN dish_allergens da ON da.dish_id = d.id
                    WHERE d.id = ?
                    GROUP BY d.id
                    """,
                    (item["dish_id"],),
                ).fetchone()
                if dish_row is None:
                    raise CommerceError(f"Dish '{item['dish_id']}' no longer exists.", code="dish_not_found")
                diet_ok, reason = check_diet_compatibility(user_diet, dish_row["veg_type"], bool(dish_row["jain_friendly"]))
                if not diet_ok:
                    raise CommerceError(f"Order diet check failed for {dish_row['name']}: {reason}", code="diet_conflict")
                dish_allergens = [a for a in (dish_row["allergens_csv"].split(",") if dish_row["allergens_csv"] else []) if a]
                conflicts = check_allergen_conflicts(user_allergens, dish_allergens)
                if conflicts:
                    raise CommerceError(
                        f"Order allergen check failed for {dish_row['name']}: {', '.join(conflicts)}",
                        code="allergen_conflict",
                    )

            order_id = f"ORD-{uuid.uuid4().hex[:10].upper()}"
            now = _utc_now()

            updated = conn.execute(
                """
                UPDATE order_confirmations
                SET user_confirmed = 1, high_value_reconfirmed = ?, used = 1
                WHERE token = ? AND used = 0
                """,
                (1 if high_value_reconfirmed else 0, norm_token),
            )
            if updated.rowcount != 1:
                raise CommerceError("Confirmation ID has already been used.", code="token_already_used")

            conn.execute(
                """
                INSERT INTO orders (
                    order_id, session_id, restaurant_id, confirmation_token,
                    delivery_address, total_inr, eta_minutes, status, status_updated_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PLACED', ?, ?)
                """,
                (
                    order_id,
                    session_id,
                    row["restaurant_id"],
                    norm_token,
                    row["delivery_address"],
                    row["total_inr"],
                    row["eta_minutes"],
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO order_status_events (order_id, from_status, to_status, note, created_at)
                VALUES (?, NULL, 'PLACED', 'Order placed after explicit user confirmation.', ?)
                """,
                (order_id, now),
            )
            conn.executemany(
                """
                INSERT INTO order_items (order_id, dish_id, dish_name, unit_price, quantity, line_total)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        order_id,
                        item["dish_id"],
                        item["name"],
                        item["unit_price"],
                        item["quantity"],
                        item["line_total"],
                    )
                    for item in items
                ],
            )
            conn.execute("DELETE FROM cart_items WHERE session_id = ?", (session_id,))
            conn.commit()

        return self.get_order(order_id, session_id=session_id)

    def get_order(self, order_id: str, *, session_id: str | None = None) -> dict[str, Any]:
        with get_connection(self.db_path) as conn:
            if session_id is not None:
                order = conn.execute(
                    """
                    SELECT o.*, r.name AS restaurant_name
                    FROM orders o
                    JOIN restaurants r ON r.id = o.restaurant_id
                    WHERE o.order_id = ? AND o.session_id = ?
                    """,
                    (order_id.strip(), session_id),
                ).fetchone()
            else:
                order = conn.execute(
                    """
                    SELECT o.*, r.name AS restaurant_name
                    FROM orders o
                    JOIN restaurants r ON r.id = o.restaurant_id
                    WHERE o.order_id = ?
                    """,
                    (order_id.strip(),),
                ).fetchone()
            if order is None:
                raise CommerceError(f"Order '{order_id}' not found.", code="order_not_found")
            items = conn.execute(
                "SELECT dish_id, dish_name, unit_price, quantity, line_total FROM order_items WHERE order_id = ?",
                (order["order_id"],),
            ).fetchall()
            events = conn.execute(
                """
                SELECT from_status, to_status, note, created_at
                FROM order_status_events
                WHERE order_id = ?
                ORDER BY id ASC
                """,
                (order["order_id"],),
            ).fetchall()

        status = order["status"]
        return {
            "order_id": order["order_id"],
            "user_id": order["session_id"],
            "session_id": order["session_id"],
            "restaurant_id": order["restaurant_id"],
            "restaurant_name": order["restaurant_name"],
            "delivery_address": order["delivery_address"],
            "total_inr": order["total_inr"],
            "eta_minutes": order["eta_minutes"],
            "status": status,
            "can_cancel": status in CANCELLABLE_STATUSES,
            "lifecycle": ORDER_LIFECYCLE,
            "status_updated_at": order["status_updated_at"] or order["created_at"],
            "created_at": order["created_at"],
            "items": [dict(i) for i in items],
            "status_history": [dict(e) for e in events],
        }

    def track_order(self, session_id: str, order_id: str) -> dict[str, Any]:
        """Track an order strictly owned by the authenticated user."""
        return self.get_order(order_id, session_id=session_id)

    def advance_order_status(
        self,
        order_id: str,
        *,
        target_status: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Advance an order forward along PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY -> DELIVERED."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT order_id, status FROM orders WHERE order_id = ?",
                (order_id.strip(),),
            ).fetchone()
            if row is None:
                raise CommerceError(f"Order '{order_id}' not found.", code="order_not_found")
            current = row["status"]
            if current in TERMINAL_STATUSES:
                raise CommerceError(
                    f"Order '{order_id}' is already in terminal state '{current}'.",
                    code="invalid_status_transition",
                )
            cur_idx = ORDER_LIFECYCLE.index(current)
            if target_status is None:
                next_status = ORDER_LIFECYCLE[cur_idx + 1]
            else:
                norm_target = target_status.strip().upper()
                if norm_target not in ORDER_LIFECYCLE:
                    raise CommerceError(
                        f"Invalid target status '{target_status}'. Allowed: {', '.join(ORDER_LIFECYCLE)}.",
                        code="invalid_status_transition",
                    )
                if ORDER_LIFECYCLE.index(norm_target) <= cur_idx:
                    raise CommerceError(
                        f"Cannot transition order from '{current}' to '{norm_target}'.",
                        code="invalid_status_transition",
                    )
                next_status = norm_target

            now = _utc_now()
            conn.execute(
                "UPDATE orders SET status = ?, status_updated_at = ? WHERE order_id = ?",
                (next_status, now, row["order_id"]),
            )
            conn.execute(
                """
                INSERT INTO order_status_events (order_id, from_status, to_status, note, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (row["order_id"], current, next_status, note or f"Status updated to {next_status}.", now),
            )
            conn.commit()
        return self.get_order(row["order_id"])

    def cancel_order(self, session_id: str, order_id: str, *, reason: str | None = None) -> dict[str, Any]:
        """Cancel an order owned by the authenticated user while in PLACED or ACCEPTED state."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT order_id, status FROM orders WHERE order_id = ? AND session_id = ?",
                (order_id.strip(), session_id),
            ).fetchone()
            if row is None:
                raise CommerceError(f"Order '{order_id}' not found.", code="order_not_found")
            current = row["status"]
            if current == "CANCELLED":
                raise CommerceError("Order is already cancelled.", code="already_cancelled")
            if current not in CANCELLABLE_STATUSES:
                raise CommerceError(
                    f"Order cannot be cancelled once it is '{current}'. Cancellation is only allowed during PLACED or ACCEPTED.",
                    code="cancellation_not_allowed",
                    details={"status": current},
                )
            now = _utc_now()
            conn.execute(
                "UPDATE orders SET status = 'CANCELLED', status_updated_at = ? WHERE order_id = ?",
                (now, row["order_id"]),
            )
            conn.execute(
                """
                INSERT INTO order_status_events (order_id, from_status, to_status, note, created_at)
                VALUES (?, ?, 'CANCELLED', ?, ?)
                """,
                (row["order_id"], current, reason or "Cancelled by user.", now),
            )
            conn.commit()
        return self.get_order(row["order_id"], session_id=session_id)

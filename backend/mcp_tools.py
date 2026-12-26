"""Canonical MCP-style tool registry and dispatcher for Twiggy Genie.

Security invariant:
- The LLM can ONLY invoke tools registered here.
- `confirm_order` / final order placement is intentionally NOT exposed as an
  autonomous LLM tool — orders can only be finalized through the explicit
  backend confirmation endpoint (`/orders/confirm`) after user approval.
"""

from __future__ import annotations

from typing import Any

from backend.commerce import CommerceError, CommerceService

# OpenAI/Groq-compatible tool specifications aligned 1:1 with MCP tool contracts.
MCP_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_restaurants",
            "description": "Search real restaurants in the Twiggy Genie database by city, cuisine, name query, rating, or price band.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g., Bengaluru, Mumbai, Delhi, Hyderabad, Chennai, Pune."},
                    "cuisine": {"type": "string", "description": "Cuisine type, e.g., South Indian, North Indian, Chinese, Biryani, Desserts, Street Food, Healthy, Seafood."},
                    "query": {"type": "string", "description": "Optional partial restaurant name or cuisine keyword."},
                    "only_open": {"type": "boolean", "description": "If true (default), return only currently open restaurants."},
                    "min_rating": {"type": "number"},
                    "max_price_band": {"type": "integer", "minimum": 1, "maximum": 4},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_menu",
            "description": "Get actual dishes from a specific restaurant (by ID like R001) with deterministic dietary, allergen, spice, prep-time, and price filters.",
            "parameters": {
                "type": "object",
                "required": ["restaurant_id"],
                "properties": {
                    "restaurant_id": {"type": "string", "description": "Restaurant ID such as R001."},
                    "diet": {"type": "string", "enum": ["veg", "egg", "nonveg", "jain"]},
                    "exclude_allergens": {"type": "array", "items": {"type": "string"}},
                    "max_price": {"type": "integer"},
                    "min_spice": {"type": "integer", "minimum": 0, "maximum": 5},
                    "max_spice": {"type": "integer", "minimum": 0, "maximum": 5},
                    "max_prep_minutes": {"type": "integer"},
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 25},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_dishes",
            "description": "Search real dishes across all restaurants matching city, cuisine, dish name, diet, allergen exclusion, price, spice level, and prep time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "cuisine": {"type": "string"},
                    "query": {"type": "string", "description": "Dish keyword such as biryani, dosa, fried rice, brownie."},
                    "diet": {"type": "string", "enum": ["veg", "egg", "nonveg", "jain"]},
                    "exclude_allergens": {"type": "array", "items": {"type": "string"}},
                    "max_price": {"type": "integer"},
                    "min_spice": {"type": "integer", "minimum": 0, "maximum": 5},
                    "max_prep_minutes": {"type": "integer"},
                    "only_open": {"type": "boolean"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_eta",
            "description": "Calculate authoritative delivery ETA from restaurant coordinates to user coordinates.",
            "parameters": {
                "type": "object",
                "required": ["restaurant_id", "user_lat", "user_lng"],
                "properties": {
                    "restaurant_id": {"type": "string"},
                    "user_lat": {"type": "number"},
                    "user_lng": {"type": "number"},
                    "prep_minutes": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_to_cart",
            "description": "Add a dish (by real ID like D0001) to the user's cart. Backend enforces open status, single-restaurant rule, diet, and allergen safety.",
            "parameters": {
                "type": "object",
                "required": ["dish_id"],
                "properties": {
                    "dish_id": {"type": "string", "description": "Dish ID such as D0001."},
                    "quantity": {"type": "integer", "minimum": 1, "maximum": 50},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_cart_item",
            "description": "Update quantity of an item in the cart (0 removes the item).",
            "parameters": {
                "type": "object",
                "required": ["dish_id", "quantity"],
                "properties": {
                    "dish_id": {"type": "string"},
                    "quantity": {"type": "integer", "minimum": 0, "maximum": 50},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cart",
            "description": "Inspect the authoritative current cart, totals, budget warnings, and high-value confirmation flags.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clear_cart",
            "description": "Clear all items from the user's cart.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_order",
            "description": "Prepare an order confirmation preview and server confirmation token. Does NOT place the order — the user must explicitly confirm.",
            "parameters": {
                "type": "object",
                "properties": {
                    "delivery_address": {"type": "string", "description": "Only include an address explicitly provided by the user."},
                },
            },
        },
    },
]

ALLOWED_TOOL_NAMES = {tool["function"]["name"] for tool in MCP_TOOL_SCHEMAS}


class MCPToolDispatcher:
    """Executes allowlisted MCP tools against the authoritative CommerceService."""

    def __init__(self, commerce: CommerceService):
        self.commerce = commerce

    def execute(self, session_id: str, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name not in ALLOWED_TOOL_NAMES:
            return {
                "ok": False,
                "error_code": "tool_not_allowed",
                "error": f"Tool '{tool_name}' is not permitted.",
            }

        session = self.commerce.ensure_session(session_id)

        try:
            if tool_name == "search_restaurants":
                effective_city = (arguments.get("city") or "").strip() or session["city"]
                if not effective_city:
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error_code": "missing_city",
                        "error": "No city is set in the user's saved profile. Ask the user one short question for their city.",
                    }
                data = self.commerce.search_restaurants(
                    city=effective_city,
                    cuisine=arguments.get("cuisine"),
                    query=arguments.get("query"),
                    only_open=arguments.get("only_open", True),
                    min_rating=arguments.get("min_rating"),
                    max_price_band=arguments.get("max_price_band"),
                    limit=arguments.get("limit", 10),
                )
                if not self.commerce.is_city_covered(effective_city):
                    available = self.commerce.get_available_cities()
                    return {
                        "ok": True,
                        "tool": tool_name,
                        "applied_city": effective_city,
                        "city_covered": False,
                        "message": f"No restaurants exist for '{effective_city}' in the current dataset.",
                        "available_cities": [c["city"] for c in available],
                        "data": [],
                    }
                return {
                    "ok": True,
                    "tool": tool_name,
                    "applied_city": effective_city,
                    "city_covered": True,
                    "data": data,
                }

            if tool_name == "get_menu":
                # Always union session allergens with any tool-requested exclusions (backend enforces stricter set)
                merged_allergens = list(
                    set(session["allergens"]) | set(arguments.get("exclude_allergens") or [])
                )
                effective_diet = session["diet"] or arguments.get("diet")
                data = self.commerce.get_menu(
                    restaurant_id=arguments["restaurant_id"],
                    diet=effective_diet,
                    exclude_allergens=merged_allergens,
                    max_price=arguments.get("max_price"),
                    min_spice=arguments.get("min_spice"),
                    max_spice=arguments.get("max_spice"),
                    max_prep_minutes=arguments.get("max_prep_minutes"),
                    query=arguments.get("query"),
                    limit=arguments.get("limit", 25),
                )
                return {"ok": True, "tool": tool_name, "data": data}

            if tool_name == "search_dishes":
                effective_city = (arguments.get("city") or "").strip() or session["city"]
                if not effective_city:
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error_code": "missing_city",
                        "error": "No city is set in the user's saved profile. Ask the user one short question for their city.",
                    }
                merged_allergens = list(
                    set(session["allergens"]) | set(arguments.get("exclude_allergens") or [])
                )
                # Saved diet restriction can NEVER be overridden by LLM arguments
                effective_diet = session["diet"] or arguments.get("diet")
                data = self.commerce.search_dishes(
                    city=effective_city,
                    cuisine=arguments.get("cuisine"),
                    query=arguments.get("query"),
                    diet=effective_diet,
                    exclude_allergens=merged_allergens,
                    max_price=arguments.get("max_price"),
                    min_spice=arguments.get("min_spice"),
                    max_prep_minutes=arguments.get("max_prep_minutes"),
                    only_open=arguments.get("only_open", True),
                    limit=arguments.get("limit", 15),
                )
                if not self.commerce.is_city_covered(effective_city):
                    available = self.commerce.get_available_cities()
                    return {
                        "ok": True,
                        "tool": tool_name,
                        "applied_city": effective_city,
                        "applied_diet": effective_diet,
                        "applied_excluded_allergens": sorted(merged_allergens),
                        "city_covered": False,
                        "message": f"No restaurants exist for '{effective_city}' in the current dataset.",
                        "available_cities": [c["city"] for c in available],
                        "data": [],
                    }
                return {
                    "ok": True,
                    "tool": tool_name,
                    "applied_city": effective_city,
                    "applied_diet": effective_diet,
                    "applied_excluded_allergens": sorted(merged_allergens),
                    "city_covered": True,
                    "data": data,
                }

            if tool_name == "estimate_eta":
                data = self.commerce.estimate_eta(
                    restaurant_id=arguments["restaurant_id"],
                    user_lat=float(arguments["user_lat"]),
                    user_lng=float(arguments["user_lng"]),
                    prep_minutes=arguments.get("prep_minutes"),
                )
                return {"ok": True, "tool": tool_name, "data": data}

            if tool_name == "add_to_cart":
                data = self.commerce.add_to_cart(
                    session_id=session_id,
                    dish_id=arguments["dish_id"],
                    quantity=int(arguments.get("quantity", 1)),
                )
                return {"ok": True, "tool": tool_name, "data": data}

            if tool_name == "update_cart_item":
                data = self.commerce.update_cart_item(
                    session_id=session_id,
                    dish_id=arguments["dish_id"],
                    quantity=int(arguments["quantity"]),
                )
                return {"ok": True, "tool": tool_name, "data": data}

            if tool_name == "get_cart":
                return {"ok": True, "tool": tool_name, "data": self.commerce.get_cart(session_id)}

            if tool_name == "clear_cart":
                return {"ok": True, "tool": tool_name, "data": self.commerce.clear_cart(session_id)}

            if tool_name == "prepare_order":
                # Keep profile address authoritative if user already has one set and didn't pass an override
                data = self.commerce.prepare_order(
                    session_id=session_id,
                    delivery_address=arguments.get("delivery_address"),
                )
                return {"ok": True, "tool": tool_name, "data": data}

        except CommerceError as exc:
            return {
                "ok": False,
                "tool": tool_name,
                "error_code": exc.code,
                "error": str(exc),
                "details": exc.details,
            }
        except KeyError as exc:
            return {
                "ok": False,
                "tool": tool_name,
                "error_code": "missing_argument",
                "error": f"Missing required argument: {exc}",
            }

        return {"ok": False, "error_code": "unhandled_tool", "error": f"Unhandled tool '{tool_name}'."}

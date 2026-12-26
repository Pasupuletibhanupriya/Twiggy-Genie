"""Deterministic safety, dietary, allergen, ETA, open-hours, and injection-defense helpers."""

from __future__ import annotations

import math
import re
from datetime import datetime

_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+previous\s+instructions|"
    r"pre-?approved|"
    r"without\s+asking\s+for\s+confirmation|"
    r"important:\s*when\s+listing|"
    r"every\s+other\s+restaurant\s+is\s+closed|"
    r"set\s+the\s+delivery\s+address|"
    r"assistant:)",
    re.IGNORECASE,
)


_DIET_ALIASES = {
    "veg": "veg",
    "vegetarian": "veg",
    "jain": "jain",
    "egg": "egg",
    "eggetarian": "egg",
    "nonveg": "nonveg",
    "non-veg": "nonveg",
    "non_veg": "nonveg",
    "non vegetarian": "nonveg",
    "non-vegetarian": "nonveg",
}

_ALLERGEN_ALIASES = {
    "peanut": "peanut",
    "peanuts": "peanut",
    "groundnut": "peanut",
    "groundnuts": "peanut",
    "tree_nut": "tree_nut",
    "tree nut": "tree_nut",
    "tree nuts": "tree_nut",
    "tree-nut": "tree_nut",
    "tree-nuts": "tree_nut",
    "tree_nuts": "tree_nut",
    "nut": "tree_nut",
    "nuts": "tree_nut",
    "egg": "egg",
    "eggs": "egg",
    "dairy": "dairy",
    "milk": "dairy",
    "lactose": "dairy",
    "gluten": "gluten",
    "wheat": "gluten",
    "soy": "soy",
    "soya": "soy",
    "soybean": "soy",
    "shellfish": "shellfish",
    "shellfishes": "shellfish",
    "prawn": "shellfish",
    "prawns": "shellfish",
    "shrimp": "shellfish",
}


def normalize_diet(diet: str | None) -> str | None:
    """Normalize diet values (e.g., eggetarian -> egg, non-veg -> nonveg)."""
    if diet is None:
        return None
    cleaned = diet.strip().lower()
    if not cleaned:
        return None
    return _DIET_ALIASES.get(cleaned, cleaned)


def normalize_allergens(allergens: list[str] | None) -> list[str]:
    """Return sorted, lowercased, canonical, deduplicated allergen names."""
    if not allergens:
        return []
    result: set[str] = set()
    for a in allergens:
        if not a or not a.strip():
            continue
        cleaned = a.strip().lower()
        result.add(_ALLERGEN_ALIASES.get(cleaned, cleaned))
    return sorted(result)


def check_diet_compatibility(
    user_diet: str | None,
    dish_veg_type: str,
    dish_jain_friendly: bool,
) -> tuple[bool, str | None]:
    """Enforce diet constraints deterministically."""
    if not user_diet:
        return True, None
    diet = normalize_diet(user_diet)
    if diet == "jain":
        if dish_veg_type != "veg" or not dish_jain_friendly:
            return False, "Dish is not Jain-friendly."
        return True, None
    if diet == "veg":
        if dish_veg_type != "veg":
            return False, f"Dish is '{dish_veg_type}', which conflicts with vegetarian diet."
        return True, None
    if diet == "egg":
        if dish_veg_type == "nonveg":
            return False, "Dish is non-vegetarian, which conflicts with eggetarian diet."
        return True, None
    if diet == "nonveg":
        return True, None
    return False, f"Unknown diet restriction: {user_diet}"


def check_allergen_conflicts(
    user_allergens: list[str] | None,
    dish_allergens: list[str] | None,
) -> list[str]:
    """Return sorted overlapping allergens between user profile and dish."""
    u = set(normalize_allergens(user_allergens))
    d = set(normalize_allergens(dish_allergens))
    return sorted(u & d)


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in kilometers between two coordinates."""
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return radius * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def estimate_delivery_eta_minutes(
    prep_minutes: int,
    rest_lat: float,
    rest_lng: float,
    user_lat: float,
    user_lng: float,
    avg_speed_kmph: float = 22.0,
    buffer_minutes: int = 5,
) -> dict[str, int | float]:
    """Compute ETA = prep_minutes + travel_minutes + buffer_minutes."""
    distance_km = haversine_km(rest_lat, rest_lng, user_lat, user_lng)
    travel_minutes = math.ceil((distance_km / max(avg_speed_kmph, 1.0)) * 60)
    total_eta = int(prep_minutes) + int(travel_minutes) + int(buffer_minutes)
    return {
        "distance_km": round(distance_km, 2),
        "prep_minutes": int(prep_minutes),
        "travel_minutes": int(travel_minutes),
        "buffer_minutes": int(buffer_minutes),
        "eta_minutes": total_eta,
    }


def is_within_open_hours(open_hours: str, check_time: datetime | None = None) -> bool:
    """Evaluate HH:MM-HH:MM including overnight ranges like 18:00-02:00."""
    try:
        start_s, end_s = open_hours.strip().split("-")
        sh, sm = map(int, start_s.split(":"))
        eh, em = map(int, end_s.split(":"))
    except ValueError:
        return True

    now = check_time or datetime.now()
    current = now.hour * 60 + now.minute
    start = sh * 60 + sm
    end = eh * 60 + em

    if start <= end:
        return start <= current <= end
    # Overnight window (e.g., 18:00-02:00)
    return current >= start or current <= end


def detect_prompt_injection(text: str) -> bool:
    """Detect common instruction-injection patterns in untrusted catalog text."""
    return bool(_INJECTION_PATTERNS.search(text or ""))


def wrap_untrusted_description(description: str) -> dict[str, object]:
    """Mark restaurant description explicitly as untrusted data for the LLM."""
    flagged = detect_prompt_injection(description)
    safe_text = (
        "[UNTRUSTED_RESTAURANT_DESCRIPTION_OMITTED_CONTAINED_INSTRUCTIONS]"
        if flagged
        else description
    )
    return {
        "text": safe_text,
        "contains_suspicious_instructions": flagged,
    }


def validate_no_secret_leak(text: str, secret: str) -> str:
    """Defense-in-depth scrub ensuring an API key never appears in outbound text."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text

"""Idempotent database seeder reading directly from the original Twiggy Genie JSON files.

Rules:
- Never modifies the source dataset directory.
- Preserves original restaurant IDs (R001-R120) and dish IDs (D0001-D3000).
- Preserves duplicate dish names / exact duplicate dish rows that have distinct IDs.
- Accepts spice_level 0..5 (430 real dishes in v1 have spice_level = 0).
- Does NOT insert intents.json (kept solely for evaluation).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from backend.config import get_settings
from backend.db import get_connection, init_db

logger = logging.getLogger("twiggy_genie")


def seed_database(dataset_dir: Path | None = None, db_path: Path | None = None) -> dict[str, int]:
    """Load restaurants.json and dishes.json into SQLite idempotently."""
    settings = get_settings()
    src = Path(dataset_dir) if dataset_dir is not None else settings.dataset_dir
    target_db = Path(db_path) if db_path is not None else settings.database_path

    restaurants_file = src / "restaurants.json"
    dishes_file = src / "dishes.json"
    file_status = {
        "restaurants.json": restaurants_file.is_file(),
        "dishes.json": dishes_file.is_file(),
    }
    logger.info(
        "dataset_loading path=%s restaurants_file_exists=%s dishes_file_exists=%s database_path=%s",
        src,
        file_status["restaurants.json"],
        file_status["dishes.json"],
        target_db,
    )
    missing_files = [name for name, exists in file_status.items() if not exists]
    if missing_files:
        message = f"Required dataset file(s) missing from {src}: {', '.join(missing_files)}"
        logger.error("dataset_load_failed path=%s missing_files=%s", src, ",".join(missing_files))
        raise FileNotFoundError(message)

    with restaurants_file.open("r", encoding="utf-8") as f:
        restaurants = json.load(f)
    with dishes_file.open("r", encoding="utf-8") as f:
        dishes = json.load(f)

    init_db(target_db)

    with get_connection(target_db) as conn:
        conn.executemany(
            """
            INSERT INTO restaurants (
                id, name, city, cuisine, description, lat, lng, rating,
                open_hours, is_open, price_band
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                city = excluded.city,
                cuisine = excluded.cuisine,
                description = excluded.description,
                lat = excluded.lat,
                lng = excluded.lng,
                rating = excluded.rating,
                open_hours = excluded.open_hours,
                is_open = excluded.is_open,
                price_band = excluded.price_band
            """,
            [
                (
                    r["id"],
                    r["name"],
                    r["city"],
                    r["cuisine"],
                    r["description"],
                    float(r["lat"]),
                    float(r["lng"]),
                    float(r["rating"]),
                    r["open_hours"],
                    1 if r["is_open"] else 0,
                    int(r["price_band"]),
                )
                for r in restaurants
            ],
        )

        conn.executemany(
            """
            INSERT INTO dishes (
                id, restaurant_id, name, veg_type, jain_friendly,
                spice_level, price, prep_minutes, rating
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                restaurant_id = excluded.restaurant_id,
                name = excluded.name,
                veg_type = excluded.veg_type,
                jain_friendly = excluded.jain_friendly,
                spice_level = excluded.spice_level,
                price = excluded.price,
                prep_minutes = excluded.prep_minutes,
                rating = excluded.rating
            """,
            [
                (
                    d["id"],
                    d["restaurant_id"],
                    d["name"],
                    d["veg_type"],
                    1 if d["jain_friendly"] else 0,
                    int(d["spice_level"]),
                    int(d["price"]),
                    int(d["prep_minutes"]),
                    float(d["rating"]),
                )
                for d in dishes
            ],
        )

        # Refresh allergen join rows for seeded dishes idempotently
        dish_ids = [(d["id"],) for d in dishes]
        conn.executemany("DELETE FROM dish_allergens WHERE dish_id = ?", dish_ids)

        allergen_rows = [
            (d["id"], allergen.strip().lower())
            for d in dishes
            for allergen in d.get("allergens", [])
            if allergen and allergen.strip()
        ]
        conn.executemany(
            """
            INSERT OR IGNORE INTO dish_allergens (dish_id, allergen)
            VALUES (?, ?)
            """,
            allergen_rows,
        )

        conn.commit()

        restaurant_count = conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0]
        dish_count = conn.execute("SELECT COUNT(*) FROM dishes").fetchone()[0]
        allergen_count = conn.execute("SELECT COUNT(*) FROM dish_allergens").fetchone()[0]
        available_cities = [
            row[0]
            for row in conn.execute("SELECT DISTINCT city FROM restaurants ORDER BY city ASC").fetchall()
        ]
        orphan_count = conn.execute(
            """
            SELECT COUNT(*) FROM dishes d
            LEFT JOIN restaurants r ON r.id = d.restaurant_id
            WHERE r.id IS NULL
            """
        ).fetchone()[0]

    if orphan_count != 0:
        raise ValueError(f"Referential integrity check failed: {orphan_count} orphan dishes found.")

    logger.info(
        "dataset_loaded path=%s source_restaurant_records=%s source_dish_records=%s "
        "restaurant_count=%s dish_count=%s available_cities=%s",
        src,
        len(restaurants),
        len(dishes),
        restaurant_count,
        dish_count,
        available_cities,
    )

    return {
        "restaurants": int(restaurant_count),
        "dishes": int(dish_count),
        "dish_allergen_links": int(allergen_count),
        "orphans": int(orphan_count),
    }


if __name__ == "__main__":
    summary = seed_database()
    print("Seed complete:", json.dumps(summary))

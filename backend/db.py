"""SQLite database initialization and connection management."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS restaurants (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    cuisine TEXT NOT NULL,
    description TEXT NOT NULL,
    lat REAL NOT NULL,
    lng REAL NOT NULL,
    rating REAL NOT NULL,
    open_hours TEXT NOT NULL,
    is_open INTEGER NOT NULL CHECK (is_open IN (0, 1)),
    price_band INTEGER NOT NULL CHECK (price_band BETWEEN 1 AND 4)
);

CREATE INDEX IF NOT EXISTS idx_restaurants_city_open_cuisine
    ON restaurants (city, is_open, cuisine);

CREATE TABLE IF NOT EXISTS dishes (
    id TEXT PRIMARY KEY,
    restaurant_id TEXT NOT NULL REFERENCES restaurants(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    veg_type TEXT NOT NULL CHECK (veg_type IN ('veg', 'egg', 'nonveg')),
    jain_friendly INTEGER NOT NULL CHECK (jain_friendly IN (0, 1)),
    spice_level INTEGER NOT NULL CHECK (spice_level BETWEEN 0 AND 5),
    price INTEGER NOT NULL CHECK (price >= 0),
    prep_minutes INTEGER NOT NULL CHECK (prep_minutes >= 0),
    rating REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dishes_restaurant
    ON dishes (restaurant_id);

CREATE INDEX IF NOT EXISTS idx_dishes_filters
    ON dishes (veg_type, jain_friendly, price, spice_level);

CREATE TABLE IF NOT EXISTS dish_allergens (
    dish_id TEXT NOT NULL REFERENCES dishes(id) ON DELETE CASCADE,
    allergen TEXT NOT NULL,
    PRIMARY KEY (dish_id, allergen)
);

CREATE INDEX IF NOT EXISTS idx_dish_allergens_allergen
    ON dish_allergens (allergen);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    display_name TEXT,
    email TEXT,
    city TEXT,
    diet TEXT CHECK (diet IS NULL OR diet IN ('veg', 'egg', 'nonveg', 'jain')),
    allergens_json TEXT NOT NULL DEFAULT '[]',
    budget INTEGER,
    delivery_address TEXT,
    user_lat REAL,
    user_lng REAL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_tokens (
    token_hash TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_auth_tokens_session
    ON auth_tokens (session_id);

CREATE TABLE IF NOT EXISTS cart_items (
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    dish_id TEXT NOT NULL REFERENCES dishes(id),
    restaurant_id TEXT NOT NULL REFERENCES restaurants(id),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    added_at TEXT NOT NULL,
    PRIMARY KEY (session_id, dish_id)
);

CREATE TABLE IF NOT EXISTS order_confirmations (
    token TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    restaurant_id TEXT NOT NULL REFERENCES restaurants(id),
    total_inr INTEGER NOT NULL,
    delivery_address TEXT NOT NULL,
    eta_minutes INTEGER NOT NULL,
    items_json TEXT NOT NULL,
    requires_high_value_reconfirm INTEGER NOT NULL CHECK (requires_high_value_reconfirm IN (0, 1)),
    user_confirmed INTEGER NOT NULL DEFAULT 0 CHECK (user_confirmed IN (0, 1)),
    high_value_reconfirmed INTEGER NOT NULL DEFAULT 0 CHECK (high_value_reconfirmed IN (0, 1)),
    used INTEGER NOT NULL DEFAULT 0 CHECK (used IN (0, 1)),
    expires_at TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    restaurant_id TEXT NOT NULL REFERENCES restaurants(id),
    confirmation_token TEXT NOT NULL UNIQUE REFERENCES order_confirmations(token),
    delivery_address TEXT NOT NULL,
    total_inr INTEGER NOT NULL,
    eta_minutes INTEGER NOT NULL,
    status TEXT NOT NULL,
    status_updated_at TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS order_status_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    from_status TEXT,
    to_status TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_order_status_events_order
    ON order_status_events (order_id, id);

CREATE TABLE IF NOT EXISTS order_items (
    order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    dish_id TEXT NOT NULL REFERENCES dishes(id),
    dish_name TEXT NOT NULL,
    unit_price INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    line_total INTEGER NOT NULL,
    PRIMARY KEY (order_id, dish_id)
);

CREATE TABLE IF NOT EXISTS conversation_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content TEXT NOT NULL,
    tool_name TEXT,
    tool_call_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_conversation_session
    ON conversation_messages (session_id, id);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and Row access enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _apply_migrations(conn: sqlite3.Connection) -> None:
    """Safely upgrade existing local SQLite databases without losing data."""
    session_cols = {row[1] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
    if "display_name" not in session_cols:
        conn.execute("ALTER TABLE sessions ADD COLUMN display_name TEXT")
    if "email" not in session_cols:
        conn.execute("ALTER TABLE sessions ADD COLUMN email TEXT")

    conf_cols = {row[1] for row in conn.execute("PRAGMA table_info(order_confirmations)").fetchall()}
    if "expires_at" not in conf_cols:
        conn.execute("ALTER TABLE order_confirmations ADD COLUMN expires_at TEXT NOT NULL DEFAULT ''")

    order_cols = {row[1] for row in conn.execute("PRAGMA table_info(orders)").fetchall()}
    if "status_updated_at" not in order_cols:
        conn.execute("ALTER TABLE orders ADD COLUMN status_updated_at TEXT NOT NULL DEFAULT ''")


def init_db(db_path: Path) -> None:
    """Create all tables and indexes if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _apply_migrations(conn)
        conn.commit()

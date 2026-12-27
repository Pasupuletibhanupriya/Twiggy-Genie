"""Customer-facing UI regression tests:
- No MCP tool traces, JSON args, model names, or internal debug copy visible in UI.
- Single dynamic city-not-covered card (no duplicate LLM bubble).
- Markdown formatted cleanly into HTML (no raw **, *, #, backticks, or table pipes).
- Raw technical errors mapped to friendly customer messages.
- Properly separated Yes / No consent buttons and dynamic /cities loading.
- JavaScript syntax validation via `node --check frontend/app.js`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_no_internal_technical_info_in_customer_ui():
    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")

    # Zero MCP / tool-trace / internal debug text rendered in customer UI
    for forbidden in (
        "Executed backend MCP tool",
        "buildToolTraceHtml",
        "tool-trace",
        "search_restaurants",
        "GROQ_API_KEY",
        "api.groq.com",
        "gsk_",
        "Prompt-injection text neutralized",
        "hard-blocked by backend",
        "Authoritative Total",
        "Advance Status (Demo)",
        "from dataset",
        "City not set",
        "No allergies",
        "Checking LLM",
        "sessionIdDisplay",
        "llmStatusPill",
        "Bengaluru",
        "Hyderabad",
        "Kakinada",
    ):
        assert forbidden not in html, f"Found technical/hardcoded string in index.html: {forbidden!r}"

    for forbidden in (
        "buildToolTraceHtml",
        "Executed ${toolCalls",
        "backend MCP tool",
        "tool-trace",
        "GROQ_API_KEY",
        "api.groq.com",
        "gsk_",
        "Prompt-injection text neutralized",
        "Untrusted instructions",
        "Authoritative Total",
        "Advance Status (Demo)",
        "from dataset",
        "City not set",
        "No allergies",
        "sessionIdDisplay",
        "llmStatusPill",
        "Bengaluru",
        "Hyderabad",
        "Kakinada",
        "Groq ·",
        "Groq key needed",
    ):
        assert forbidden not in js, f"Found technical/hardcoded string in app.js: {forbidden!r}"


def test_friendly_navbar_and_preference_labels():
    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")
    css = (ROOT / "frontend/styles.css").read_text(encoding="utf-8")

    # Clean navbar items & location pill & friendly preference defaults
    assert 'id="headerLocationBtn"' in html
    assert "Choose your location" in html
    assert "Choose your location" in js
    assert "All cuisines" in html and "All cuisines" in js
    assert "No food restrictions" in html and "No food restrictions" in js
    assert 'data-view="explore"' in html
    assert 'data-view="offers"' in html
    assert 'data-view="help"' in html
    assert 'id="headerProfileBtn"' in html
    assert 'id="heroSearchForm"' in html
    assert 'id="categoriesRow"' in html
    assert ".location-pill" in css
    assert "action-label" in html and ".action-label" in css
    assert "Session memory" not in js

    # All 8 local cuisine images must exist on disk
    img_dir = ROOT / "frontend/images"
    for fname in (
        "south-indian.jpg",
        "north-indian.jpg",
        "chinese.jpg",
        "biryani.jpg",
        "street-food.jpg",
        "healthy.jpg",
        "desserts.jpg",
        "seafood.jpg",
    ):
        assert (img_dir / fname).is_file(), f"Missing cuisine image: {fname}"


def test_restaurant_cards_receive_real_price_and_delivery_estimates(tmp_path: Path):
    from backend.commerce import CommerceService
    from backend.config import Settings
    from backend.seed import seed_database

    dataset_dir = Path(r"C:\Users\pasup\Downloads\1797832421911-twiggy_genie_v1\twiggy_genie_v1")
    db_path = tmp_path / "agg.db"
    seed_database(dataset_dir=dataset_dir, db_path=db_path)
    settings = Settings(
        groq_api_key="",
        groq_model="openai/gpt-oss-20b",
        groq_temperature=0.2,
        groq_max_tokens=512,
        groq_timeout_seconds=10.0,
        dataset_dir=dataset_dir,
        database_path=db_path,
        avg_delivery_speed_kmph=22.0,
        eta_buffer_minutes=5,
    )
    commerce = CommerceService(settings=settings, db_path=db_path)
    rests = commerce.search_restaurants(city="Hyderabad", only_open=True, limit=5)
    assert len(rests) == 5
    for r in rests:
        assert isinstance(r["min_price"], int) and r["min_price"] > 0
        assert isinstance(r["avg_prep_minutes"], int) and r["avg_prep_minutes"] > 0
        assert isinstance(r["estimated_delivery_minutes"], int) and r["estimated_delivery_minutes"] > r["avg_prep_minutes"]


def test_duplicate_city_not_covered_message_prevented_and_consent_buttons_separated():
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")
    css = (ROOT / "frontend/styles.css").read_text(encoding="utf-8")

    # When city is uncovered, chat bubble HTML MUST be suppressed so only ONE card appears
    assert "const isUncoveredCity = Boolean(" in js
    assert "const bubbleHtml = isUncoveredCity" in js
    assert 'data-consent-yes' in js
    assert 'data-consent-no' in js
    assert 'Yes, show available cities' in js
    assert 'No, thanks' in js
    assert 'api("/cities")' in js

    # Buttons must have explicit visual separation
    assert re.search(r"\.city-uncovered-actions\s*\{[^}]*gap:\s*1[0-9]px", css) is not None


def test_markdown_renderer_and_friendly_errors_and_dom_integrity():
    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")

    # Uses safe formatted renderer instead of raw text bubble
    assert "renderFormattedMessageHtml(payload.reply)" in js
    assert "friendlyErrorMessage(err)" in js
    assert "if (state.chatRequestPending) return;" in js

    # Verify all getElementById references exist in static HTML or dynamic JS templates
    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    js_ids = set(re.findall(r'\bid="([^"]+)"', js)) | set(re.findall(r'\.id\s*=\s*"([^"]+)"', js))
    refs = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    assert not (refs - (html_ids | js_ids))

    # Execute actual JS formatter + error mapper using Node if available
    node = shutil.which("node")
    assert node is not None, "node is required for frontend syntax & unit verification"

    syntax = subprocess.run([node, "--check", str(ROOT / "frontend/app.js")], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    # Extract escapeHtml, formatInlineMarkdown, renderFormattedMessageHtml, friendlyErrorMessage and test behavior
    harness = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[1], 'utf8');
function grab(name) {
  const idx = src.indexOf('function ' + name + '(');
  if (idx === -1) throw new Error('Missing ' + name);
  let depth = 0, start = src.indexOf('{', idx), i = start;
  for (; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') { depth--; if (depth === 0) break; }
  }
  return src.slice(idx, i + 1);
}
eval(grab('escapeHtml'));
eval(grab('formatInlineMarkdown'));
eval(grab('renderFormattedMessageHtml'));
eval(grab('friendlyErrorMessage'));

const md = "### Top Picks\n\nHere are **spicy** *fresh* options:\n- **Masala Dosa** (`D0001`)\n\n| Dish | Price |\n|---|---|\n| Idli | ₹286 |\n\n<script>alert(1)</script>";
const out = renderFormattedMessageHtml(md);
if (out.includes('**') || out.includes('`') || out.includes('###') || out.includes('---')) {
  throw new Error('Raw markdown leaked: ' + out);
}
if (!out.includes('<h4 class="chat-heading">Top Picks</h4>')) throw new Error('Heading missing');
if (!out.includes('<strong>spicy</strong>')) throw new Error('Bold missing');
if (!out.includes('<table class="chat-table">')) throw new Error('Table missing');
if (out.includes('<script>')) throw new Error('XSS not escaped');

const err429 = friendlyErrorMessage({ code: 'rate_limit_exceeded', status: 429, message: "Error code: 429 - {'error': 'x'}" });
if (err429.includes('429') || err429.includes('{')) throw new Error('Raw 429 leaked: ' + err429);
const retryMessage = friendlyErrorMessage({ code: 'rate_limit_exceeded', status: 429, retryAfterSeconds: 864 });
if (!retryMessage.includes('14 minutes 24 seconds')) throw new Error('Retry duration missing: ' + retryMessage);
const quotaMessage = friendlyErrorMessage({ code: 'rate_limit_exceeded', status: 429, quotaExhausted: true });
if (!quotaMessage.includes('usage limit')) throw new Error('Quota message missing: ' + quotaMessage);
const otherBackendError = friendlyErrorMessage({ code: 'invalid_request', status: 400, message: 'Invalid request.' });
if (otherBackendError !== 'Invalid request.') throw new Error('Unrelated error was remapped: ' + otherBackendError);

const errRaw = friendlyErrorMessage({ status: 400, message: "Traceback: {'secret': 'x'}" });
if (errRaw.includes('Traceback') || errRaw.includes('{')) throw new Error('Raw traceback leaked: ' + errRaw);

console.log('JS_RENDER_AND_ERRORS_OK');
"""
    run = subprocess.run([node, "-e", harness, str(ROOT / "frontend/app.js")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr or run.stdout
    assert "JS_RENDER_AND_ERRORS_OK" in run.stdout

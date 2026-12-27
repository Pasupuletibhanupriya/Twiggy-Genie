(() => {
  "use strict";

  const SESSION_KEY = "twiggy_genie_session_id";
  const TOKEN_KEY = "twiggy_genie_auth_token";
  const ORDERS_KEY = "twiggy_genie_order_ids";
  const LIFECYCLE_STEPS = ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"];

  const DIET_LABELS = {
    veg: "Vegetarian",
    jain: "Jain",
    egg: "Eggetarian",
    eggetarian: "Eggetarian",
    nonveg: "Non-Veg",
  };

  // Cohesive local editorial food photography mapped to the catalog's cuisine categories
  const CUISINE_IMAGES = {
    "south indian": "/static/images/south-indian.jpg",
    "north indian": "/static/images/north-indian.jpg",
    "chinese": "/static/images/chinese.jpg",
    "biryani": "/static/images/biryani.jpg",
    "street food": "/static/images/street-food.jpg",
    "healthy": "/static/images/healthy.jpg",
    "desserts": "/static/images/desserts.jpg",
    "seafood": "/static/images/seafood.jpg",
  };

  const CATEGORIES = [
    "South Indian",
    "North Indian",
    "Biryani",
    "Chinese",
    "Street Food",
    "Healthy",
    "Desserts",
    "Seafood",
  ];

  const state = {
    sessionId: getOrCreateSessionId(),
    authToken: localStorage.getItem(TOKEN_KEY) || "",
    profile: null,
    cart: null,
    llm: { configured: false },
    availableCities: [],
    availableCitiesDetail: [],
    restaurants: [],
    activeMinRating: null,
    activeMaxPriceBand: null,
    pendingPreview: null,
    pendingCartReplace: null,
    cartActionInFlight: false,
    chatRequestPending: false,
    activeOrder: null,
    recentOrderIds: [],
    previewTimer: null,
  };
  state.recentOrderIds = loadOrderIds(state.sessionId);

  function ordersStorageKey(sessionId = state.sessionId) {
    return `${ORDERS_KEY}:${sessionId}`;
  }

  function getCuisineImage(cuisine) {
    const key = String(cuisine || "").trim().toLowerCase();
    return CUISINE_IMAGES[key] || "/static/images/north-indian.jpg";
  }

  function getOrCreateSessionId() {
    let id = localStorage.getItem(SESSION_KEY);
    if (!id) {
      id = "web-" + Math.random().toString(36).slice(2, 10) + "-" + Date.now().toString(36);
      localStorage.setItem(SESSION_KEY, id);
    }
    return id;
  }

  function loadOrderIds(sessionId = state.sessionId) {
    try {
      const raw = JSON.parse(localStorage.getItem(ordersStorageKey(sessionId)) || "[]");
      return Array.isArray(raw) ? raw : [];
    } catch {
      return [];
    }
  }

  function saveOrderId(orderId) {
    state.recentOrderIds = [orderId, ...state.recentOrderIds.filter((x) => x !== orderId)].slice(0, 12);
    localStorage.setItem(ordersStorageKey(state.sessionId), JSON.stringify(state.recentOrderIds));
    updateOrdersBadge();
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatINR(amount) {
    return "₹" + Number(amount || 0).toLocaleString("en-IN");
  }

  function spiceLabel(level) {
    const n = Number(level || 0);
    if (n <= 0) return "Mild";
    if (n <= 2) return "Light Spice";
    if (n === 3) return "Medium Spice";
    if (n === 4) return "Spicy";
    return "Extra Spicy";
  }

  function friendlyErrorMessage(err) {
    const code = err?.code || "";
    const status = Number(err?.status || 0);
    if (code === "groq_not_configured") {
      return "Our chat assistant is temporarily unavailable. You can still browse restaurants and order from Explore.";
    }
    if (code === "rate_limit_exceeded" || status === 429) {
      if (err?.quotaExhausted) {
        return "The chat assistant has reached its current usage limit. Please try again later, or browse Explore directly.";
      }
      const retrySeconds = Number(err?.retryAfterSeconds);
      if (Number.isFinite(retrySeconds) && retrySeconds > 0) {
        const totalSeconds = Math.ceil(retrySeconds);
        const minutes = Math.floor(totalSeconds / 60);
        const seconds = totalSeconds % 60;
        const duration = minutes
          ? `${minutes} minute${minutes === 1 ? "" : "s"}${seconds ? ` ${seconds} second${seconds === 1 ? "" : "s"}` : ""}`
          : `${totalSeconds} second${totalSeconds === 1 ? "" : "s"}`;
        return `The chat assistant is rate-limited. Please try again in about ${duration}, or browse Explore directly.`;
      }
      return "The chat assistant is rate-limited right now. Please wait a short while before trying again, or browse Explore directly.";
    }
    if (code === "llm_timeout" || status === 504) {
      return "That took a bit too long to respond. Please try sending your message again.";
    }
    if (code === "multiple_restaurants") {
      return "Your cart contains items from another restaurant. Would you like to replace your cart?";
    }
    if (
      code === "llm_auth_error" ||
      code === "llm_permission_error" ||
      code === "llm_upstream_error" ||
      code === "llm_error" ||
      status >= 500
    ) {
      return "Sorry, we hit a temporary snag connecting to the assistant. Please try again shortly.";
    }
    const msg = String(err?.message || "").trim();
    if (!msg || /[{}\[\]]|Error code:|Traceback|HTTP \d{3}/i.test(msg)) {
      return "Something went wrong. Please try again in a moment.";
    }
    return msg.replace(/\s*\([RD]\d+\)/g, "").replace(/\b[R]\d{3}\b/g, "another restaurant");
  }

  function formatInlineMarkdown(escapedLine) {
    let out = escapedLine;
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/__([^_]+)__/g, "<strong>$1</strong>");
    out = out.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?;:]|$)/g, "$1<em>$2</em>");
    out = out.replace(/`([^`]+)`/g, "<span>$1</span>");
    out = out.replace(/\*{1,}/g, "").replace(/`+/g, "");
    return out;
  }

  function renderFormattedMessageHtml(rawText) {
    const clean = String(rawText ?? "").replace(/\r\n/g, "\n").trim();
    if (!clean) return "";
    const lines = clean.split("\n");
    const blocks = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i].trim();
      if (!line) { i++; continue; }

      if (line.startsWith("|") && line.endsWith("|") && i + 1 < lines.length && /^\|[\s:|\-]+\|$/.test(lines[i + 1].trim())) {
        const headerCells = line.slice(1, -1).split("|").map((c) => formatInlineMarkdown(escapeHtml(c.trim())));
        i += 2;
        const bodyRows = [];
        while (i < lines.length && lines[i].trim().startsWith("|") && lines[i].trim().endsWith("|")) {
          const cells = lines[i].trim().slice(1, -1).split("|").map((c) => formatInlineMarkdown(escapeHtml(c.trim())));
          bodyRows.push(`<tr>${cells.map((c) => `<td>${c}</td>`).join("")}</tr>`);
          i++;
        }
        blocks.push(
          `<div class="chat-table-wrap"><table class="chat-table"><thead><tr>${headerCells.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${bodyRows.join("")}</tbody></table></div>`
        );
        continue;
      }

      const headingMatch = line.match(/^#{1,6}\s+(.*)$/);
      if (headingMatch) {
        blocks.push(`<h4 class="chat-heading">${formatInlineMarkdown(escapeHtml(headingMatch[1]))}</h4>`);
        i++;
        continue;
      }

      if (/^[-*•]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
          items.push(`<li>${formatInlineMarkdown(escapeHtml(lines[i].trim().replace(/^[-*•]\s+/, "")))}</li>`);
          i++;
        }
        blocks.push(`<ul class="chat-list">${items.join("")}</ul>`);
        continue;
      }

      if (/^\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items.push(`<li>${formatInlineMarkdown(escapeHtml(lines[i].trim().replace(/^\d+\.\s+/, "")))}</li>`);
          i++;
        }
        blocks.push(`<ol class="chat-list">${items.join("")}</ol>`);
        continue;
      }

      const para = [];
      while (
        i < lines.length &&
        lines[i].trim() !== "" &&
        !/^#{1,6}\s+/.test(lines[i].trim()) &&
        !/^[-*•]\s+/.test(lines[i].trim()) &&
        !/^\d+\.\s+/.test(lines[i].trim()) &&
        !(lines[i].trim().startsWith("|") && lines[i].trim().endsWith("|"))
      ) {
        para.push(formatInlineMarkdown(escapeHtml(lines[i].trim())));
        i++;
      }
      if (para.length) blocks.push(`<p class="chat-para">${para.join("<br />")}</p>`);
    }

    return blocks.join("");
  }

  function toast(message, type = "info") {
    const container = document.getElementById("toastContainer");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s";
      setTimeout(() => el.remove(), 260);
    }, 3200);
  }

  async function api(path, options = {}) {
    const authHeader = state.authToken ? { Authorization: `Bearer ${state.authToken}` } : {};
    const resp = await fetch(path, {
      ...options,
      headers: { "Content-Type": "application/json", ...authHeader, ...(options.headers || {}) },
    });
    const text = await resp.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = { message: text }; }
    if (!resp.ok) {
      const detail = data?.detail;
      const msg =
        (typeof detail === "object" && detail?.message) ||
        (typeof detail === "string" && detail) ||
        data?.message ||
        `Request failed (${resp.status})`;
      const code = typeof detail === "object" ? detail?.code : null;
      const details = typeof detail === "object" ? detail?.details || null : null;
      const err = new Error(msg);
      err.code = code;
      err.details = details;
      err.status = resp.status;
      const retryAfter = Number(detail?.retry_after_seconds ?? resp.headers.get("Retry-After"));
      err.retryAfterSeconds = Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : null;
      err.quotaExhausted = Boolean(detail?.quota_exhausted);
      throw err;
    }
    return data;
  }

  // ------------------------------------------------------------------ //
      if (err?.quotaExhausted) {
        return "The chat assistant has reached its current usage limit. Please try again later, or browse Explore directly.";
      }
      const retrySeconds = Number(err?.retryAfterSeconds);
      if (Number.isFinite(retrySeconds) && retrySeconds > 0) {
        const totalSeconds = Math.ceil(retrySeconds);
        const minutes = Math.floor(totalSeconds / 60);
        const seconds = totalSeconds % 60;
        const duration = minutes
          ? `${minutes} minute${minutes === 1 ? "" : "s"}${seconds ? ` ${seconds} second${seconds === 1 ? "" : "s"}` : ""}`
          : `${totalSeconds} second${totalSeconds === 1 ? "" : "s"}`;
        return `The chat assistant is rate-limited. Please try again in about ${duration}, or browse Explore directly.`;
      }
      return "The chat assistant is rate-limited right now. Please wait a short while before trying again, or browse Explore directly.";
  // ------------------------------------------------------------------ //
  async function init() {
    bindEvents();
    renderCategories();
    renderWelcomeMessage();
    updateOrdersBadge();

    await Promise.all([loadLlmStatus(), loadProfile(), loadCart(), loadAvailableCities(), loadSessionOrders()]);

    const filterCity = document.getElementById("filterCity");
    if (state.profile?.city) filterCity.value = state.profile.city;
    await loadRestaurants();
  }

  function bindEvents() {
    document.getElementById("brandHomeBtn").addEventListener("click", () => switchView("explore"));
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => closeModal(btn.dataset.closeModal));
    });
    document.querySelectorAll(".modal").forEach((modal) => {
      modal.addEventListener("click", (e) => {
        if (e.target !== modal) return;
        if (modal.id === "replaceCartModal") {
          handleKeepExistingCart();
        } else {
          closeModal(modal.id);
        }
      });
    });

    document.getElementById("headerLocationBtn").addEventListener("click", () => {
      switchView("explore");
      const cityInput = document.getElementById("filterCity");
      if (cityInput) {
        cityInput.scrollIntoView({ behavior: "smooth", block: "center" });
        setTimeout(() => cityInput.focus(), 180);
      }
    });
    document.getElementById("headerProfileBtn").addEventListener("click", openProfileModal);
    document.getElementById("profileForm").addEventListener("submit", handleSaveProfile);
    document.getElementById("newSessionBtn").addEventListener("click", handleNewSession);

    document.getElementById("heroAskGenieBtn").addEventListener("click", () => switchView("chat"));
    document.getElementById("helpAskGenieBtn").addEventListener("click", () => switchView("chat"));

    document.getElementById("heroSearchForm").addEventListener("submit", (e) => {
      e.preventDefault();
      state.activeMinRating = null;
      state.activeMaxPriceBand = null;
      loadRestaurants();
    });
    document.getElementById("filterCuisine").addEventListener("change", () => {
      syncCategoryHighlight();
      loadRestaurants();
    });
    document.getElementById("filterOpenOnly").addEventListener("change", loadRestaurants);
    document.getElementById("clearCategoryBtn").addEventListener("click", () => {
      document.getElementById("filterCuisine").value = "";
      state.activeMinRating = null;
      state.activeMaxPriceBand = null;
      syncCategoryHighlight();
      loadRestaurants();
    });

    document.querySelectorAll(".offer-card").forEach((card) => {
      card.querySelector("button").addEventListener("click", () => handleOfferClick(card.dataset.offer));
    });

    document.getElementById("chatForm").addEventListener("submit", handleChatSubmit);
    document.getElementById("clearChatBtn").addEventListener("click", () => {
      document.getElementById("chatMessages").innerHTML = "";
      renderWelcomeMessage();
      toast("Chat cleared. Ready whenever you are!");
    });
    document.getElementById("promptChips").addEventListener("click", (e) => {
      const chip = e.target.closest("[data-prompt]");
      if (!chip) return;
      const input = document.getElementById("chatInput");
      input.value = chip.dataset.prompt;
      input.focus();
    });

    document.getElementById("clearCartBtn").addEventListener("click", handleClearCart);
    document.getElementById("previewOrderBtn").addEventListener("click", handlePreviewOrder);
    document.getElementById("confirmPlaceOrderBtn").addEventListener("click", handleConfirmOrder);
    document.getElementById("keepCartBtn").addEventListener("click", handleKeepExistingCart);
    document.getElementById("closeReplaceCartBtn").addEventListener("click", handleKeepExistingCart);
    document.getElementById("confirmReplaceCartBtn").addEventListener("click", handleConfirmReplaceCart);
    document.getElementById("viewMyOrdersBtn").addEventListener("click", () => {
      closeModal("orderSuccessModal");
      switchView("orders");
    });
    document.getElementById("continueBrowsingBtn").addEventListener("click", () => {
      closeModal("orderSuccessModal");
      switchView("explore");
    });

    document.getElementById("mobileCartBtn").addEventListener("click", () => {
      if (window.innerWidth <= 1080) {
        toggleCartDrawer(true);
      } else {
        document.getElementById("cartPanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
    document.getElementById("closeCartDrawerBtn").addEventListener("click", () => toggleCartDrawer(false));
    document.getElementById("drawerBackdrop").addEventListener("click", () => toggleCartDrawer(false));

    document.getElementById("trackOrderForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const id = document.getElementById("trackOrderInput").value.trim();
      if (!id) return;
      await fetchAndRenderOrder(id);
    });
  }

  function switchView(viewName) {
    document.querySelectorAll(".nav-item").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === viewName);
    });
    document.querySelectorAll(".view").forEach((v) => {
      v.classList.toggle("active", v.id === `view-${viewName}`);
    });
    if (viewName === "explore") loadRestaurants();
    if (viewName === "orders") renderRecentOrdersList();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function handleOfferClick(offer) {
    if (offer === "budget") {
      state.activeMaxPriceBand = 1;
      state.activeMinRating = null;
      switchView("explore");
    } else if (offer === "top_rated") {
      state.activeMinRating = 4.5;
      state.activeMaxPriceBand = null;
      switchView("explore");
    } else if (offer === "veg_chat") {
      switchView("chat");
      document.getElementById("chatInput").value = "Find delicious dishes under ₹250";
      document.getElementById("chatInput").focus();
    } else if (offer === "quick_chat") {
      switchView("chat");
      document.getElementById("chatInput").value = "Show me quick bites with short prep time";
      document.getElementById("chatInput").focus();
    }
  }

  function openModal(id) { document.getElementById(id).classList.remove("hidden"); }
  function closeModal(id) {
    document.getElementById(id).classList.add("hidden");
    if (id === "previewModal" && state.previewTimer) {
      clearInterval(state.previewTimer);
      state.previewTimer = null;
    }
  }
  function toggleCartDrawer(open) {
    document.getElementById("cartPanel").classList.toggle("open", open);
    document.getElementById("drawerBackdrop").classList.toggle("hidden", !open);
  }

  function clearUserState() {
    state.profile = null;
    state.cart = null;
    state.pendingPreview = null;
    state.pendingCartReplace = null;
    state.activeOrder = null;
    state.recentOrderIds = [];

    ["profileModal", "previewModal", "orderSuccessModal", "replaceCartModal", "menuModal"].forEach(closeModal);

    const filterCity = document.getElementById("filterCity");
    if (filterCity) filterCity.value = "";
    const identity = document.getElementById("profileIdentitySummary");
    if (identity) identity.classList.add("hidden");
    ["profInputName", "profInputEmail", "profInputCity", "profInputDiet", "profInputAddress"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.value = "";
    });

    renderProfile();
    renderCart();
    renderActiveOrder();
    renderMiniOrderTracker();
    renderRecentOrdersList();
    updateOrdersBadge();
  }

  async function handleNewSession() {
    const oldSessionId = state.sessionId;
    const oldToken = state.authToken;
    if (oldToken) {
      try {
        await fetch("/api/auth/logout", {
          method: "POST",
          headers: { Authorization: `Bearer ${oldToken}` },
        });
      } catch {
        // Ignore network errors during logout cleanup
      }
    }

    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(SESSION_KEY);
    localStorage.removeItem(ordersStorageKey(oldSessionId));
    state.authToken = "";
    state.sessionId = getOrCreateSessionId();
    clearUserState();

    document.getElementById("chatMessages").innerHTML = "";
    renderWelcomeMessage();
    await Promise.all([loadProfile(), loadCart(), loadSessionOrders(), loadRestaurants()]);
    toast("Signed out and started a fresh session.", "success");
  }

  // ------------------------------------------------------------------ //
  // Categories
  // ------------------------------------------------------------------ //
  function renderCategories() {
    const row = document.getElementById("categoriesRow");
    row.innerHTML = CATEGORIES.map(
      (cat) => `
      <button class="category-card" type="button" data-category="${escapeHtml(cat)}">
        <div class="category-img-wrap">
          <img src="${escapeHtml(getCuisineImage(cat))}" alt="${escapeHtml(cat)}" loading="lazy" />
        </div>
        <span class="category-name">${escapeHtml(cat)}</span>
      </button>
    `
    ).join("");
    row.querySelectorAll("[data-category]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const select = document.getElementById("filterCuisine");
        const next = select.value === btn.dataset.category ? "" : btn.dataset.category;
        select.value = next;
        state.activeMinRating = null;
        state.activeMaxPriceBand = null;
        syncCategoryHighlight();
        loadRestaurants();
      });
    });
  }

  function syncCategoryHighlight() {
    const selected = document.getElementById("filterCuisine").value;
    document.querySelectorAll(".category-card").forEach((card) => {
      card.classList.toggle("active", card.dataset.category === selected);
    });
    document.getElementById("clearCategoryBtn").classList.toggle(
      "hidden",
      !selected && !state.activeMinRating && !state.activeMaxPriceBand
    );
  }

  // ------------------------------------------------------------------ //
  // Cities & Dynamic City Not Covered Card
  // ------------------------------------------------------------------ //
  async function loadAvailableCities() {
    try {
      const data = await api("/cities");
      state.availableCities = Array.isArray(data?.cities) ? data.cities : [];
      state.availableCitiesDetail = Array.isArray(data?.details) ? data.details : [];
      renderCityControls();
      return data;
    } catch {
      return { cities: state.availableCities, details: state.availableCitiesDetail };
    }
  }

  function renderCityControls() {
    const datalist = document.getElementById("availableCitiesList");
    if (datalist) {
      datalist.innerHTML = state.availableCities
        .map((city) => `<option value="${escapeHtml(city)}"></option>`)
        .join("");
    }
    const profSelect = document.getElementById("profInputCity");
    if (profSelect) {
      const currentVal = state.profile?.city || "";
      profSelect.innerHTML =
        `<option value="">Choose your location</option>` +
        state.availableCities
          .map((city) => `<option value="${escapeHtml(city)}">${escapeHtml(city)}</option>`)
          .join("");
      profSelect.value = state.availableCities.includes(currentVal) ? currentVal : "";
    }
  }

  function createCityNotCoveredCard(cityName, citiesData, onSelectCity, onDecline) {
    const safeCity = String(cityName || "").trim();
    const list =
      Array.isArray(citiesData?.available_cities) && citiesData.available_cities.length
        ? citiesData.available_cities
        : state.availableCities;
    const details =
      Array.isArray(citiesData?.available_cities_detail) && citiesData.available_cities_detail.length
        ? citiesData.available_cities_detail
        : state.availableCitiesDetail;
    const detailMap = new Map(details.map((d) => [d.city, d]));

    const card = document.createElement("div");
    card.className = "city-uncovered-card";
    card.setAttribute("role", "status");
    card.innerHTML = `
      <div class="city-uncovered-head">
        <span class="badge badge-not-covered">City not covered</span>
      </div>
      <h3 class="city-uncovered-title">Sorry! ${escapeHtml(safeCity)} is not available yet.</h3>
      <p class="city-uncovered-msg">Currently, we don't have restaurants listed in ${escapeHtml(safeCity)}.</p>
      <p class="city-uncovered-prompt">Would you like to explore restaurants in another city?</p>
      <div class="city-uncovered-actions" data-consent-actions>
        <button class="btn btn-primary btn-sm" type="button" data-consent-yes>Yes, show available cities</button>
        <button class="btn btn-ghost btn-sm" type="button" data-consent-no>No, thanks</button>
      </div>
      <div class="city-choice-grid hidden" data-city-choices>
        ${list
          .map((city) => {
            const info = detailMap.get(city);
            const countText = info ? `<span class="city-choice-count">(${escapeHtml(info.open_restaurants)} open)</span>` : "";
            return `<button class="city-choice-btn" type="button" data-choose-city="${escapeHtml(city)}">${escapeHtml(city)} ${countText}</button>`;
          })
          .join("")}
      </div>
      <p class="city-declined-note hidden" data-declined-note>Okay — no other city search was performed. Your saved profile and filters are unchanged.</p>
    `;

    const actionsEl = card.querySelector("[data-consent-actions]");
    const choicesEl = card.querySelector("[data-city-choices]");
    const declinedEl = card.querySelector("[data-declined-note]");

    card.querySelector("[data-consent-yes]").addEventListener("click", () => {
      actionsEl.classList.add("hidden");
      choicesEl.classList.remove("hidden");
    });
    card.querySelector("[data-consent-no]").addEventListener("click", () => {
      actionsEl.classList.add("hidden");
      choicesEl.classList.add("hidden");
      declinedEl.classList.remove("hidden");
      if (typeof onDecline === "function") onDecline();
    });
    card.querySelectorAll("[data-choose-city]").forEach((btn) => {
      btn.addEventListener("click", () => {
        choicesEl.querySelectorAll("button").forEach((b) => { b.disabled = true; });
        if (typeof onSelectCity === "function") onSelectCity(btn.dataset.chooseCity);
      });
    });

    return card;
  }

  // ------------------------------------------------------------------ //
  // Status & Profile
  // ------------------------------------------------------------------ //
  async function loadLlmStatus() {
    const banner = document.getElementById("groqBanner");
    try {
      const status = await api("/llm/status");
      state.llm = status;
      if (banner) banner.classList.toggle("hidden", Boolean(status.configured));
    } catch {
      if (banner) banner.classList.remove("hidden");
    }
  }

  async function loadProfile() {
    const reqSession = state.sessionId;
    const prof = await api(`/sessions/${encodeURIComponent(reqSession)}/profile`);
    if (state.sessionId !== reqSession) return null;
    state.profile = prof;
    renderProfile();
    renderCityControls();
    return prof;
  }

  function renderProfile() {
    const p = state.profile || {};
    const city = p.city ? p.city : "Choose your location";
    const diet = p.diet ? DIET_LABELS[p.diet] || p.diet : "All cuisines";
    const restrictions =
      p.allergens && p.allergens.length
        ? `No ${p.allergens.join(", ")}`
        : "No food restrictions";

    document.getElementById("headerCityLabel").textContent = city;
    document.getElementById("headerLocationBtn").classList.toggle("has-city", Boolean(p.city));
    document.getElementById("heroPrefSummary").textContent = `${diet} · ${restrictions}`;

    const nameRow = document.getElementById("profNameRow");
    if (p.display_name) {
      document.getElementById("profName").textContent = p.display_name;
      nameRow.classList.remove("hidden");
    } else {
      document.getElementById("profName").textContent = "";
      nameRow.classList.add("hidden");
    }

    const emailRow = document.getElementById("profEmailRow");
    if (p.email) {
      document.getElementById("profEmail").textContent = p.email;
      emailRow.classList.remove("hidden");
    } else {
      document.getElementById("profEmail").textContent = "";
      emailRow.classList.add("hidden");
    }

    document.getElementById("profCity").textContent = city;
    document.getElementById("profDiet").textContent = diet;

    const addrRow = document.getElementById("profAddressRow");
    if (p.delivery_address) {
      const addrEl = document.getElementById("profAddress");
      addrEl.textContent = p.delivery_address;
      addrEl.title = p.delivery_address;
      addrRow.classList.remove("hidden");
    } else {
      const addrEl = document.getElementById("profAddress");
      addrEl.textContent = "";
      addrEl.title = "";
      addrRow.classList.add("hidden");
    }
  }

  function populateProfileForm(p) {
    renderCityControls();

    const identity = document.getElementById("profileIdentitySummary");
    const nameEl = document.getElementById("profileIdentityName");
    const emailEl = document.getElementById("profileIdentityEmail");
    if (p.display_name || p.email) {
      nameEl.textContent = p.display_name || p.email;
      if (p.display_name && p.email) {
        emailEl.textContent = p.email;
        emailEl.classList.remove("hidden");
      } else {
        emailEl.textContent = "";
        emailEl.classList.add("hidden");
      }
      identity.classList.remove("hidden");
    } else {
      nameEl.textContent = "";
      emailEl.textContent = "";
      identity.classList.add("hidden");
    }

    document.getElementById("profInputName").value = p.display_name || "";
    document.getElementById("profInputEmail").value = p.email || "";
    document.getElementById("profInputCity").value = p.city && state.availableCities.includes(p.city) ? p.city : "";
    document.getElementById("profInputDiet").value = p.diet === "egg" ? "eggetarian" : p.diet || "";
    document.getElementById("profInputAddress").value = p.delivery_address || "";
  }

  async function openProfileModal() {
    const reqSession = state.sessionId;
    try {
      const fresh = await loadProfile();
      if (state.sessionId !== reqSession || !fresh) return;
      populateProfileForm(fresh);
      openModal("profileModal");
    } catch (err) {
      toast(friendlyErrorMessage(err), "error");
    }
  }

  async function handleSaveProfile(e) {
    e.preventDefault();
    const reqSession = state.sessionId;
    const dietVal = document.getElementById("profInputDiet").value;
    // Intentionally omit allergens and budget so saved server-side restrictions remain intact.
    const payload = {
      display_name: document.getElementById("profInputName").value.trim() || null,
      email: document.getElementById("profInputEmail").value.trim() || null,
      city: document.getElementById("profInputCity").value || null,
      diet: dietVal === "" ? null : dietVal,
      delivery_address: document.getElementById("profInputAddress").value.trim() || null,
    };
    try {
      const saved = await api(`/sessions/${encodeURIComponent(reqSession)}/profile`, {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      if (state.sessionId !== reqSession) return;
      state.profile = saved;
      renderProfile();
      document.getElementById("filterCity").value = state.profile.city || "";
      await Promise.all([loadCart(), loadRestaurants()]);
      closeModal("profileModal");
      toast("Profile & preferences saved!", "success");
    } catch (err) {
      toast(friendlyErrorMessage(err), "error");
    }
  }

  // ------------------------------------------------------------------ //
  // Restaurant & Dish Cards
  // ------------------------------------------------------------------ //
  function buildDishCardHtml(d) {
    const vegClass = d.veg_type === "veg" ? "badge-veg" : d.veg_type === "egg" ? "badge-egg" : "badge-nonveg";
    const vegText = d.veg_type === "veg" ? "Veg" : d.veg_type === "egg" ? "Egg" : "Non-Veg";
    const allergens = (d.allergens || [])
      .map((a) => `<span class="badge badge-allergen">Contains ${escapeHtml(a)}</span>`)
      .join("");
    const ratingClass = Number(d.rating) < 3.8 ? "rating-chip mid" : "rating-chip";
    return `
      <article class="dish-card">
        <div class="dish-card-top">
          <div>
            <div class="dish-name">${escapeHtml(d.name)}</div>
            <div class="muted small">${escapeHtml(d.restaurant_name || "")}</div>
          </div>
          <span class="${ratingClass}">★ ${escapeHtml(d.rating)}</span>
        </div>
        <div class="badges-row">
          <span class="badge ${vegClass}">${vegText}</span>
          ${d.jain_friendly ? `<span class="badge badge-jain">Jain</span>` : ""}
          <span class="badge badge-neutral">${escapeHtml(spiceLabel(d.spice_level))}</span>
          <span class="badge badge-neutral">${escapeHtml(d.prep_minutes)} min</span>
          ${allergens}
        </div>
        <div class="dish-card-foot">
          <span class="price">${formatINR(d.price)}</span>
          <button class="btn btn-primary btn-sm" type="button" data-add-dish="${escapeHtml(d.id)}">+ Add</button>
        </div>
      </article>
    `;
  }

  function buildRestaurantCardHtml(r) {
    const ratingClass = Number(r.rating) < 3.8 ? "rating-chip mid" : "rating-chip";
    const priceBand = "₹".repeat(Math.max(1, Math.min(4, Number(r.price_band || 1))));
    const imgSrc = getCuisineImage(r.cuisine);
    const priceText = r.min_price != null ? `From ${formatINR(r.min_price)}` : priceBand;
    const etaText = r.estimated_delivery_minutes != null ? `${r.estimated_delivery_minutes} min` : r.open_hours;
    return `
      <article class="rest-card" data-open-menu="${escapeHtml(r.id)}">
        <div class="rest-media">
          <img src="${escapeHtml(imgSrc)}" alt="${escapeHtml(r.cuisine)} food at ${escapeHtml(r.name)}" loading="lazy" />
          <div class="rest-media-scrim"></div>
          <span class="rest-status-overlay ${r.is_open ? "" : "closed"}">${r.is_open ? "Open now" : "Closed"}</span>
          <span class="rest-price-overlay">${escapeHtml(priceText)}</span>
        </div>
        <div class="rest-body">
          <div class="rest-card-top">
            <div class="rest-name">${escapeHtml(r.name)}</div>
            <span class="${ratingClass}">★ ${escapeHtml(r.rating)}</span>
          </div>
          <div class="rest-sub">${escapeHtml(r.cuisine)} · ${escapeHtml(r.city)}</div>
          <div class="rest-meta-row">
            <span>${escapeHtml(etaText)}</span>
            <span class="muted">${escapeHtml(priceBand)}</span>
          </div>
        </div>
      </article>
    `;
  }

  // ------------------------------------------------------------------ //
  // Explore Restaurants & Live Menu Modal
  // ------------------------------------------------------------------ //
  async function loadRestaurants() {
    const params = new URLSearchParams();
    const city = document.getElementById("filterCity").value.trim();
    const cuisine = document.getElementById("filterCuisine").value;
    const q = document.getElementById("filterQuery").value.trim();
    const onlyOpen = document.getElementById("filterOpenOnly").checked;

    if (city) params.set("city", city);
    if (cuisine) params.set("cuisine", cuisine);
    if (q) params.set("q", q);
    if (state.activeMinRating != null) params.set("min_rating", String(state.activeMinRating));
    if (state.activeMaxPriceBand != null) params.set("max_price_band", String(state.activeMaxPriceBand));
    params.set("only_open", onlyOpen ? "true" : "false");
    params.set("limit", "40");

    syncCategoryHighlight();

    const grid = document.getElementById("restaurantsGrid");
    const meta = document.getElementById("exploreMeta");
    grid.innerHTML = `<div class="muted">Finding great restaurants…</div>`;

    try {
      const list = await api(`/restaurants?${params.toString()}`);
      state.restaurants = list;
      if (city && list.length === 0) {
        const citiesData = await loadAvailableCities();
        const coveredSet = new Set((citiesData.cities || []).map((c) => c.trim().toLowerCase()));
        if (!coveredSet.has(city.toLowerCase())) {
          meta.textContent = `0 restaurants listed in ${city}`;
          grid.innerHTML = "";
          const wrap = document.createElement("div");
          wrap.style.gridColumn = "1 / -1";
          const card = createCityNotCoveredCard(
            city,
            { available_cities: citiesData.cities || [], available_cities_detail: citiesData.details || [] },
            (chosenCity) => {
              document.getElementById("filterCity").value = chosenCity;
              loadRestaurants();
            },
            () => {
              toast("No other city search performed. Your preferences are unchanged.");
            }
          );
          wrap.appendChild(card);
          grid.appendChild(wrap);
          return;
        }
      }
      meta.textContent = `Showing ${list.length} restaurant${list.length === 1 ? "" : "s"}`;
      if (list.length === 0) {
        grid.innerHTML = `<div class="card" style="padding:26px;grid-column:1/-1;text-align:center;">No restaurants matched those filters. Try clearing a filter.</div>`;
        return;
      }
      grid.innerHTML = list.map(buildRestaurantCardHtml).join("");
      grid.querySelectorAll("[data-open-menu]").forEach((el) => {
        el.addEventListener("click", () => openRestaurantMenu(el.dataset.openMenu));
      });
    } catch (err) {
      grid.innerHTML = `<div class="warn-box">${escapeHtml(friendlyErrorMessage(err))}</div>`;
    }
  }

  async function openRestaurantMenu(restaurantId) {
    const params = new URLSearchParams({ limit: "50" });
    if (state.profile?.diet) params.set("diet", state.profile.diet);
    if (state.profile?.allergens?.length) params.set("exclude_allergens", state.profile.allergens.join(","));
    try {
      const data = await api(`/restaurants/${encodeURIComponent(restaurantId)}/menu?${params.toString()}`);
      const r = data.restaurant;
      document.getElementById("menuModalTitle").textContent = r.name;
      document.getElementById("menuModalSubtitle").textContent =
        `${r.cuisine} · ${r.city} · Hours: ${r.open_hours} · ${data.dish_count} dish${data.dish_count === 1 ? "" : "es"} matching your preferences`;

      const banner = document.getElementById("menuModalBanner");
      if (!r.is_open) {
        banner.className = "menu-banner warn";
        banner.textContent = "This restaurant is currently closed and not accepting orders.";
      } else {
        banner.className = "menu-banner hidden";
      }

      const body = document.getElementById("menuModalBody");
      if (data.dishes.length === 0) {
        body.innerHTML = `<div class="muted" style="grid-column:1/-1;text-align:center;padding:24px;">No dishes match your current preferences at this restaurant.</div>`;
      } else {
        body.innerHTML = data.dishes.map(buildDishCardHtml).join("");
        body.querySelectorAll("[data-add-dish]").forEach((btn) => {
          btn.disabled = !r.is_open;
          btn.addEventListener("click", () => handleAddToCart(btn.dataset.addDish, 1, btn));
        });
      }
      openModal("menuModal");
    } catch (err) {
      toast(friendlyErrorMessage(err), "error");
    }
  }

  // ------------------------------------------------------------------ //
  // Chat
  // ------------------------------------------------------------------ //
  function renderWelcomeMessage() {
    const container = document.getElementById("chatMessages");
    const div = document.createElement("div");
    div.className = "msg assistant";
    div.innerHTML = `
      <div class="msg-bubble">
        <p class="chat-para">Hi there! I'm <strong>Twiggy Genie</strong>, your food ordering assistant.</p>
        <p class="chat-para">Tell me what you're craving, your spice preference, budget, or allergies — or switch to <strong>Explore</strong> to browse restaurants directly. I'll always ask before placing any order.</p>
      </div>
      <div class="msg-meta">Twiggy Genie</div>
    `;
    container.appendChild(div);
  }

  function appendUserMessage(text) {
    const container = document.getElementById("chatMessages");
    const div = document.createElement("div");
    div.className = "msg user";
    div.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div><div class="msg-meta">You</div>`;
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
  }

  function appendTypingIndicator() {
    const container = document.getElementById("chatMessages");
    const div = document.createElement("div");
    div.className = "msg assistant";
    div.id = "typingIndicator";
    div.innerHTML = `<div class="msg-bubble"><div class="typing-dots"><span></span><span></span><span></span></div></div>`;
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
  }

  function removeTypingIndicator() {
    const el = document.getElementById("typingIndicator");
    if (el) el.remove();
  }

  function appendAssistantMessage(payload) {
    const container = document.getElementById("chatMessages");
    const div = document.createElement("div");
    div.className = "msg assistant";

    const isUncoveredCity = Boolean(
      payload.city_not_covered && payload.city_not_covered.city_covered === false
    );
    const dishes = payload.recommendations?.dishes || [];
    const rests = payload.recommendations?.restaurants || [];

    const cardsHtml = isUncoveredCity
      ? ""
      : dishes.length > 0
        ? `<div class="rec-strip">${dishes.slice(0, 6).map(buildDishCardHtml).join("")}</div>`
        : rests.length > 0
          ? `<div class="rec-strip">${rests.slice(0, 4).map(buildRestaurantCardHtml).join("")}</div>`
          : "";

    const previewBtnHtml = payload.pending_confirmation
      ? `<button class="btn btn-primary btn-sm" type="button" data-open-preview="true">Review &amp; Confirm Order (${formatINR(payload.pending_confirmation.total_inr)})</button>`
      : "";

    const bubbleClass = payload.isError ? "msg-bubble error" : "msg-bubble";
    const bubbleHtml = isUncoveredCity
      ? ""
      : `<div class="${bubbleClass}">${renderFormattedMessageHtml(payload.reply)}</div>`;

    div.innerHTML = `
      ${bubbleHtml}
      <div data-city-uncovered-slot></div>
      ${cardsHtml}
      ${previewBtnHtml}
      <div class="msg-meta">Twiggy Genie</div>
    `;

    if (isUncoveredCity) {
      const slot = div.querySelector("[data-city-uncovered-slot]");
      const card = createCityNotCoveredCard(
        payload.city_not_covered.requested_city,
        payload.city_not_covered,
        (chosenCity) => {
          const input = document.getElementById("chatInput");
          input.value = `Yes, let's explore restaurants in ${chosenCity} instead. Keep my current profile and filters.`;
          document.getElementById("chatForm").requestSubmit();
        },
        () => {
          toast("No other city search performed. Your preferences are unchanged.");
        }
      );
      slot.appendChild(card);
    }

    div.querySelectorAll("[data-add-dish]").forEach((btn) => {
      btn.addEventListener("click", () => handleAddToCart(btn.dataset.addDish, 1, btn));
    });
    div.querySelectorAll("[data-open-menu]").forEach((el) => {
      el.addEventListener("click", () => openRestaurantMenu(el.dataset.openMenu));
    });
    div.querySelectorAll("[data-open-preview]").forEach((btn) => {
      btn.addEventListener("click", () => renderPreviewModal(payload.pending_confirmation));
    });

    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
  }

  async function handleChatSubmit(e) {
    e.preventDefault();
    if (state.chatRequestPending) return;
    const input = document.getElementById("chatInput");
    const sendBtn = document.getElementById("chatSendBtn");
    const text = input.value.trim();
    if (!text) return;

    state.chatRequestPending = true;
    input.value = "";
    sendBtn.disabled = true;
    appendUserMessage(text);
    appendTypingIndicator();

    try {
      const data = await api("/chat", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId, message: text }),
      });
      removeTypingIndicator();
      appendAssistantMessage(data);
      if (data.cart) { state.cart = data.cart; renderCart(); }
      if (data.profile) { state.profile = data.profile; renderProfile(); }
      if (data.order && data.order_placed) {
        state.activeOrder = data.order;
        state.pendingPreview = null;
        saveOrderId(data.order.order_id);
        renderActiveOrder();
        renderMiniOrderTracker();
        toast(`Order ${data.order.order_id} placed!`, "success");
      }
      if (data.pending_confirmation) {
        state.pendingPreview = data.pending_confirmation;
        toast("Order preview ready — please confirm to place.", "warn");
      }
    } catch (err) {
      removeTypingIndicator();
      appendAssistantMessage({ reply: friendlyErrorMessage(err), isError: true });
    } finally {
      state.chatRequestPending = false;
      sendBtn.disabled = false;
      input.focus();
    }
  }

  // ------------------------------------------------------------------ //
  // Cart
  // ------------------------------------------------------------------ //
  async function loadCart() {
    state.cart = await api(`/sessions/${encodeURIComponent(state.sessionId)}/cart`);
    renderCart();
  }

  function renderCart() {
    const cart = state.cart || { items: [], subtotal_inr: 0, item_count: 0 };
    document.getElementById("mobileCartBadge").textContent = cart.item_count || 0;
    document.getElementById("clearCartBtn").classList.toggle("hidden", !cart.items.length);

    document.getElementById("cartRestaurantMeta").textContent = cart.restaurant_name || "Empty cart";

    const warnings = document.getElementById("cartWarnings");
    const warnParts = [];
    if (cart.exceeds_budget) {
      warnParts.push(`<div class="warn-box">Subtotal ${formatINR(cart.subtotal_inr)} exceeds your budget of ${formatINR(cart.budget_inr)}.</div>`);
    }
    if (cart.requires_high_value_reconfirm) {
      warnParts.push(`<div class="warn-box high-value">Order exceeds ₹2,000. An extra confirmation step will be required.</div>`);
    }
    warnings.innerHTML = warnParts.join("");

    const itemsEl = document.getElementById("cartItemsContainer");
    if (!cart.items || cart.items.length === 0) {
      itemsEl.innerHTML = `<div class="cart-empty">Add dishes from <strong>Explore</strong> or <strong>Ask Genie</strong> to get started.</div>`;
    } else {
      itemsEl.innerHTML = cart.items
        .map(
          (item) => `
          <div class="cart-item">
            <div class="cart-item-top">
              <div>
                <div class="cart-item-title">${escapeHtml(item.name)}</div>
                <div class="muted small">${formatINR(item.unit_price)} each</div>
              </div>
              <button class="btn-link danger" type="button" data-remove-dish="${escapeHtml(item.dish_id)}">Remove</button>
            </div>
            <div class="cart-item-bottom">
              <div class="qty-stepper">
                <button type="button" data-qty-dish="${escapeHtml(item.dish_id)}" data-qty-next="${item.quantity - 1}">−</button>
                <span>${item.quantity}</span>
                <button type="button" data-qty-dish="${escapeHtml(item.dish_id)}" data-qty-next="${item.quantity + 1}">+</button>
              </div>
              <strong>${formatINR(item.line_total)}</strong>
            </div>
          </div>
        `
        )
        .join("");

      itemsEl.querySelectorAll("[data-qty-dish]").forEach((btn) => {
        btn.addEventListener("click", () => handleUpdateQty(btn.dataset.qtyDish, Number(btn.dataset.qtyNext)));
      });
      itemsEl.querySelectorAll("[data-remove-dish]").forEach((btn) => {
        btn.addEventListener("click", () => handleUpdateQty(btn.dataset.removeDish, 0));
      });
    }

    document.getElementById("cartSubtotal").textContent = formatINR(cart.subtotal_inr);
    document.getElementById("cartDeliveryFee").textContent = "₹0 · Included";
    document.getElementById("cartTotal").textContent = formatINR(cart.subtotal_inr);
    document.getElementById("previewOrderBtn").disabled = !cart.items || cart.items.length === 0;
  }

  async function handleAddToCart(dishId, quantity, triggerBtn = null) {
    if (state.cartActionInFlight) return;
    state.cartActionInFlight = true;
    const prevText = triggerBtn ? triggerBtn.textContent : "";
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.textContent = "Adding…";
    }
    try {
      state.cart = await api("/cart/add", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId, dish_id: dishId, quantity }),
      });
      renderCart();
      toast("Added to cart!", "success");
    } catch (err) {
      if (err?.code === "multiple_restaurants") {
        openReplaceCartModal({
          dishId,
          quantity,
          currentRestaurantName: err.details?.current_restaurant_name || state.cart?.restaurant_name || "your current restaurant",
          newRestaurantName: err.details?.new_restaurant_name || "the selected restaurant",
          dishName: err.details?.dish_name || "",
        });
      } else {
        toast(friendlyErrorMessage(err), "error");
      }
    } finally {
      state.cartActionInFlight = false;
      if (triggerBtn) {
        triggerBtn.disabled = false;
        triggerBtn.textContent = prevText;
      }
    }
  }

  function openReplaceCartModal(pending) {
    state.pendingCartReplace = pending;
    document.getElementById("replaceCurrentRestaurantName").textContent = pending.currentRestaurantName;
    document.getElementById("replaceNewRestaurantName").textContent = pending.newRestaurantName;
    const dishEl = document.getElementById("replaceNewDishName");
    if (pending.dishName) {
      dishEl.textContent = `${pending.quantity}× ${pending.dishName}`;
      dishEl.classList.remove("hidden");
    } else {
      dishEl.textContent = "";
      dishEl.classList.add("hidden");
    }
    document.getElementById("keepCartBtn").disabled = false;
    const confirmBtn = document.getElementById("confirmReplaceCartBtn");
    confirmBtn.disabled = false;
    confirmBtn.textContent = "Yes, Replace my cart";
    openModal("replaceCartModal");
  }

  function handleKeepExistingCart() {
    state.pendingCartReplace = null;
    closeModal("replaceCartModal");
  }

  async function handleConfirmReplaceCart() {
    const pending = state.pendingCartReplace;
    if (!pending || state.cartActionInFlight) return;

    state.cartActionInFlight = true;
    const keepBtn = document.getElementById("keepCartBtn");
    const confirmBtn = document.getElementById("confirmReplaceCartBtn");
    keepBtn.disabled = true;
    confirmBtn.disabled = true;
    confirmBtn.textContent = "Replacing…";

    try {
      state.cart = await api("/cart/replace", {
        method: "POST",
        body: JSON.stringify({
          session_id: state.sessionId,
          dish_id: pending.dishId,
          quantity: pending.quantity,
        }),
      });
      state.pendingCartReplace = null;
      closeModal("replaceCartModal");
      renderCart();
      toast(`Cart replaced with items from ${pending.newRestaurantName}!`, "success");
    } catch (err) {
      keepBtn.disabled = false;
      confirmBtn.disabled = false;
      confirmBtn.textContent = "Yes, Replace my cart";
      toast(friendlyErrorMessage(err), "error");
    } finally {
      state.cartActionInFlight = false;
    }
  }

  async function handleUpdateQty(dishId, nextQty) {
    try {
      state.cart = await api("/cart/update", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId, dish_id: dishId, quantity: Math.max(0, nextQty) }),
      });
      renderCart();
    } catch (err) {
      toast(friendlyErrorMessage(err), "error");
    }
  }

  async function handleClearCart() {
    try {
      state.cart = await api(`/sessions/${encodeURIComponent(state.sessionId)}/cart`, { method: "DELETE" });
      renderCart();
      toast("Cart cleared.");
    } catch (err) {
      toast(friendlyErrorMessage(err), "error");
    }
  }

  // ------------------------------------------------------------------ //
  // Order Preview & Confirmation
  // ------------------------------------------------------------------ //
  async function handlePreviewOrder() {
    const cart = state.cart;
    if (!cart || !cart.items || cart.items.length === 0) {
      toast("Your cart is empty. Add items before previewing an order.", "warn");
      return;
    }

    toggleCartDrawer(false);
    const savedAddress = String(state.profile?.delivery_address || "").trim();
    if (!savedAddress) {
      renderPreviewAddressStep(cart);
      return;
    }

    await requestOrderPreview(savedAddress);
  }

  async function requestOrderPreview(deliveryAddress) {
    try {
      const preview = await api("/orders/prepare", {
        method: "POST",
        body: JSON.stringify({
          session_id: state.sessionId,
          delivery_address: deliveryAddress,
        }),
      });
      state.pendingPreview = preview;
      renderPreviewModal(preview);
    } catch (err) {
      if (err?.code === "missing_address") {
        renderPreviewAddressStep(state.cart, "Please enter a delivery address to continue.");
        return;
      }
      toast(friendlyErrorMessage(err), "error");
    }
  }

  function renderPreviewAddressStep(cart, initialError = "") {
    if (state.previewTimer) {
      clearInterval(state.previewTimer);
      state.previewTimer = null;
    }
    state.pendingPreview = null;

    const body = document.getElementById("previewModalBody");
    const confirmBtn = document.getElementById("confirmPlaceOrderBtn");
    confirmBtn.disabled = true;

    const items = Array.isArray(cart?.items) ? cart.items : [];
    const subtotal = items.reduce((sum, i) => sum + Number(i.line_total || 0), 0) || Number(cart?.subtotal_inr || 0);
    const itemRows = items
      .map(
        (i) => `<div class="total-row"><span>${escapeHtml(i.quantity)}× ${escapeHtml(i.name)}</span><strong>${formatINR(i.line_total)}</strong></div>`
      )
      .join("");

    body.innerHTML = `
      <div class="order-meta-grid">
        <div class="meta-tile"><div class="label">Restaurant</div><div class="val">${escapeHtml(cart?.restaurant_name || "Selected restaurant")}</div></div>
        <div class="meta-tile"><div class="label">Items</div><div class="val">${escapeHtml(cart?.item_count || items.length)}</div></div>
      </div>
      <div class="card preview-items-card">
        ${itemRows}
        <div class="total-row"><span>Subtotal</span><span>${formatINR(subtotal)}</span></div>
        <div class="total-row"><span>Delivery charge</span><span>₹0 · Included</span></div>
        <div class="total-row grand"><span>Total</span><span>${formatINR(subtotal)}</span></div>
      </div>
      <form id="previewAddressForm" class="preview-address-box">
        <label for="previewDeliveryAddressInput">Delivery Address</label>
        <p class="muted small">Add where we should deliver this order so we can prepare your final quote and confirmation.</p>
        <div class="preview-address-row">
          <input
            id="previewDeliveryAddressInput"
            type="text"
            placeholder="e.g. Flat 4B, Street, Area, Landmark"
            maxlength="300"
            required
          />
          <button id="savePreviewAddressBtn" class="btn btn-primary btn-sm" type="submit">Continue</button>
        </div>
        <div id="previewAddressError" class="preview-address-error ${initialError ? "" : "hidden"}">${escapeHtml(initialError)}</div>
      </form>
    `;

    openModal("previewModal");

    const input = document.getElementById("previewDeliveryAddressInput");
    const form = document.getElementById("previewAddressForm");
    const errEl = document.getElementById("previewAddressError");
    const saveBtn = document.getElementById("savePreviewAddressBtn");
    setTimeout(() => input?.focus(), 40);

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const addr = input.value.trim();
      if (!addr) {
        errEl.textContent = "Please enter your delivery address.";
        errEl.classList.remove("hidden");
        input.focus();
        return;
      }
      errEl.classList.add("hidden");
      saveBtn.disabled = true;
      saveBtn.textContent = "Preparing…";
      try {
        const updatedProfile = await api(`/sessions/${encodeURIComponent(state.sessionId)}/profile`, {
          method: "PUT",
          body: JSON.stringify({ delivery_address: addr }),
        });
        state.profile = updatedProfile;
        renderProfile();
        await requestOrderPreview(addr);
      } catch (err) {
        errEl.textContent = friendlyErrorMessage(err);
        errEl.classList.remove("hidden");
        saveBtn.disabled = false;
        saveBtn.textContent = "Continue";
      }
    });
  }

  function renderPreviewModal(preview) {
    if (!preview) return;
    state.pendingPreview = preview;
    const body = document.getElementById("previewModalBody");
    const confirmBtn = document.getElementById("confirmPlaceOrderBtn");
    confirmBtn.disabled = true;

    const items = Array.isArray(preview.items) ? preview.items : [];
    const subtotal = items.reduce((sum, i) => sum + Number(i.line_total || 0), 0) || Number(preview.total_inr || 0);
    const itemRows = items
      .map(
        (i) => `<div class="total-row"><span>${escapeHtml(i.quantity)}× ${escapeHtml(i.name)}</span><strong>${formatINR(i.line_total)}</strong></div>`
      )
      .join("");

    const highValueHtml = preview.requires_high_value_reconfirm
      ? `<label class="confirm-check high-value"><input type="checkbox" id="chkHighValueConfirm" /><span>This order total (${formatINR(preview.total_inr)}) exceeds ₹${preview.high_value_threshold_inr}. I explicitly re-confirm placing this high-value order.</span></label>`
      : "";

    body.innerHTML = `
      <div class="order-meta-grid">
        <div class="meta-tile"><div class="label">Restaurant</div><div class="val">${escapeHtml(preview.restaurant_name)}</div></div>
        <div class="meta-tile"><div class="label">Estimated Delivery</div><div class="val">${escapeHtml(preview.eta_minutes)} mins</div></div>
        <div class="meta-tile"><div class="label">Reference</div><div class="val">${escapeHtml(preview.confirmation_id || preview.confirmation_token)}</div></div>
        <div class="meta-tile"><div class="label">Quote Expires In</div><div class="val" id="previewCountdown">—</div></div>
      </div>
      <div class="meta-tile"><div class="label">Delivery Address</div><div class="val">${escapeHtml(preview.delivery_address)}</div></div>
      <div class="card preview-items-card">
        ${itemRows}
        <div class="total-row"><span>Subtotal</span><span>${formatINR(subtotal)}</span></div>
        <div class="total-row"><span>Delivery charge</span><span>₹0 · Included</span></div>
        <div class="total-row grand"><span>Total</span><span>${formatINR(preview.total_inr)}</span></div>
      </div>
      ${preview.exceeds_budget ? `<div class="warn-box">Exceeds your budget of ${formatINR(preview.budget_inr)}.</div>` : ""}
      <div class="confirm-box">
        <label class="confirm-check"><input type="checkbox" id="chkExplicitConfirm" /><span>I have reviewed the restaurant, items, address, delivery time, and total, and confirm placing this order.</span></label>
        ${highValueHtml}
      </div>
    `;

    const chk1 = document.getElementById("chkExplicitConfirm");
    const chk2 = document.getElementById("chkHighValueConfirm");
    const sync = () => { confirmBtn.disabled = !(chk1.checked && (!chk2 || chk2.checked)); };
    chk1.addEventListener("change", sync);
    if (chk2) chk2.addEventListener("change", sync);

    if (state.previewTimer) clearInterval(state.previewTimer);
    const tick = () => {
      const el = document.getElementById("previewCountdown");
      if (!el || !preview.expires_at) return;
      const secs = Math.max(0, Math.floor((new Date(preview.expires_at).getTime() - Date.now()) / 1000));
      el.textContent = secs > 0 ? `${Math.floor(secs / 60)}m ${secs % 60}s` : "Expired";
      if (secs === 0) confirmBtn.disabled = true;
    };
    tick();
    state.previewTimer = setInterval(tick, 1000);
    openModal("previewModal");
  }

  async function handleConfirmOrder() {
    const p = state.pendingPreview;
    if (!p) return;
    const chk1 = document.getElementById("chkExplicitConfirm");
    const chk2 = document.getElementById("chkHighValueConfirm");
    if (!chk1?.checked || (chk2 && !chk2.checked)) return;

    const btn = document.getElementById("confirmPlaceOrderBtn");
    btn.disabled = true;
    try {
      const order = await api("/orders/confirm", {
        method: "POST",
        body: JSON.stringify({
          session_id: state.sessionId,
          confirmation_token: p.confirmation_id || p.confirmation_token,
          user_confirmed: true,
          high_value_reconfirmed: Boolean(chk2?.checked),
        }),
      });
      if (!order || !order.order_id || order.status !== "PLACED") {
        throw new Error("Order could not be confirmed. Please try again.");
      }
      state.pendingPreview = null;
      state.activeOrder = order;
      saveOrderId(order.order_id);
      closeModal("previewModal");
      await loadCart();
      renderActiveOrder();
      renderMiniOrderTracker();
      renderRecentOrdersList();
      renderOrderSuccessModal(order);
      toast(`Order ${order.order_id} placed successfully!`, "success");
    } catch (err) {
      btn.disabled = false;
      toast(friendlyErrorMessage(err), "error");
    }
  }

  function renderOrderSuccessModal(order) {
    const body = document.getElementById("orderSuccessBody");
    const items = Array.isArray(order.items) ? order.items : [];
    const itemRows = items
      .map(
        (i) => `<div class="total-row"><span>${escapeHtml(i.quantity)}× ${escapeHtml(i.dish_name || i.name)}</span><strong>${formatINR(i.line_total)}</strong></div>`
      )
      .join("");
    body.innerHTML = `
      <div class="order-success-banner">
        <span class="order-status-badge ${escapeHtml(order.status)}">${escapeHtml(order.status.replaceAll("_", " "))}</span>
        <div class="order-success-id">${escapeHtml(order.order_id)}</div>
      </div>
      <div class="order-meta-grid">
        <div class="meta-tile"><div class="label">Restaurant</div><div class="val">${escapeHtml(order.restaurant_name)}</div></div>
        <div class="meta-tile"><div class="label">Estimated Delivery</div><div class="val">${escapeHtml(order.eta_minutes)} mins</div></div>
        <div class="meta-tile"><div class="label">Delivery Address</div><div class="val">${escapeHtml(order.delivery_address)}</div></div>
      </div>
      <div class="card preview-items-card">
        ${itemRows}
        <div class="total-row"><span>Delivery charge</span><span>₹0 · Included</span></div>
        <div class="total-row grand"><span>Total</span><span>${formatINR(order.total_inr)}</span></div>
      </div>
    `;
    openModal("orderSuccessModal");
  }

  // ------------------------------------------------------------------ //
  // Orders
  // ------------------------------------------------------------------ //
  function updateOrdersBadge() {
    const badge = document.getElementById("navOrdersCount");
    const n = state.recentOrderIds.length;
    badge.textContent = n;
    badge.classList.toggle("hidden", n === 0);
  }

  async function loadSessionOrders() {
    const reqSession = state.sessionId;
    try {
      const orders = await api(`/sessions/${encodeURIComponent(reqSession)}/orders`);
      if (state.sessionId !== reqSession) return;
      if (Array.isArray(orders) && orders.length > 0) {
        state.recentOrderIds = orders.map((o) => o.order_id);
        localStorage.setItem(ordersStorageKey(reqSession), JSON.stringify(state.recentOrderIds));
        state.activeOrder = orders[0];
      } else {
        state.recentOrderIds = [];
        state.activeOrder = null;
        localStorage.removeItem(ordersStorageKey(reqSession));
      }
      updateOrdersBadge();
      renderActiveOrder();
      renderMiniOrderTracker();
      renderRecentOrdersList();
    } catch {
      // Keep UI clean if orders lookup fails
    }
  }

  async function fetchAndRenderOrder(orderId, { silent = false } = {}) {
    try {
      const order = await api(`/orders/${encodeURIComponent(orderId)}?session_id=${encodeURIComponent(state.sessionId)}`);
      state.activeOrder = order;
      saveOrderId(order.order_id);
      renderActiveOrder();
      renderMiniOrderTracker();
      renderRecentOrdersList();
    } catch (err) {
      if (!silent) toast(friendlyErrorMessage(err), "error");
    }
  }

  function renderMiniOrderTracker() {
    const el = document.getElementById("miniOrderTracker");
    const o = state.activeOrder;
    if (!o) { el.classList.add("hidden"); return; }
    el.classList.remove("hidden");
    el.innerHTML = `
      <div class="card-head">
        <h3>Latest Order</h3>
        <span class="order-status-badge ${escapeHtml(o.status)}">${escapeHtml(o.status.replaceAll("_", " "))}</span>
      </div>
      <div style="font-weight:700;">${escapeHtml(o.order_id)}</div>
      <div class="muted small">${escapeHtml(o.restaurant_name)} · ${formatINR(o.total_inr)} · ${escapeHtml(o.eta_minutes)} min</div>
    `;
    el.onclick = () => switchView("orders");
  }

  function renderActiveOrder() {
    const container = document.getElementById("activeOrderContainer");
    const o = state.activeOrder;
    if (!o) {
      container.innerHTML = `<div class="card" style="padding:28px;text-align:center;color:var(--text-muted);">No active order selected yet. Place an order or enter your Order ID above to track it live.</div>`;
      return;
    }

    const curIdx = LIFECYCLE_STEPS.indexOf(o.status);
    const stepsHtml =
      o.status === "CANCELLED"
        ? `<div class="warn-box" style="background:var(--danger-soft);border-color:#fecaca;color:var(--danger);margin:12px 0;">This order has been cancelled.</div>`
        : `<div class="lifecycle-steps">${LIFECYCLE_STEPS.map((st, idx) => {
            const cls = idx < curIdx ? "done" : idx === curIdx ? "current" : "";
            return `<div class="lifecycle-step ${cls}">${st.replaceAll("_", " ")}</div>`;
          }).join("")}</div>`;

    const itemsHtml = (o.items || [])
      .map((i) => `<div class="total-row"><span>${i.quantity}× ${escapeHtml(i.dish_name)}</span><strong>${formatINR(i.line_total)}</strong></div>`)
      .join("");
    const historyHtml = (o.status_history || [])
      .map((ev) => `<div class="timeline-item"><span><strong>${escapeHtml(ev.to_status.replaceAll("_", " "))}</strong> — ${escapeHtml(ev.note || "")}</span><span>${escapeHtml(new Date(ev.created_at).toLocaleTimeString())}</span></div>`)
      .join("");
    const canAdvance = o.status !== "DELIVERED" && o.status !== "CANCELLED";

    container.innerHTML = `
      <div class="card order-card">
        <div class="order-head">
          <div>
            <div class="muted small">Order ID</div>
            <h2 style="margin:2px 0 0;font-size:18px;">${escapeHtml(o.order_id)}</h2>
          </div>
          <span class="order-status-badge ${escapeHtml(o.status)}">${escapeHtml(o.status.replaceAll("_", " "))}</span>
        </div>
        ${stepsHtml}
        <div class="order-meta-grid">
          <div class="meta-tile"><div class="label">Restaurant</div><div class="val">${escapeHtml(o.restaurant_name)}</div></div>
          <div class="meta-tile"><div class="label">Total</div><div class="val">${formatINR(o.total_inr)}</div></div>
          <div class="meta-tile"><div class="label">Estimated Delivery</div><div class="val">${escapeHtml(o.eta_minutes)} mins</div></div>
          <div class="meta-tile"><div class="label">Address</div><div class="val">${escapeHtml(o.delivery_address)}</div></div>
        </div>
        <div class="card" style="padding:12px;display:flex;flex-direction:column;gap:6px;background:#fcfaf7;">${itemsHtml}</div>
        <div class="order-actions">
          <button id="refreshOrderBtn" class="btn btn-secondary" type="button">Refresh Status</button>
          ${canAdvance ? `<button id="advanceOrderBtn" class="btn btn-primary" type="button">Update Status</button>` : ""}
          <button id="cancelOrderBtn" class="btn btn-danger" type="button" ${o.can_cancel ? "" : "disabled"}>${o.can_cancel ? "Cancel Order" : "Cancellation Closed"}</button>
        </div>
        <div class="timeline">${historyHtml}</div>
      </div>
    `;

    document.getElementById("refreshOrderBtn").addEventListener("click", () => fetchAndRenderOrder(o.order_id));
    if (canAdvance) {
      document.getElementById("advanceOrderBtn").addEventListener("click", async () => {
        try {
          state.activeOrder = await api(`/orders/${encodeURIComponent(o.order_id)}/advance`, { method: "POST", body: JSON.stringify({}) });
          renderActiveOrder();
          renderMiniOrderTracker();
          toast(`Order updated to ${state.activeOrder.status.replaceAll("_", " ")}.`, "success");
        } catch (err) { toast(friendlyErrorMessage(err), "error"); }
      });
    }
    document.getElementById("cancelOrderBtn").addEventListener("click", async () => {
      try {
        state.activeOrder = await api(`/orders/${encodeURIComponent(o.order_id)}/cancel`, {
          method: "POST",
          body: JSON.stringify({ session_id: state.sessionId, reason: "Cancelled by customer." }),
        });
        renderActiveOrder();
        renderMiniOrderTracker();
        toast(`Order ${o.order_id} cancelled.`, "warn");
      } catch (err) { toast(friendlyErrorMessage(err), "error"); }
    });
  }

  function renderRecentOrdersList() {
    const sec = document.getElementById("recentOrdersSection");
    if (state.recentOrderIds.length === 0) { sec.innerHTML = ""; return; }
    sec.innerHTML = `
      <h3 style="margin:0 0 10px;font-size:13px;text-transform:uppercase;color:var(--text-muted);letter-spacing:0.04em;">My Orders</h3>
      <div class="recent-orders-grid">
        ${state.recentOrderIds
          .map((oid) => `<button class="card recent-order-pill" type="button" data-pick-order="${escapeHtml(oid)}"><strong>${escapeHtml(oid)}</strong><span class="muted small">Tap to track</span></button>`)
          .join("")}
      </div>
    `;
    sec.querySelectorAll("[data-pick-order]").forEach((btn) => {
      btn.addEventListener("click", () => fetchAndRenderOrder(btn.dataset.pickOrder));
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();

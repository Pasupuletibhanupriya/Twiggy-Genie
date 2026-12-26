(() => {
  "use strict";

  const SESSION_KEY = "twiggy_genie_session_id";
  const ORDERS_KEY = "twiggy_genie_order_ids";
  const LIFECYCLE_STEPS = ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"];

  const DIET_LABELS = {
    veg: "Vegetarian",
    jain: "Jain",
    egg: "Eggetarian",
    eggetarian: "Eggetarian",
    nonveg: "Non-Veg",
  };

  const state = {
    sessionId: getOrCreateSessionId(),
    profile: null,
    cart: null,
    llm: { provider: "groq", configured: false, model: "" },
    restaurants: [],
    pendingPreview: null,
    activeOrder: null,
    recentOrderIds: loadOrderIds(),
    previewTimer: null,
  };

  function getOrCreateSessionId() {
    let id = localStorage.getItem(SESSION_KEY);
    if (!id) {
      id = "web-" + Math.random().toString(36).slice(2, 10) + "-" + Date.now().toString(36);
      localStorage.setItem(SESSION_KEY, id);
    }
    return id;
  }

  function loadOrderIds() {
    try {
      const raw = JSON.parse(localStorage.getItem(ORDERS_KEY) || "[]");
      return Array.isArray(raw) ? raw : [];
    } catch {
      return [];
    }
  }

  function saveOrderId(orderId) {
    state.recentOrderIds = [orderId, ...state.recentOrderIds.filter((x) => x !== orderId)].slice(0, 12);
    localStorage.setItem(ORDERS_KEY, JSON.stringify(state.recentOrderIds));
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
    if (n <= 0) return "No spice (0/5)";
    return "🌶".repeat(Math.min(n, 5)) + ` (${n}/5)`;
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
    }, 3400);
  }

  async function api(path, options = {}) {
    const resp = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const text = await resp.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = { message: text };
    }
    if (!resp.ok) {
      const detail = data?.detail;
      const msg =
        (typeof detail === "object" && detail?.message) ||
        (typeof detail === "string" && detail) ||
        data?.message ||
        `Request failed (${resp.status})`;
      const code = typeof detail === "object" ? detail?.code : null;
      const err = new Error(msg);
      err.code = code;
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  // ------------------------------------------------------------------ //
  // Initialization & Navigation
  // ------------------------------------------------------------------ //
  async function init() {
    document.getElementById("sessionIdDisplay").textContent = state.sessionId;
    bindEvents();
    renderWelcomeMessage();
    updateOrdersBadge();

    await Promise.all([loadLlmStatus(), loadProfile(), loadCart()]);

    // Pre-populate Explore filter with user's city if set
    const filterCity = document.getElementById("filterCity");
    if (state.profile?.city) filterCity.value = state.profile.city;
    await loadRestaurants();

    // If user already had a recent order, load its live state silently
    if (state.recentOrderIds.length > 0) {
      try {
        await fetchAndRenderOrder(state.recentOrderIds[0], { silent: true });
      } catch {
        // Ignore stale IDs from previous databases
      }
    }
  }

  function bindEvents() {
    // View switching
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    // Modals close
    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => closeModal(btn.dataset.closeModal));
    });
    document.querySelectorAll(".modal").forEach((modal) => {
      modal.addEventListener("click", (e) => {
        if (e.target === modal) closeModal(modal.id);
      });
    });

    // Profile
    document.getElementById("headerProfileBtn").addEventListener("click", openProfileModal);
    document.getElementById("editProfileBtn").addEventListener("click", openProfileModal);
    document.getElementById("profileForm").addEventListener("submit", handleSaveProfile);
    document.getElementById("newSessionBtn").addEventListener("click", handleNewSession);

    // Chat
    document.getElementById("chatForm").addEventListener("submit", handleChatSubmit);
    document.getElementById("clearChatBtn").addEventListener("click", () => {
      document.getElementById("chatMessages").innerHTML = "";
      renderWelcomeMessage();
      toast("Chat view cleared. Session memory stays intact until you start a New session.");
    });
    document.getElementById("promptChips").addEventListener("click", (e) => {
      const chip = e.target.closest("[data-prompt]");
      if (!chip) return;
      const input = document.getElementById("chatInput");
      input.value = chip.dataset.prompt;
      input.focus();
    });

    // Explore filters
    document.getElementById("applyFiltersBtn").addEventListener("click", loadRestaurants);
    document.getElementById("filterCity").addEventListener("change", loadRestaurants);
    document.getElementById("filterCuisine").addEventListener("change", loadRestaurants);
    document.getElementById("filterOpenOnly").addEventListener("change", loadRestaurants);
    document.getElementById("filterQuery").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        loadRestaurants();
      }
    });

    // Cart
    document.getElementById("clearCartBtn").addEventListener("click", handleClearCart);
    document.getElementById("previewOrderBtn").addEventListener("click", handlePreviewOrder);
    document.getElementById("confirmPlaceOrderBtn").addEventListener("click", handleConfirmOrder);

    // Mobile drawer
    document.getElementById("mobileCartBtn").addEventListener("click", () => toggleCartDrawer(true));
    document.getElementById("closeCartDrawerBtn").addEventListener("click", () => toggleCartDrawer(false));
    document.getElementById("drawerBackdrop").addEventListener("click", () => toggleCartDrawer(false));

    // Orders lookup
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
  }

  function openModal(id) {
    document.getElementById(id).classList.remove("hidden");
  }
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

  function handleNewSession() {
    localStorage.removeItem(SESSION_KEY);
    state.sessionId = getOrCreateSessionId();
    state.pendingPreview = null;
    state.activeOrder = null;
    document.getElementById("sessionIdDisplay").textContent = state.sessionId;
    document.getElementById("chatMessages").innerHTML = "";
    renderWelcomeMessage();
    Promise.all([loadProfile(), loadCart()]);
    toast("Started a fresh session.", "success");
  }

  // ------------------------------------------------------------------ //
  // LLM Status & Profile
  // ------------------------------------------------------------------ //
  async function loadLlmStatus() {
    const pill = document.getElementById("llmStatusPill");
    const label = document.getElementById("llmStatusText");
    const banner = document.getElementById("groqBanner");
    try {
      const status = await api("/llm/status");
      state.llm = status;
      if (status.configured) {
        pill.className = "llm-pill ready";
        label.textContent = `Groq · ${status.model}`;
        banner.classList.add("hidden");
      } else {
        pill.className = "llm-pill unconfigured";
        label.textContent = "Groq key needed";
        banner.classList.remove("hidden");
      }
    } catch {
      pill.className = "llm-pill unconfigured";
      label.textContent = "LLM offline";
    }
  }

  async function loadProfile() {
    const profile = await api(`/sessions/${encodeURIComponent(state.sessionId)}/profile`);
    state.profile = profile;
    renderProfile();
  }

  function renderProfile() {
    const p = state.profile || {};
    const city = p.city || "City not set";
    const diet = p.diet ? DIET_LABELS[p.diet] || p.diet : "Any";
    const allergens = p.allergens && p.allergens.length ? p.allergens.join(", ") : "None";
    const budget = p.budget != null ? formatINR(p.budget) : "Not set";
    const addr = p.delivery_address || "Not set";

    document.getElementById("headerCityLabel").textContent = city;
    document.getElementById("headerDietLabel").textContent = diet;
    document.getElementById("headerAllergenLabel").textContent =
      p.allergens && p.allergens.length ? `No ${p.allergens.join(", ")}` : "No allergies";

    document.getElementById("profCity").textContent = city;
    document.getElementById("profDiet").textContent = diet;
    document.getElementById("profAllergens").textContent = allergens;
    document.getElementById("profBudget").textContent = budget;
    document.getElementById("profAddress").textContent = addr;
    document.getElementById("profAddress").title = addr;
  }

  function openProfileModal() {
    const p = state.profile || {};
    document.getElementById("profInputCity").value = p.city || "";
    document.getElementById("profInputDiet").value = p.diet === "egg" ? "eggetarian" : p.diet || "veg";
    document.getElementById("profInputBudget").value = p.budget != null ? p.budget : "";
    document.getElementById("profInputAddress").value = p.delivery_address || "";
    const selected = new Set(p.allergens || []);
    document.querySelectorAll("#allergenCheckboxes input[type='checkbox']").forEach((cb) => {
      cb.checked = selected.has(cb.value);
    });
    openModal("profileModal");
  }

  async function handleSaveProfile(e) {
    e.preventDefault();
    const allergens = Array.from(
      document.querySelectorAll("#allergenCheckboxes input[type='checkbox']:checked")
    ).map((cb) => cb.value);
    const budgetRaw = document.getElementById("profInputBudget").value.trim();
    const payload = {
      city: document.getElementById("profInputCity").value,
      diet: document.getElementById("profInputDiet").value,
      allergens,
      budget: budgetRaw === "" ? null : Number(budgetRaw),
      delivery_address: document.getElementById("profInputAddress").value.trim() || null,
    };
    try {
      state.profile = await api(`/sessions/${encodeURIComponent(state.sessionId)}/profile`, {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      renderProfile();
      await loadCart();
      closeModal("profileModal");
      toast("Safety profile updated and enforced on backend.", "success");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------ //
  // Chat (Groq-powered /chat)
  // ------------------------------------------------------------------ //
  function renderWelcomeMessage() {
    const container = document.getElementById("chatMessages");
    const div = document.createElement("div");
    div.className = "msg assistant";
    div.innerHTML = `
      <div class="msg-bubble">Namaste! I'm <strong>Twiggy Genie</strong>, your safety-first food assistant.\n\nTell me what you're craving, your budget, spice preference, or allergies — or switch to <strong>Explore Menu</strong> to browse real restaurants and menus directly. I will always ask before placing any order.</div>
      <div class="msg-meta">Twiggy Genie · Backend-grounded assistant</div>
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

  function buildToolTraceHtml(toolCalls) {
    if (!toolCalls || toolCalls.length === 0) return "";
    const rows = toolCalls
      .map((tc) => {
        const badgeClass = tc.ok ? "ok" : "err";
        const badgeText = tc.ok ? "OK" : escapeHtml(tc.error_code || "ERROR");
        return `
          <div class="trace-row">
            <div><strong>${escapeHtml(tc.tool)}</strong>(${escapeHtml(JSON.stringify(tc.arguments || {}))})</div>
            <span class="trace-badge ${badgeClass}">${badgeText}</span>
          </div>
        `;
      })
      .join("");
    return `
      <details class="tool-trace" open>
        <summary>
          <span>Executed ${toolCalls.length} backend MCP tool${toolCalls.length === 1 ? "" : "s"}</span>
        </summary>
        <div class="tool-trace-list">${rows}</div>
      </details>
    `;
  }

  function buildDishCardHtml(d) {
    const vegClass = d.veg_type === "veg" ? "badge-veg" : d.veg_type === "egg" ? "badge-egg" : "badge-nonveg";
    const vegText = d.veg_type === "veg" ? "Veg" : d.veg_type === "egg" ? "Egg" : "Non-Veg";
    const allergens = (d.allergens || [])
      .map((a) => `<span class="badge badge-allergen">⚠ ${escapeHtml(a)}</span>`)
      .join("");
    const ratingClass = Number(d.rating) < 3.8 ? "rating-chip mid" : "rating-chip";
    return `
      <article class="dish-card">
        <div class="dish-card-top">
          <div>
            <div class="dish-name">${escapeHtml(d.name)}</div>
            <div class="muted small">${escapeHtml(d.restaurant_name || d.restaurant_id)} · <span class="mono-id">${escapeHtml(d.id)}</span></div>
          </div>
          <span class="${ratingClass}">★ ${escapeHtml(d.rating)}</span>
        </div>
        <div class="badges-row">
          <span class="badge ${vegClass}">${vegText}</span>
          ${d.jain_friendly ? `<span class="badge badge-jain">Jain</span>` : ""}
          <span class="badge badge-neutral">${escapeHtml(spiceLabel(d.spice_level))}</span>
          <span class="badge badge-neutral">⏱ ${escapeHtml(d.prep_minutes)}m</span>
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
    return `
      <article class="rest-card">
        <div class="rest-card-top">
          <div>
            <div class="rest-name">${escapeHtml(r.name)}</div>
            <div class="muted small">${escapeHtml(r.cuisine)} · ${escapeHtml(r.city)} · <span class="mono-id">${escapeHtml(r.id)}</span></div>
          </div>
          <span class="${ratingClass}">★ ${escapeHtml(r.rating)}</span>
        </div>
        <p class="rest-desc">${escapeHtml(r.description)}</p>
        <div class="badges-row">
          ${r.is_open ? `<span class="badge badge-veg">Open · ${escapeHtml(r.open_hours)}</span>` : `<span class="badge badge-closed">Closed</span>`}
          <span class="badge badge-neutral">${priceBand}</span>
          ${r.description_flagged_as_injection ? `<span class="badge badge-guard" title="Prompt-injection text neutralized by backend">🛡 Guarded</span>` : ""}
        </div>
        <div class="rest-card-foot">
          <span class="muted small mono-id">${escapeHtml(r.id)}</span>
          <button class="btn btn-secondary btn-sm" type="button" data-open-menu="${escapeHtml(r.id)}">View Menu</button>
        </div>
      </article>
    `;
  }

  function appendAssistantMessage(payload) {
    const container = document.getElementById("chatMessages");
    const div = document.createElement("div");
    div.className = "msg assistant";

    const traceHtml = buildToolTraceHtml(payload.tool_calls);
    const dishes = payload.recommendations?.dishes || [];
    const rests = payload.recommendations?.restaurants || [];

    const cardsHtml =
      dishes.length > 0
        ? `<div class="rec-strip">${dishes.slice(0, 6).map(buildDishCardHtml).join("")}</div>`
        : rests.length > 0
          ? `<div class="rec-strip">${rests.slice(0, 4).map(buildRestaurantCardHtml).join("")}</div>`
          : "";

    const previewBtnHtml = payload.pending_confirmation
      ? `<button class="btn btn-primary btn-sm" type="button" data-open-preview="true">Review &amp; Confirm Order (${formatINR(payload.pending_confirmation.total_inr)})</button>`
      : "";

    const bubbleClass = payload.isError ? "msg-bubble error" : "msg-bubble";
    const metaText = payload.llm?.model ? `Groq · ${payload.llm.model}` : "Twiggy Genie";

    div.innerHTML = `
      ${traceHtml}
      <div class="${bubbleClass}">${escapeHtml(payload.reply)}</div>
      ${cardsHtml}
      ${previewBtnHtml}
      <div class="msg-meta">${escapeHtml(metaText)}</div>
    `;

    // Wire dynamic buttons inside message
    div.querySelectorAll("[data-add-dish]").forEach((btn) => {
      btn.addEventListener("click", () => handleAddToCart(btn.dataset.addDish, 1));
    });
    div.querySelectorAll("[data-open-menu]").forEach((btn) => {
      btn.addEventListener("click", () => openRestaurantMenu(btn.dataset.openMenu));
    });
    div.querySelectorAll("[data-open-preview]").forEach((btn) => {
      btn.addEventListener("click", () => renderPreviewModal(payload.pending_confirmation));
    });

    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
  }

  async function handleChatSubmit(e) {
    e.preventDefault();
    const input = document.getElementById("chatInput");
    const sendBtn = document.getElementById("chatSendBtn");
    const text = input.value.trim();
    if (!text) return;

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
      if (data.cart) {
        state.cart = data.cart;
        renderCart();
      }
      if (data.profile) {
        state.profile = data.profile;
        renderProfile();
      }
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
        toast("Order preview ready — explicit confirmation required.", "warn");
      }
    } catch (err) {
      removeTypingIndicator();
      appendAssistantMessage({
        reply:
          err.code === "groq_not_configured"
            ? "Groq API key is not configured yet on the backend. Add your rotated GROQ_API_KEY to .env and restart Uvicorn, or browse Explore Menu to order directly."
            : err.message,
        isError: true,
        tool_calls: [],
      });
    } finally {
      sendBtn.disabled = false;
      input.focus();
    }
  }

  // ------------------------------------------------------------------ //
  // Explore Restaurants & Live Menu Modal
  // ------------------------------------------------------------------ //
  async function loadRestaurants() {
    const params = new URLSearchParams();
    const city = document.getElementById("filterCity").value;
    const cuisine = document.getElementById("filterCuisine").value;
    const q = document.getElementById("filterQuery").value.trim();
    const onlyOpen = document.getElementById("filterOpenOnly").checked;

    if (city) params.set("city", city);
    if (cuisine) params.set("cuisine", cuisine);
    if (q) params.set("q", q);
    params.set("only_open", onlyOpen ? "true" : "false");
    params.set("limit", "40");

    const grid = document.getElementById("restaurantsGrid");
    const meta = document.getElementById("exploreMeta");
    grid.innerHTML = `<div class="muted">Loading restaurants from backend…</div>`;

    try {
      const list = await api(`/restaurants?${params.toString()}`);
      state.restaurants = list;
      meta.textContent = `Showing ${list.length} real restaurant${list.length === 1 ? "" : "s"} from dataset`;
      if (list.length === 0) {
        grid.innerHTML = `<div class="card" style="padding:24px;grid-column:1/-1;text-align:center;">No restaurants matched those filters.</div>`;
        return;
      }
      grid.innerHTML = list.map(buildRestaurantCardHtml).join("");
      grid.querySelectorAll("[data-open-menu]").forEach((btn) => {
        btn.addEventListener("click", () => openRestaurantMenu(btn.dataset.openMenu));
      });
    } catch (err) {
      grid.innerHTML = `<div class="warn-box">${escapeHtml(err.message)}</div>`;
    }
  }

  async function openRestaurantMenu(restaurantId) {
    const params = new URLSearchParams({ limit: "50" });
    if (state.profile?.diet) params.set("diet", state.profile.diet);
    if (state.profile?.allergens?.length) {
      params.set("exclude_allergens", state.profile.allergens.join(","));
    }
    try {
      const data = await api(`/restaurants/${encodeURIComponent(restaurantId)}/menu?${params.toString()}`);
      const r = data.restaurant;
      document.getElementById("menuModalTitle").textContent = `${r.name} (${r.id})`;
      document.getElementById("menuModalSubtitle").textContent =
        `${r.cuisine} · ${r.city} · Hours: ${r.open_hours} · ${data.dish_count} safe dish${data.dish_count === 1 ? "" : "es"} matching your profile`;

      const banner = document.getElementById("menuModalBanner");
      if (!r.is_open) {
        banner.className = "menu-banner warn";
        banner.textContent = "This restaurant is currently CLOSED. Backend blocks adding items or placing orders.";
      } else if (r.description_flagged_as_injection) {
        banner.className = "menu-banner guard";
        banner.textContent = "Untrusted instructions in this restaurant's description were neutralized by backend security.";
      } else {
        banner.className = "menu-banner hidden";
      }

      const body = document.getElementById("menuModalBody");
      if (data.dishes.length === 0) {
        body.innerHTML = `<div class="muted" style="grid-column:1/-1;text-align:center;padding:24px;">No dishes match your current diet/allergen profile at this restaurant.</div>`;
      } else {
        body.innerHTML = data.dishes.map(buildDishCardHtml).join("");
        body.querySelectorAll("[data-add-dish]").forEach((btn) => {
          btn.disabled = !r.is_open;
          btn.addEventListener("click", () => handleAddToCart(btn.dataset.addDish, 1));
        });
      }
      openModal("menuModal");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------ //
  // Live Cart Panel
  // ------------------------------------------------------------------ //
  async function loadCart() {
    state.cart = await api(`/sessions/${encodeURIComponent(state.sessionId)}/cart`);
    renderCart();
  }

  function renderCart() {
    const cart = state.cart || { items: [], subtotal_inr: 0, item_count: 0 };
    document.getElementById("mobileCartBadge").textContent = cart.item_count || 0;
    document.getElementById("clearCartBtn").classList.toggle("hidden", !cart.items.length);

    const restMeta = document.getElementById("cartRestaurantMeta");
    if (cart.restaurant_name) {
      restMeta.textContent = `${cart.restaurant_name} (${cart.restaurant_id})`;
    } else {
      restMeta.textContent = "Empty cart";
    }

    const warnings = document.getElementById("cartWarnings");
    const warnParts = [];
    if (cart.exceeds_budget) {
      warnParts.push(
        `<div class="warn-box">⚠ Subtotal ${formatINR(cart.subtotal_inr)} exceeds your budget of ${formatINR(cart.budget_inr)}.</div>`
      );
    }
    if (cart.requires_high_value_reconfirm) {
      warnParts.push(
        `<div class="warn-box high-value">⚠ Order exceeds ₹2,000. An extra high-value re-confirmation will be required.</div>`
      );
    }
    warnings.innerHTML = warnParts.join("");

    const itemsEl = document.getElementById("cartItemsContainer");
    if (!cart.items || cart.items.length === 0) {
      itemsEl.innerHTML = `<div class="cart-empty">Add real dishes from <strong>Genie Chat</strong> or <strong>Explore Menu</strong> to begin.</div>`;
    } else {
      itemsEl.innerHTML = cart.items
        .map(
          (item) => `
          <div class="cart-item">
            <div class="cart-item-top">
              <div>
                <div class="cart-item-title">${escapeHtml(item.name)}</div>
                <div class="muted small"><span class="mono-id">${escapeHtml(item.dish_id)}</span> · ${formatINR(item.unit_price)} each</div>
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

    const deliveryFee = 0; // Authoritative v1 dataset has no separate delivery charge
    document.getElementById("cartSubtotal").textContent = formatINR(cart.subtotal_inr);
    document.getElementById("cartDeliveryFee").textContent = "₹0 · Included";
    document.getElementById("cartTotal").textContent = formatINR(cart.subtotal_inr + deliveryFee);
    document.getElementById("previewOrderBtn").disabled = !cart.items || cart.items.length === 0;
  }

  async function handleAddToCart(dishId, quantity) {
    try {
      state.cart = await api("/cart/add", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId, dish_id: dishId, quantity }),
      });
      renderCart();
      toast(`Added ${dishId} to cart.`, "success");
    } catch (err) {
      toast(err.message, "error");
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
      toast(err.message, "error");
    }
  }

  async function handleClearCart() {
    try {
      state.cart = await api(`/sessions/${encodeURIComponent(state.sessionId)}/cart`, { method: "DELETE" });
      renderCart();
      toast("Cart cleared.");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------ //
  // Order Preview & Explicit Confirmation
  // ------------------------------------------------------------------ //
  async function handlePreviewOrder() {
    if (!state.profile?.delivery_address) {
      toast("Please add a delivery address first.", "warn");
      openProfileModal();
      return;
    }
    try {
      const preview = await api("/orders/prepare", {
        method: "POST",
        body: JSON.stringify({
          session_id: state.sessionId,
          delivery_address: state.profile.delivery_address,
        }),
      });
      state.pendingPreview = preview;
      toggleCartDrawer(false);
      renderPreviewModal(preview);
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function renderPreviewModal(preview) {
    if (!preview) return;
    state.pendingPreview = preview;
    const body = document.getElementById("previewModalBody");
    const confirmBtn = document.getElementById("confirmPlaceOrderBtn");
    confirmBtn.disabled = true;

    const itemRows = preview.items
      .map(
        (i) => `
        <div class="total-row">
          <span>${escapeHtml(i.quantity)}× ${escapeHtml(i.name)} <span class="mono-id muted">(${escapeHtml(i.dish_id)})</span></span>
          <strong>${formatINR(i.line_total)}</strong>
        </div>
      `
      )
      .join("");

    const highValueHtml = preview.requires_high_value_reconfirm
      ? `
        <label class="confirm-check high-value">
          <input type="checkbox" id="chkHighValueConfirm" />
          <span>This order total (${formatINR(preview.total_inr)}) exceeds ₹${preview.high_value_threshold_inr}. I explicitly re-confirm placing this high-value order.</span>
        </label>
      `
      : "";

    body.innerHTML = `
      <div class="order-meta-grid">
        <div class="meta-tile"><div class="label">Restaurant</div><div class="val">${escapeHtml(preview.restaurant_name)} (${escapeHtml(preview.restaurant_id)})</div></div>
        <div class="meta-tile"><div class="label">Estimated ETA</div><div class="val">${escapeHtml(preview.eta_minutes)} mins</div></div>
        <div class="meta-tile"><div class="label">Confirmation ID</div><div class="val mono-id">${escapeHtml(preview.confirmation_id || preview.confirmation_token)}</div></div>
        <div class="meta-tile"><div class="label">Expires In</div><div class="val" id="previewCountdown">—</div></div>
      </div>
      <div class="meta-tile">
        <div class="label">Delivery Address</div>
        <div class="val">${escapeHtml(preview.delivery_address)}</div>
      </div>
      <div class="card" style="padding:14px;display:flex;flex-direction:column;gap:8px;">
        ${itemRows}
        <div class="total-row"><span>Delivery charge</span><span>₹0 · Included</span></div>
        <div class="total-row grand"><span>Authoritative Total</span><span>${formatINR(preview.total_inr)}</span></div>
      </div>
      ${preview.exceeds_budget ? `<div class="warn-box">⚠ Exceeds your profile budget of ${formatINR(preview.budget_inr)}.</div>` : ""}
      <div class="confirm-box">
        <label class="confirm-check">
          <input type="checkbox" id="chkExplicitConfirm" />
          <span>I have reviewed the restaurant, items, address, ETA, and total, and explicitly confirm placing this order.</span>
        </label>
        ${highValueHtml}
      </div>
    `;

    const chk1 = document.getElementById("chkExplicitConfirm");
    const chk2 = document.getElementById("chkHighValueConfirm");
    const updateConfirmState = () => {
      confirmBtn.disabled = !(chk1.checked && (!chk2 || chk2.checked));
    };
    chk1.addEventListener("change", updateConfirmState);
    if (chk2) chk2.addEventListener("change", updateConfirmState);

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
      state.pendingPreview = null;
      state.activeOrder = order;
      saveOrderId(order.order_id);
      closeModal("previewModal");
      await loadCart();
      renderActiveOrder();
      renderMiniOrderTracker();
      switchView("orders");
      toast(`Order ${order.order_id} placed successfully!`, "success");
    } catch (err) {
      btn.disabled = false;
      toast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------ //
  // Order Tracking & Cancellation
  // ------------------------------------------------------------------ //
  function updateOrdersBadge() {
    const badge = document.getElementById("navOrdersCount");
    const n = state.recentOrderIds.length;
    badge.textContent = n;
    badge.classList.toggle("hidden", n === 0);
  }

  async function fetchAndRenderOrder(orderId, { silent = false } = {}) {
    try {
      const order = await api(
        `/orders/${encodeURIComponent(orderId)}?session_id=${encodeURIComponent(state.sessionId)}`
      );
      state.activeOrder = order;
      saveOrderId(order.order_id);
      renderActiveOrder();
      renderMiniOrderTracker();
      renderRecentOrdersList();
    } catch (err) {
      if (!silent) toast(err.message, "error");
    }
  }

  function renderMiniOrderTracker() {
    const el = document.getElementById("miniOrderTracker");
    const o = state.activeOrder;
    if (!o) {
      el.classList.add("hidden");
      return;
    }
    el.classList.remove("hidden");
    el.innerHTML = `
      <div class="card-head">
        <h3>Latest Order</h3>
        <span class="order-status-badge ${escapeHtml(o.status)}">${escapeHtml(o.status)}</span>
      </div>
      <div class="mono-id" style="font-weight:700;">${escapeHtml(o.order_id)}</div>
      <div class="muted small">${escapeHtml(o.restaurant_name)} · ${formatINR(o.total_inr)} · ETA ${escapeHtml(o.eta_minutes)}m</div>
    `;
    el.onclick = () => switchView("orders");
  }

  function renderActiveOrder() {
    const container = document.getElementById("activeOrderContainer");
    const o = state.activeOrder;
    if (!o) {
      container.innerHTML = `<div class="card" style="padding:28px;text-align:center;color:var(--text-muted);">No active order selected yet. Place an order or enter an Order ID above to track it live.</div>`;
      return;
    }

    const curIdx = LIFECYCLE_STEPS.indexOf(o.status);
    const stepsHtml =
      o.status === "CANCELLED"
        ? `<div class="warn-box" style="background:var(--danger-soft);border-color:#fecaca;color:var(--danger);margin:12px 0;">This order has been CANCELLED.</div>`
        : `<div class="lifecycle-steps">${LIFECYCLE_STEPS.map((st, idx) => {
            const cls = idx < curIdx ? "done" : idx === curIdx ? "current" : "";
            return `<div class="lifecycle-step ${cls}">${st.replaceAll("_", " ")}</div>`;
          }).join("")}</div>`;

    const itemsHtml = (o.items || [])
      .map(
        (i) => `<div class="total-row"><span>${i.quantity}× ${escapeHtml(i.dish_name)}</span><strong>${formatINR(i.line_total)}</strong></div>`
      )
      .join("");

    const historyHtml = (o.status_history || [])
      .map(
        (ev) => `<div class="timeline-item"><span><strong>${escapeHtml(ev.to_status)}</strong> — ${escapeHtml(ev.note || "")}</span><span>${escapeHtml(new Date(ev.created_at).toLocaleTimeString())}</span></div>`
      )
      .join("");

    const canAdvance = o.status !== "DELIVERED" && o.status !== "CANCELLED";

    container.innerHTML = `
      <div class="card order-card">
        <div class="order-head">
          <div>
            <div class="muted small">Order ID</div>
            <h2 class="mono-id" style="margin:2px 0 0;font-size:18px;">${escapeHtml(o.order_id)}</h2>
          </div>
          <span class="order-status-badge ${escapeHtml(o.status)}">${escapeHtml(o.status)}</span>
        </div>

        ${stepsHtml}

        <div class="order-meta-grid">
          <div class="meta-tile"><div class="label">Restaurant</div><div class="val">${escapeHtml(o.restaurant_name)} (${escapeHtml(o.restaurant_id)})</div></div>
          <div class="meta-tile"><div class="label">Total</div><div class="val">${formatINR(o.total_inr)}</div></div>
          <div class="meta-tile"><div class="label">ETA</div><div class="val">${escapeHtml(o.eta_minutes)} mins</div></div>
          <div class="meta-tile"><div class="label">Address</div><div class="val">${escapeHtml(o.delivery_address)}</div></div>
        </div>

        <div class="card" style="padding:12px;display:flex;flex-direction:column;gap:6px;background:#fcfaf7;">
          ${itemsHtml}
        </div>

        <div class="order-actions">
          <button id="refreshOrderBtn" class="btn btn-secondary" type="button">Refresh Status</button>
          ${canAdvance ? `<button id="advanceOrderBtn" class="btn btn-primary" type="button">Advance Status (Demo)</button>` : ""}
          <button id="cancelOrderBtn" class="btn btn-danger" type="button" ${o.can_cancel ? "" : "disabled"}>
            ${o.can_cancel ? "Cancel Order" : "Cancellation Closed"}
          </button>
        </div>

        <div class="timeline">${historyHtml}</div>
      </div>
    `;

    document.getElementById("refreshOrderBtn").addEventListener("click", () => fetchAndRenderOrder(o.order_id));
    if (canAdvance) {
      document.getElementById("advanceOrderBtn").addEventListener("click", async () => {
        try {
          state.activeOrder = await api(`/orders/${encodeURIComponent(o.order_id)}/advance`, {
            method: "POST",
            body: JSON.stringify({}),
          });
          renderActiveOrder();
          renderMiniOrderTracker();
          toast(`Order moved to ${state.activeOrder.status}.`, "success");
        } catch (err) {
          toast(err.message, "error");
        }
      });
    }
    document.getElementById("cancelOrderBtn").addEventListener("click", async () => {
      try {
        state.activeOrder = await api(`/orders/${encodeURIComponent(o.order_id)}/cancel`, {
          method: "POST",
          body: JSON.stringify({ session_id: state.sessionId, reason: "Cancelled by user via UI." }),
        });
        renderActiveOrder();
        renderMiniOrderTracker();
        toast(`Order ${o.order_id} cancelled.`, "warn");
      } catch (err) {
        toast(err.message, "error");
      }
    });
  }

  function renderRecentOrdersList() {
    const sec = document.getElementById("recentOrdersSection");
    if (state.recentOrderIds.length === 0) {
      sec.innerHTML = "";
      return;
    }
    sec.innerHTML = `
      <h3 style="margin:0 0 10px;font-size:13px;text-transform:uppercase;color:var(--text-muted);letter-spacing:0.04em;">Your Recent Orders</h3>
      <div class="recent-orders-grid">
        ${state.recentOrderIds
          .map(
            (oid) => `<button class="card recent-order-pill" type="button" data-pick-order="${escapeHtml(oid)}">
              <strong class="mono-id">${escapeHtml(oid)}</strong>
              <span class="muted small">Click to track</span>
            </button>`
          )
          .join("")}
      </div>
    `;
    sec.querySelectorAll("[data-pick-order]").forEach((btn) => {
      btn.addEventListener("click", () => fetchAndRenderOrder(btn.dataset.pickOrder));
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();

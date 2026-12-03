/* Tableturf Studio Frontend Controller */

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    catalog: { npcs: [], stages: [], calibrated_maps: [], weight_files: [] },
    devices: { video_devices: [], serial_ports: [] },
    liveState: null,
    liveConfig: null,
    draftConfig: null,
    isDirty: false,
    runtimeDraft: null,
    runtimeDirty: false,
    weightsDirty: false,
    logs: [],
    logFilter: "ALL",
    statsScope: "session",
    statsGroupBy: "npc",
    eventSource: null,
    streamActiveUrl: "",
    activeTab: "logs",
  };

  const SCREEN_LABELS = {
    NONE: "对局/空闲",
    NPC_LIST: "道场 NPC 列表",
    NPC_DIALOG: "NPC 对话气泡",
    NPC_LEVEL_SELECT: "难度选择画面",
    DECK_SELECT: "卡组选择画面",
    RESULT_SCORE: "战果结算画面",
    CONTINUE_DIALOG: "续战确认弹窗",
    POST_BATTLE_PROMPT: "战后经验/奖励",
  };

  function showToast(message, type = "ok") {
    const container = $("toastContainer");
    const el = document.createElement("div");
    el.className = `toast ${type === "err" ? "err" : "ok"}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 3200);
  }

  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `请求失败 (${res.status})`);
    }
    return data;
  }

  async function apiPost(url, body = {}) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `操作失败 (${res.status})`);
    }
    return data;
  }

  function deepClone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function stableEqual(a, b) {
    return JSON.stringify(a) === JSON.stringify(b);
  }

  function pickSessionConfig(cfg) {
    const c = cfg || {};
    const rawMaps = c.map_decks || {};
    const sortedMaps = {};
    for (const k of Object.keys(rawMaps).sort()) {
      const val = Number(rawMaps[k]) || 0;
      if (val > 0) sortedMaps[k] = val;
    }
    return {
      npc_mode: c.npc_mode || "rematch",
      npc: c.npc || "",
      npc_list: c.npc_list || "",
      levels: c.levels || "0",
      locked_level: c.locked_level || "climb",
      loop_npcs: !!c.loop_npcs,
      max_battles: Number(c.max_battles) || 0,
      battles_per_stage: Number(c.battles_per_stage) || 0,
      count_mode: c.count_mode || "battles",
      deck: Number(c.deck) || 0,
      map_decks: sortedMaps,
    };
  }

  function pickRuntimeConfig(cfg) {
    const c = cfg || {};
    return {
      save_losses: !!c.save_losses,
      save_wins: !!c.save_wins,
      auto_record: !!c.auto_record,
      no_auto_map: !!c.no_auto_map,
      no_save_auto_maps: !!c.no_save_auto_maps,
      fps_limit: Number(c.fps_limit ?? 30),
      hold_ms: Number(c.hold_ms ?? 48),
      release_ms: Number(c.release_ms ?? 56),
      settle_ms: Number(c.settle_ms ?? 220),
      rollout_budget: Number(c.rollout_budget ?? 1600),
      rollout_threads: Number(c.rollout_threads ?? 0),
    };
  }

  function formatDuration(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return m > 0 ? `${m}m${r}s` : `${r}s`;
  }

  // ------------------------------------------------------------------
  // Device & Catalog Rendering
  // ------------------------------------------------------------------

  function renderDeviceOptions() {
    const vSel = $("launchSourceSelect");
    const hSel = $("launchHidSelect");
    const cfg = state.liveConfig || {};

    vSel.innerHTML = "";
    const autoOpt = document.createElement("option");
    autoOpt.value = "";
    autoOpt.textContent = "自动选择最佳视频采集卡";
    vSel.appendChild(autoOpt);

    const vDevs = state.devices.video_devices || [];
    for (const d of vDevs) {
      const opt = document.createElement("option");
      opt.value = String(d.index);
      opt.textContent = d.is_capture_card ? `★ ${d.label} (推荐采集卡)` : d.label;
      vSel.appendChild(opt);
    }

    const src = String(cfg.source || "").trim();
    if (/^\d+$/.test(src) && vDevs.some((d) => String(d.index) === src)) {
      vSel.value = src;
      $("launchSourceCustom").value = "";
    } else if (src) {
      const match = vDevs.find((d) => d.name.toLowerCase().includes(src.toLowerCase()));
      if (match) {
        vSel.value = String(match.index);
        $("launchSourceCustom").value = "";
      } else {
        vSel.value = "";
        $("launchSourceCustom").value = src;
      }
    }

    hSel.innerHTML = "";
    const noneOpt = document.createElement("option");
    noneOpt.value = "";
    noneOpt.textContent = "仅视觉监视（不连接手柄串口）";
    hSel.appendChild(noneOpt);

    const ports = state.devices.serial_ports || [];
    for (const p of ports) {
      const opt = document.createElement("option");
      opt.value = p.port;
      opt.textContent = p.recommended ? `★ ${p.label} (推荐)` : p.label;
      hSel.appendChild(opt);
    }
    if (cfg.hid_port && !ports.some((p) => p.port === cfg.hid_port)) {
      const extra = document.createElement("option");
      extra.value = cfg.hid_port;
      extra.textContent = `${cfg.hid_port} (已记忆)`;
      hSel.appendChild(extra);
    }
    hSel.value = cfg.hid_port || "";

    $("chkAutoStartPilot").checked = !!cfg.auto_start_pilot;
    $("chkPairOnStart").checked = !!cfg.pair_on_start;
  }

  function renderDeckCatalogControls() {
    const defSel = $("selectDefaultDeck");
    const deckNames = (state.draftConfig && state.draftConfig.deck_names) || {};
    defSel.innerHTML = "";

    const keepOpt = document.createElement("option");
    keepOpt.value = "0";
    keepOpt.textContent = "0 · 保持当前高亮卡组";
    defSel.appendChild(keepOpt);

    for (let i = 1; i <= 32; i++) {
      const opt = document.createElement("option");
      opt.value = String(i);
      const nm = deckNames[String(i)] || deckNames[i] || "";
      opt.textContent = nm ? `#${i} · ${nm}` : `Deck #${i}`;
      defSel.appendChild(opt);
    }

    const listEl = $("mapDecksList");
    listEl.innerHTML = "";
    for (const st of state.catalog.stages || []) {
      const row = document.createElement("div");
      row.className = "map-deck-item";
      const lbl = document.createElement("span");
      lbl.className = "truncate";
      lbl.title = `${st.name_zh} (${st.code_name})`;
      lbl.textContent = st.name_zh || st.code_name;

      const sel = document.createElement("select");
      sel.dataset.mapCode = st.code_name;
      const o0 = document.createElement("option");
      o0.value = "0";
      o0.textContent = "默认";
      sel.appendChild(o0);
      for (let i = 1; i <= 32; i++) {
        const oi = document.createElement("option");
        oi.value = String(i);
        oi.textContent = `#${i}`;
        sel.appendChild(oi);
      }
      sel.addEventListener("change", () => {
        if (!state.draftConfig) return;
        const val = parseInt(sel.value, 10) || 0;
        const md = { ...(state.draftConfig.map_decks || {}) };
        if (val > 0) md[st.code_name] = val;
        else delete md[st.code_name];
        state.draftConfig.map_decks = md;
        syncDraftToUi();
      });

      row.appendChild(lbl);
      row.appendChild(sel);
      listEl.appendChild(row);
    }

    const wSel = $("advWeightsSelect");
    wSel.innerHTML = `<option value="">C99 内置默认权重</option>`;
    for (const wf of state.catalog.weight_files || []) {
      const opt = document.createElement("option");
      opt.value = wf;
      const parts = wf.replace(/\\/g, "/").split("/");
      opt.textContent = parts[parts.length - 1];
      wSel.appendChild(opt);
    }
  }

  function renderNpcChips() {
    const grid = $("npcChipGrid");
    grid.innerHTML = "";
    for (const npc of state.catalog.npcs || []) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "npc-chip";
      chip.dataset.index = String(npc.index);
      chip.dataset.name = npc.name;
      const stageTitle = npc.stage_name_zh ? `主场地图: ${npc.stage_name_zh}` : "";
      const enTitle = npc.name_en ? (stageTitle ? ` · ${npc.name_en}` : npc.name_en) : "";
      chip.title = `${stageTitle}${enTitle}`;
      chip.innerHTML = `<span class="idx">#${npc.index}</span><span>${npc.name}</span>`;
      chip.addEventListener("click", () => onNpcChipClick(npc));
      grid.appendChild(chip);
    }
  }

  function parseListTokens(raw) {
    if (!raw || !raw.trim()) return [];
    const tokens = [];
    for (const part of raw.split(",")) {
      const t = part.trim();
      if (!t) continue;
      if (/^\d+-\d+$/.test(t)) {
        const [a, b] = t.split("-").map((x) => parseInt(x, 10));
        const step = b >= a ? 1 : -1;
        for (let k = a; step > 0 ? k <= b : k >= b; k += step) tokens.push(String(k));
      } else {
        tokens.push(t);
      }
    }
    return tokens;
  }

  function isNpcSelectedInDraft(npc) {
    const d = state.draftConfig;
    if (!d) return false;
    const mode = d.npc_mode || "rematch";
    if (mode === "rematch") return false;
    const raw = mode === "fixed" ? (d.npc || d.npc_list) : (d.npc_list || d.npc);
    const toks = parseListTokens(raw);
    return toks.some((tok) => {
      if (tok === String(npc.index)) return true;
      const low = tok.toLowerCase();
      if (npc.name.toLowerCase() === low) return true;
      return (npc.aliases || []).some((a) => a.toLowerCase() === low);
    });
  }

  function onNpcChipClick(npc) {
    if (!state.draftConfig) return;
    const mode = state.draftConfig.npc_mode || "rematch";
    if (mode === "rematch") {
      state.draftConfig.npc_mode = "fixed";
      state.draftConfig.npc = npc.name;
      state.draftConfig.npc_list = "";
      syncDraftToUi();
      return;
    }
    if (mode === "fixed") {
      const already = isNpcSelectedInDraft(npc);
      state.draftConfig.npc = already ? "" : npc.name;
      state.draftConfig.npc_list = "";
      syncDraftToUi();
      return;
    }

    // auto-switch multi-select
    const existing = parseListTokens(state.draftConfig.npc_list || "");
    const hitIdx = existing.findIndex((tok) => {
      if (tok === String(npc.index)) return true;
      const low = tok.toLowerCase();
      return npc.name.toLowerCase() === low || (npc.aliases || []).some((a) => a.toLowerCase() === low);
    });
    if (hitIdx >= 0) {
      existing.splice(hitIdx, 1);
    } else {
      existing.push(npc.name);
    }
    state.draftConfig.npc_list = existing.join(",");
    if (existing.length > 0) state.draftConfig.npc = "";
    syncDraftToUi();
  }

  // ------------------------------------------------------------------
  // Hot-Control Panel Draft Sync
  // ------------------------------------------------------------------

  function updateDirtyBadge() {
    const dirty = !!(
      state.draftConfig
      && state.liveConfig
      && !stableEqual(pickSessionConfig(state.draftConfig), pickSessionConfig(state.liveConfig))
    );
    state.isDirty = dirty;
    const badge = $("dirtyBadge");
    badge.className = `sync-badge ${dirty ? "dirty" : "synced"}`;
    badge.textContent = dirty ? "有未应用修改" : "已同步";
    $("btnRevertHot").disabled = !dirty;
  }

  function updateRuntimeDirtyBadge() {
    const dirty = !!(
      state.runtimeDraft
      && state.liveConfig
      && !stableEqual(state.runtimeDraft, pickRuntimeConfig(state.liveConfig))
    );
    state.runtimeDirty = dirty;
    const badge = $("runtimeDirtyBadge");
    if (badge) {
      badge.className = `sync-badge ${dirty ? "dirty" : "synced"}`;
      badge.textContent = dirty ? "有未应用修改" : "已同步";
    }
  }

  function syncDraftToUi() {
    const d = state.draftConfig;
    if (!d) return;

    // Mode segmented
    for (const btn of $("npcModeSeg").querySelectorAll(".seg-btn")) {
      btn.classList.toggle("active", btn.dataset.mode === d.npc_mode);
    }

    const pickerWrap = $("npcPickerWrap");
    pickerWrap.classList.toggle("disabled-soft", d.npc_mode === "rematch");
    $("singleNpcField").classList.toggle("hidden", d.npc_mode === "rematch");
    $("listNpcField").classList.toggle("hidden", d.npc_mode !== "auto-switch");
    $("loopNpcsRow").classList.toggle("hidden", d.npc_mode !== "auto-switch");

    if (d.npc_mode === "rematch") {
      $("npcModeHint").textContent = "当前对手直接续战";
    } else if (d.npc_mode === "fixed") {
      $("npcModeHint").textContent = "单选指定 NPC";
    } else {
      $("npcModeHint").textContent = "可多选按顺序自动换人";
    }

    $("inputNpcSingle").value = d.npc || "";
    $("inputNpcList").value = d.npc_list || "";
    $("chkLoopNpcs").checked = !!d.loop_npcs;

    for (const chip of $("npcChipGrid").querySelectorAll(".npc-chip")) {
      const idx = parseInt(chip.dataset.index, 10);
      const npc = (state.catalog.npcs || []).find((n) => n.index === idx) || {
        index: idx,
        name: chip.dataset.name,
        aliases: [],
      };
      chip.classList.toggle("active", isNpcSelectedInDraft(npc));
    }

    // Levels
    const lvTokens = (d.levels || "0").split(",").map((s) => s.trim()).filter(Boolean);
    for (const btn of $("levelButtons").querySelectorAll(".pill-btn")) {
      const lv = btn.dataset.lv;
      const isActive = lv === "0" ? lvTokens.length === 0 || (lvTokens.length === 1 && lvTokens[0] === "0") : lvTokens.includes(lv);
      btn.classList.toggle("active", isActive);
    }
    $("inputLevelsCustom").value = d.levels || "0";

    for (const btn of $("lockedPolicySeg").querySelectorAll(".seg-btn")) {
      btn.classList.toggle("active", btn.dataset.pol === d.locked_level);
    }

    // Quotas
    for (const btn of $("countModeSeg").querySelectorAll(".seg-btn")) {
      btn.classList.toggle("active", btn.dataset.cnt === d.count_mode);
    }
    $("inputMaxBattles").value = String(d.max_battles ?? 0);
    $("inputStageBattles").value = String(d.battles_per_stage ?? 0);

    for (const btn of $("maxPresets").querySelectorAll("[data-val]")) {
      btn.classList.toggle("active", Number(btn.dataset.val) === Number(d.max_battles));
    }
    for (const btn of $("stagePresets").querySelectorAll("[data-val]")) {
      btn.classList.toggle("active", Number(btn.dataset.val) === Number(d.battles_per_stage));
    }

    // Decks
    $("selectDefaultDeck").value = String(d.deck ?? 0);
    const md = d.map_decks || {};
    const activeMapDecksCount = Object.values(md).filter((v) => Number(v) > 0).length;
    $("mapDecksCount").textContent = String(activeMapDecksCount);
    for (const sel of $("mapDecksList").querySelectorAll("select")) {
      const code = sel.dataset.mapCode;
      sel.value = String(md[code] || 0);
    }

    updateDirtyBadge();
  }

  function syncRuntimeDraftToUi() {
    const r = state.runtimeDraft;
    if (!r) return;
    $("advSaveLosses").checked = !!r.save_losses;
    $("advSaveWins").checked = !!r.save_wins;
    $("advAutoRecord").checked = !!r.auto_record;
    $("advAutoMap").checked = !r.no_auto_map;
    $("advSaveAutoMaps").checked = !r.no_save_auto_maps;
    if (document.activeElement !== $("advFpsLimit")) $("advFpsLimit").value = String(r.fps_limit ?? 30);
    if (document.activeElement !== $("advHoldMs")) $("advHoldMs").value = String(r.hold_ms ?? 48);
    if (document.activeElement !== $("advReleaseMs")) $("advReleaseMs").value = String(r.release_ms ?? 56);
    if (document.activeElement !== $("advSettleMs")) $("advSettleMs").value = String(r.settle_ms ?? 220);
    if (document.activeElement !== $("advRolloutBudget")) {
      $("advRolloutBudget").value = String(r.rollout_budget ?? 1600);
    }
    if (document.activeElement !== $("advRolloutThreads")) {
      $("advRolloutThreads").value = String(r.rollout_threads ?? 0);
    }
    updateRuntimeDirtyBadge();
  }

  // ------------------------------------------------------------------
  // Live Telemetry & Stream Rendering
  // ------------------------------------------------------------------

  function syncStreamElement(st) {
    const running = st.status === "RUNNING" || st.status === "STARTING";
    const img = $("videoStream");
    const launch = $("launchOverlay");
    const hudTop = $("videoHudTop");
    const toolbar = $("videoToolbar");

    if (!running) {
      if (state.streamActiveUrl) {
        img.removeAttribute("src");
        state.streamActiveUrl = "";
      }
      img.classList.add("hidden");
      hudTop.classList.add("hidden");
      toolbar.classList.add("hidden");
      launch.classList.remove("hidden");
      const errBox = $("launchErrorBox");
      if (st.status === "ERROR" && st.last_error) {
        errBox.textContent = st.last_error;
        errBox.classList.remove("hidden");
      } else {
        errBox.classList.add("hidden");
      }
      return;
    }

    launch.classList.add("hidden");
    img.classList.remove("hidden");
    hudTop.classList.remove("hidden");
    toolbar.classList.remove("hidden");

    const dbg = !!(st.config && st.config.debug_overlay);
    if (!state.streamActiveUrl) {
      state.streamActiveUrl = "/api/stream";
      img.src = `/api/stream?_t=${Date.now()}`;
    }

    $("btnToggleDebug").classList.toggle("active", dbg);
    $("btnToggleDebugText").textContent = dbg ? "Debug 叠加: 开" : "Debug 叠加: 关";
    $("streamModePill").textContent = dbg ? "LIVE · DEBUG 叠加" : "LIVE · 原画模式";
    $("streamFpsPill").textContent = `${Number(st.fps || 0).toFixed(1)} FPS`;
  }

  function applyLiveState(st) {
    const prevStatus = state.liveState ? state.liveState.status : null;
    state.liveState = st;
    state.liveConfig = deepClone(st.config || {});

    if (!state.draftConfig || !state.isDirty) {
      state.draftConfig = deepClone(st.config || {});
      syncDraftToUi();
    } else {
      updateDirtyBadge();
    }

    if (!state.runtimeDraft || !state.runtimeDirty) {
      state.runtimeDraft = pickRuntimeConfig(st.config || {});
      syncRuntimeDraftToUi();
    } else {
      updateRuntimeDirtyBadge();
    }

    const wSel = $("advWeightsSelect");
    if (!state.weightsDirty && document.activeElement !== wSel) {
      wSel.value = (st.config && st.config.weights_path) || "";
    }

    const running = st.status === "RUNNING" || st.status === "STARTING";
    const runBadge = $("hdrRunBadge");
    runBadge.className = `badge ${running ? "badge-running" : st.status === "ERROR" ? "badge-error" : "badge-neutral"}`;
    $("hdrRunText").textContent = running
      ? `运行中 · ${Number(st.fps || 0).toFixed(1)} FPS`
      : st.status === "ERROR"
      ? "启动失败"
      : "未启动";

    const fsm = st.fsm || {};
    const usb = fsm.usb_state || "DISCONNECTED";
    $("hdrUsbText").textContent = st.has_hid ? `${usb} (${fsm.port || ""})` : "纯监视";

    const vis = st.vision || {};
    const sess = st.session || {};
    $("hdrMap").textContent = vis.map_label || vis.map_name || "--";
    const menuActive = sess.screen && sess.screen !== "NONE";
    $("hdrPhase").textContent = menuActive
      ? (SCREEN_LABELS[sess.screen] || sess.screen)
      : `${vis.phase || "IDLE"}${vis.turn_left > 0 ? " T" + vis.turn_left : ""}`;

    const unit = sess.count_mode === "wins" ? "胜" : "局";
    const gCap = sess.max_battles > 0 ? sess.max_battles : "∞";
    $("hdrProgress").textContent = `${sess.global_progress || 0}/${gCap}${unit}`;

    const tot = sess.total_battles || 0;
    const wins = sess.total_wins || 0;
    const wr = tot > 0 ? ((100 * wins) / tot).toFixed(1) : "0.0";
    $("hdrWinrate").textContent = `${wr}%`;

    // Topbar action buttons
    const btnSS = $("btnStartStop");
    if (running) {
      btnSS.className = "btn btn-secondary";
      $("btnStartStopText").textContent = "停止监视";
    } else {
      btnSS.className = "btn btn-lime";
      $("btnStartStopText").textContent = "启动监视";
    }

    const btnAuto = $("btnAutoToggle");
    btnAuto.disabled = !running || !st.has_hid;
    if (st.auto_enabled) {
      btnAuto.className = "btn btn-active-auto";
      $("btnAutoText").textContent = "自动对战中";
    } else {
      btnAuto.className = "btn btn-lime";
      $("btnAutoText").textContent = "开启自动";
    }
    $("btnEstop").disabled = !running;

    // Virtual Gamepad HID readiness
    const hidReady = running && !!st.has_hid;
    stickState.hidReady = hidReady;
    const padStatusEl = $("padHidStatus");
    if (padStatusEl) {
      padStatusEl.className = `pad-status-pill ${hidReady ? "ready" : ""}`;
      padStatusEl.textContent = !running
        ? "未启动"
        : st.has_hid
        ? `已连接 · ${usb}`
        : "纯监视 (无 HID)";
    }
    if ($("btnPairLr")) $("btnPairLr").disabled = !hidReady;
    if ($("btnSendZrZl")) $("btnSendZrZl").disabled = !hidReady;
    if ($("btnCenterSticks")) $("btnCenterSticks").disabled = !hidReady;
    if ($("stickLeft")) $("stickLeft").classList.toggle("is-disabled", !hidReady);
    if ($("stickRight")) $("stickRight").classList.toggle("is-disabled", !hidReady);
    for (const btn of document.querySelectorAll(".gamepad-box .pad-btn[data-btn]")) {
      btn.disabled = !hidReady;
    }
    if (!hidReady && (stickState.left.dragging || stickState.right.dragging || areSticksDeflected())) {
      resetAllSticks(false);
    }

    // Video & Launch overlay
    syncStreamElement(st);
    if (prevStatus !== st.status && !running) {
      renderDeviceOptions();
    }

    // Tile 1: Vision & Hand
    $("tileTurnBadge").textContent = vis.turn_left > 0 ? `T${vis.turn_left}` : (vis.phase || "IDLE");
    $("tileMySp").textContent = String(vis.my_sp ?? 0);
    $("tileEnemySp").textContent = (vis.enemy_sp == null || vis.enemy_sp >= 250) ? "--" : String(vis.enemy_sp);
    $("tileSpActive").textContent = vis.special_active ? "已激活" : "未开启";
    $("tileSpActive").className = `m-val ${vis.special_active ? "text-emerald" : ""}`;

    const handStrip = $("tileHandStrip");
    const cards = vis.cards || [];
    if (!cards.some((c) => c.valid)) {
      handStrip.innerHTML = `<span class="hand-empty">${running ? "等待识别 2×2 手牌..." : "未启动采集"}</span>`;
    } else {
      handStrip.innerHTML = cards
        .map((c) => {
          if (!c.valid) {
            return `<div class="hand-card-chip empty mono"><span class="hc-slot">S${c.slot}</span><span class="hc-stat">--</span></div>`;
          }
          const act = vis.cursor_slot === c.slot ? "active" : "";
          return `<div class="hand-card-chip ${act} mono"><span class="hc-slot">S${c.slot}</span><span class="hc-stat">${c.count}格·${c.sp_cost}SP</span></div>`;
        })
        .join("");
    }

    // Tile 2: C99 AI
    const topMoves = (st.ai && st.ai.top_moves) || [];
    if (topMoves.length === 0) {
      $("tileAiScore").textContent = "--";
      $("tileAiPrimary").textContent = running ? "等待可落子回合..." : "未运行";
      $("tileAiList").innerHTML = "";
    } else {
      const m0 = topMoves[0];
      const rb = Number((st.ai && st.ai.rollout_budget) || 0);
      const cms = Math.round(Number((st.ai && st.ai.compute_ms) || 0));
      $("tileAiScore").textContent =
        rb > 0 ? `TOT ${m0.total_score} · R${rb} (${cms}ms)` : `TOT ${m0.total_score}`;
      $("tileAiPrimary").textContent = m0.action === "PASS"
        ? `PASS · 丢弃 S${m0.card_slot}`
        : `S${m0.card_slot} R${m0.rotation} ${m0.use_sp ? "SP" : "NM"} @(${m0.anchor[0]},${m0.anchor[1]})`;
      const bd = m0.breakdown || {};
      const lines = [
        `<div class="ai-sub-item mono"><span>分项</span><span>area:${bd.area} terr:${bd.territory} fr:${bd.frontier} nnue:${bd.nnue}</span></div>`,
      ];
      for (const mv of topMoves.slice(1, 4)) {
        const desc = mv.action === "PASS"
          ? `PASS S${mv.card_slot}`
          : `S${mv.card_slot} R${mv.rotation} ${mv.use_sp ? "SP" : "NM"} (${mv.anchor[0]},${mv.anchor[1]})`;
        lines.push(`<div class="ai-sub-item mono"><span>#${mv.rank} ${desc}</span><span>${mv.total_score}</span></div>`);
      }
      $("tileAiList").innerHTML = lines.join("");
    }

    // Tile 3: FSM & Menu
    $("tileFsmState").textContent = fsm.state || "IDLE";
    $("tileMenuScreen").textContent = menuActive
      ? `${SCREEN_LABELS[sess.screen] || sess.screen}`
      : (vis.phase || "IDLE");
    $("tileFsmTarget").textContent = sess.screen_detail || fsm.target || "--";
    $("tileHidQueue").textContent = `Q:${fsm.queue ?? 0} · 已发:${fsm.sent ?? 0}`;

    // Tile 4: Session & Deck
    $("tileNextAction").textContent = sess.post_action || "REMATCH";
    $("tileWins").textContent = String(sess.total_wins ?? 0);
    $("tileLosses").textContent = String(sess.total_losses ?? 0);
    $("tileDraws").textContent = String(sess.total_draws ?? 0);
    const npcStr = sess.current_npc_name || sess.current_npc_target || sess.menu_npc_name || "当前对手";
    const lvStr = sess.current_target_level > 0 ? `Lv.${sess.current_target_level}` : "";
    $("tileNpcNow").textContent = `对手: ${npcStr} ${lvStr}`.trim();
    const deckSlot = sess.active_deck_slot || sess.default_deck || 0;
    $("tileDeckNow").textContent = deckSlot > 0 ? `卡组: #${deckSlot}` : "卡组: 当前";

    // Sidebar Progress Bar
    const gProg = sess.global_progress || 0;
    const gMax = sess.max_battles || 0;
    const sProg = sess.stage_progress || 0;
    const sMax = sess.effective_battles_per_stage || 0;
    $("progGlobalText").textContent = `总进度: ${gProg} / ${gMax > 0 ? gMax : "无限"} (${unit})`;
    $("progStageText").textContent = `阶段: ${sProg} / ${sMax > 0 ? sMax : "无限"}`;
    const pct = gMax > 0 ? Math.min(100, Math.round((100 * gProg) / gMax)) : (gProg > 0 ? 100 : 0);
    $("progBarFill").style.width = `${pct}%`;
  }

  // ------------------------------------------------------------------
  // Logs & Stats Rendering
  // ------------------------------------------------------------------

  function appendLogItem(entry) {
    state.logs.push(entry);
    if (state.logs.length > 400) state.logs.shift();
    if (state.logFilter !== "ALL" && entry.category !== state.logFilter) return;
    renderLogsFeed(false);
  }

  function renderLogsFeed(full = true) {
    const feed = $("logFeed");
    const items = state.logFilter === "ALL"
      ? state.logs
      : state.logs.filter((l) => l.category === state.logFilter);

    if (full || feed.childElementCount > 350) {
      feed.innerHTML = items
        .slice(-200)
        .map(
          (l) =>
            `<div class="log-row lvl-${l.level}">` +
            `<span class="log-ts">${escapeHtml(l.ts)}</span>` +
            `<span class="log-cat">[${escapeHtml(l.category)}]</span>` +
            `<span class="log-msg">${escapeHtml(l.message)}</span>` +
            `</div>`
        )
        .join("");
    } else if (items.length > 0) {
      const l = items[items.length - 1];
      const div = document.createElement("div");
      div.className = `log-row lvl-${l.level}`;
      div.innerHTML =
        `<span class="log-ts">${escapeHtml(l.ts)}</span>` +
        `<span class="log-cat">[${escapeHtml(l.category)}]</span>` +
        `<span class="log-msg">${escapeHtml(l.message)}</span>`;
      feed.appendChild(div);
    }
    if ($("chkAutoScrollLog").checked) {
      feed.scrollTop = feed.scrollHeight;
    }
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function refreshStats() {
    try {
      const url = `/api/stats?scope=${encodeURIComponent(state.statsScope)}&group_by=${encodeURIComponent(state.statsGroupBy)}`;
      const data = await apiGet(url);
      renderStats(data);
    } catch (err) {
      showToast(err.message, "err");
    }
  }

  function renderStats(data) {
    const ov = data.overall || { total: 0, wins: 0, losses: 0, draws: 0, win_rate: 0 };
    $("statsSummaryBar").innerHTML = `
      <div class="stat-chip">总场次 <strong class="mono">${ov.total}</strong></div>
      <div class="stat-chip">胜 <strong class="text-emerald mono">${ov.wins}</strong> / 负 <strong class="text-red mono">${ov.losses}</strong> / 平 <strong class="mono">${ov.draws}</strong></div>
      <div class="stat-chip">综合胜率 <strong class="mono" style="color:var(--lime)">${Number(ov.win_rate || 0).toFixed(1)}%</strong></div>
    `;

    const tbody = $("statsTableBody");
    const rows = data.rows || [];
    if (rows.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">暂无符合条件的统计记录</td></tr>`;
    } else {
      tbody.innerHTML = rows
        .map(
          (r) => `
        <tr>
          <td>${escapeHtml(r.label)}</td>
          <td class="mono">${escapeHtml(r.extra)}</td>
          <td class="num">${r.total}</td>
          <td class="num">${r.wins}/${r.losses}/${r.draws}</td>
          <td class="num">
            <span class="wr-cell">
              <span class="wr-bar"><span class="wr-bar-fill" style="width:${Math.min(100, r.win_rate)}%"></span></span>
              <span>${Number(r.win_rate).toFixed(1)}%</span>
            </span>
          </td>
        </tr>`
        )
        .join("");
    }

    const recentEl = $("recentMatchesList");
    const recent = data.recent_matches || [];
    if (recent.length === 0) {
      recentEl.innerHTML = `<div class="empty-cell">暂无完赛对局</div>`;
    } else {
      recentEl.innerHTML = recent
        .map(
          (m) => `
        <div class="recent-item">
          <div class="truncate">
            <strong>${escapeHtml(m.npc_name)}${m.npc_level ? " Lv." + m.npc_level : ""}</strong>
            <div style="color:var(--text-dim); font-size:10.5px;">${escapeHtml(m.map_label)} · ${escapeHtml(m.deck_label)}</div>
          </div>
          <div style="display:flex; align-items:center; gap:8px; flex-shrink:0;">
            <span class="mono" style="color:var(--text-dim); font-size:10.5px;">${formatDuration(m.duration_sec)}</span>
            <span class="outcome-pill outcome-${escapeHtml(m.outcome)}">${escapeHtml(m.outcome)}</span>
          </div>
        </div>`
        )
        .join("");
    }
  }

  // ------------------------------------------------------------------
  // User Actions & Event Wiring
  // ------------------------------------------------------------------

  async function handleStartRuntime() {
    const customSrc = $("launchSourceCustom").value.trim();
    const selSrc = $("launchSourceSelect").value;
    const overrides = {
      source: customSrc || selSrc,
      hid_port: $("launchHidSelect").value,
      auto_start_pilot: $("chkAutoStartPilot").checked,
      pair_on_start: $("chkPairOnStart").checked,
    };
    $("btnLaunchStart").disabled = true;
    $("btnStartStop").disabled = true;
    try {
      const data = await apiPost("/api/runtime/start", overrides);
      applyLiveState(data.state);
      showToast("监视与识别引擎已启动");
    } catch (err) {
      showToast(err.message, "err");
    } finally {
      $("btnLaunchStart").disabled = false;
      $("btnStartStop").disabled = false;
    }
  }

  async function handleStopRuntime() {
    $("btnStartStop").disabled = true;
    try {
      const data = await apiPost("/api/runtime/stop");
      applyLiveState(data.state);
      showToast("采集已安全停止");
    } catch (err) {
      showToast(err.message, "err");
    } finally {
      $("btnStartStop").disabled = false;
    }
  }

  async function applyHotSessionConfig(patchOverride = null) {
    if (!state.draftConfig) return;
    const payload = patchOverride ? { ...patchOverride } : {
      npc_mode: state.draftConfig.npc_mode,
      npc: state.draftConfig.npc,
      npc_list: state.draftConfig.npc_list,
      levels: state.draftConfig.levels,
      locked_level: state.draftConfig.locked_level,
      loop_npcs: !!state.draftConfig.loop_npcs,
      max_battles: Number(state.draftConfig.max_battles) || 0,
      battles_per_stage: Number(state.draftConfig.battles_per_stage) || 0,
      count_mode: state.draftConfig.count_mode,
      deck: Number(state.draftConfig.deck) || 0,
      map_decks: state.draftConfig.map_decks || {},
      persist_map_decks: !!$("chkPersistMapDecks").checked,
    };
    try {
      const res = await apiPost("/api/config/session", payload);
      if (!patchOverride) {
        state.isDirty = false;
      }
      applyLiveState(res.state);
      if (patchOverride) {
        updateDirtyBadge();
      }
      showToast(res.hot_applied ? "策略已热更新并立即生效" : "策略已保存，将在启动后生效");
    } catch (err) {
      showToast(err.message, "err");
    }
  }

  async function applyHotRuntimePatch(patch, toastMsg = null, opts = {}) {
    const { clearRuntimeDirty = false } = opts || {};
    try {
      const res = await apiPost("/api/config/runtime", patch);
      if (res.state) {
        if (clearRuntimeDirty) {
          state.runtimeDirty = false;
          state.runtimeDraft = pickRuntimeConfig(res.state.config || {});
        }
        applyLiveState(res.state);
      }
      if (toastMsg) {
        showToast(toastMsg);
      } else if (toastMsg === null) {
        showToast(res.hot_applied ? "运行参数已热更新并立即生效" : "运行参数已保存，将在启动后生效");
      }
    } catch (err) {
      showToast(err.message, "err");
    }
  }

  function flashPadButton(el) {
    if (!el) return;
    el.classList.remove("is-pressed");
    void el.offsetWidth;
    el.classList.add("is-pressed");
    if (el._pressTimer) clearTimeout(el._pressTimer);
    el._pressTimer = setTimeout(() => {
      el.classList.remove("is-pressed");
    }, 160);
  }

  async function sendGamepadButton(button, triggerEl, { showSuccessToast = false } = {}) {
    const payload = { button, repeat: 1 };
    const longChk = $("chkPadLongPress");
    if (longChk && longChk.checked) {
      payload.hold_ms = 1000;
    }
    try {
      const res = await apiPost("/api/control/press", payload);
      flashPadButton(triggerEl);
      const effHold = res.hold_ms != null ? `${res.hold_ms}ms` : "";
      const nowStr = new Date().toLocaleTimeString("zh-CN", { hour12: false });
      const lastEl = $("padLastSent");
      if (lastEl) {
        lastEl.textContent = `最近发送: ${res.button || button}${effHold ? ` (${effHold})` : ""} · ${nowStr}`;
      }
      if (showSuccessToast) {
        showToast(`已发送 ${res.button || button}${effHold ? ` (${effHold})` : ""}`);
      }
    } catch (err) {
      showToast(err.message, "err");
    }
  }

  const STICK_CENTER = 128;
  const STICK_DEADZONE = 0.08;
  const STICK_THROTTLE_MS = 50;
  const STICK_HEARTBEAT_MS = 160;

  const stickState = {
    lx: STICK_CENTER,
    ly: STICK_CENTER,
    rx: STICK_CENTER,
    ry: STICK_CENTER,
    hidReady: false,
    left: { pointerId: null, dragging: false },
    right: { pointerId: null, dragging: false },
    inFlight: false,
    pendingPayload: null,
    lastSendTs: 0,
    throttleTimer: null,
    heartbeatTimer: null,
  };

  function axisFromNorm(v) {
    const clamped = Math.max(-1, Math.min(1, v));
    const raw = clamped <= 0
      ? Math.round(STICK_CENTER + clamped * STICK_CENTER)
      : Math.round(STICK_CENTER + clamped * (255 - STICK_CENTER));
    return Math.max(0, Math.min(255, raw));
  }

  function areSticksDeflected() {
    return (
      stickState.lx !== STICK_CENTER
      || stickState.ly !== STICK_CENTER
      || stickState.rx !== STICK_CENTER
      || stickState.ry !== STICK_CENTER
    );
  }

  function updateStickVisual(side, nx, ny) {
    const pad = $(side === "left" ? "stickLeft" : "stickRight");
    const knob = $(side === "left" ? "stickLeftKnob" : "stickRightKnob");
    if (pad && knob) {
      const maxTravel = Math.max(12, (pad.clientWidth - knob.offsetWidth) / 2);
      knob.style.transform = `translate(${(nx * maxTravel).toFixed(1)}px, ${(ny * maxTravel).toFixed(1)}px)`;
    }
    if ($("stickReadoutL")) $("stickReadoutL").textContent = `L ${stickState.lx},${stickState.ly}`;
    if ($("stickReadoutR")) $("stickReadoutR").textContent = `R ${stickState.rx},${stickState.ry}`;
  }

  function currentStickPayload(release = false) {
    return {
      lx: stickState.lx,
      ly: stickState.ly,
      rx: stickState.rx,
      ry: stickState.ry,
      release: !!release,
    };
  }

  function stopStickHeartbeat() {
    if (stickState.heartbeatTimer) {
      clearInterval(stickState.heartbeatTimer);
      stickState.heartbeatTimer = null;
    }
  }

  function ensureStickHeartbeat() {
    const need = stickState.hidReady
      && (stickState.left.dragging || stickState.right.dragging || areSticksDeflected());
    if (!need) {
      stopStickHeartbeat();
      return;
    }
    if (!stickState.heartbeatTimer) {
      stickState.heartbeatTimer = setInterval(() => {
        if (!stickState.hidReady || (!stickState.left.dragging && !stickState.right.dragging && !areSticksDeflected())) {
          stopStickHeartbeat();
          return;
        }
        sendStickPayload(currentStickPayload(false), false);
      }, STICK_HEARTBEAT_MS);
    }
  }

  async function flushStickQueue() {
    if (stickState.inFlight || !stickState.pendingPayload) return;
    if (!stickState.hidReady) {
      stickState.pendingPayload = null;
      return;
    }
    const payload = stickState.pendingPayload;
    stickState.pendingPayload = null;
    stickState.inFlight = true;
    stickState.lastSendTs = performance.now();
    try {
      const res = await apiPost("/api/control/stick", payload);
      const nowStr = new Date().toLocaleTimeString("zh-CN", { hour12: false });
      const lastEl = $("padLastSent");
      if (lastEl) {
        lastEl.textContent = payload.release || !res.active
          ? `最近发送: 摇杆归中 · ${nowStr}`
          : `最近发送: 摇杆 L(${res.lx},${res.ly}) R(${res.rx},${res.ry}) · ${nowStr}`;
      }
    } catch (err) {
      showToast(err.message, "err");
    } finally {
      stickState.inFlight = false;
      if (stickState.pendingPayload) {
        if (stickState.pendingPayload.release) {
          flushStickQueue();
        } else {
          const wait = Math.max(0, STICK_THROTTLE_MS - (performance.now() - stickState.lastSendTs));
          if (wait === 0) {
            flushStickQueue();
          } else if (!stickState.throttleTimer) {
            stickState.throttleTimer = setTimeout(() => {
              stickState.throttleTimer = null;
              flushStickQueue();
            }, wait);
          }
        }
      }
    }
  }

  function sendStickPayload(payload, immediate = false) {
    if (!stickState.hidReady) return;
    stickState.pendingPayload = payload;
    if (immediate) {
      if (stickState.throttleTimer) {
        clearTimeout(stickState.throttleTimer);
        stickState.throttleTimer = null;
      }
      flushStickQueue();
      return;
    }
    if (stickState.inFlight) return;
    const elapsed = performance.now() - stickState.lastSendTs;
    if (elapsed >= STICK_THROTTLE_MS) {
      if (stickState.throttleTimer) {
        clearTimeout(stickState.throttleTimer);
        stickState.throttleTimer = null;
      }
      flushStickQueue();
    } else if (!stickState.throttleTimer) {
      stickState.throttleTimer = setTimeout(() => {
        stickState.throttleTimer = null;
        flushStickQueue();
      }, STICK_THROTTLE_MS - elapsed);
    }
  }

  function resetAllSticks(sendRelease = false) {
    const canSend = stickState.hidReady && !!sendRelease;
    for (const side of ["left", "right"]) {
      stickState[side].dragging = false;
      stickState[side].pointerId = null;
      const pad = $(side === "left" ? "stickLeft" : "stickRight");
      if (pad) pad.classList.remove("is-dragging");
    }
    stickState.lx = STICK_CENTER;
    stickState.ly = STICK_CENTER;
    stickState.rx = STICK_CENTER;
    stickState.ry = STICK_CENTER;
    updateStickVisual("left", 0, 0);
    updateStickVisual("right", 0, 0);
    stopStickHeartbeat();
    if (stickState.throttleTimer) {
      clearTimeout(stickState.throttleTimer);
      stickState.throttleTimer = null;
    }
    stickState.pendingPayload = null;
    if (canSend) {
      sendStickPayload(currentStickPayload(true), true);
    }
  }

  function bindStickPad(side, padEl) {
    if (!padEl) return;
    const slot = stickState[side];
    const knob = $(side === "left" ? "stickLeftKnob" : "stickRightKnob");

    const updateFromClient = (clientX, clientY) => {
      const rect = padEl.getBoundingClientRect();
      const knobW = knob ? knob.offsetWidth : 34;
      const radius = Math.max(12, (rect.width - knobW) / 2);
      let dx = clientX - (rect.left + rect.width / 2);
      let dy = clientY - (rect.top + rect.height / 2);
      let dist = Math.hypot(dx, dy);
      if (dist > radius) {
        dx = (dx / dist) * radius;
        dy = (dy / dist) * radius;
        dist = radius;
      }
      let nx = dx / radius;
      let ny = dy / radius;
      if ((dist / radius) < STICK_DEADZONE) {
        nx = 0;
        ny = 0;
      }
      const ax = axisFromNorm(nx);
      const ay = axisFromNorm(ny);
      if (side === "left") {
        stickState.lx = ax;
        stickState.ly = ay;
      } else {
        stickState.rx = ax;
        stickState.ry = ay;
      }
      updateStickVisual(side, nx, ny);
    };

    const finishDrag = (e) => {
      if (!slot.dragging) return;
      if (e && e.pointerId != null && e.pointerId !== slot.pointerId) return;
      slot.dragging = false;
      slot.pointerId = null;
      padEl.classList.remove("is-dragging");
      if (side === "left") {
        stickState.lx = STICK_CENTER;
        stickState.ly = STICK_CENTER;
      } else {
        stickState.rx = STICK_CENTER;
        stickState.ry = STICK_CENTER;
      }
      updateStickVisual(side, 0, 0);
      ensureStickHeartbeat();
      sendStickPayload(currentStickPayload(!areSticksDeflected()), true);
    };

    padEl.addEventListener("pointerdown", (e) => {
      if (!stickState.hidReady) return;
      if (e.pointerType === "mouse" && e.button !== 0) return;
      e.preventDefault();
      slot.pointerId = e.pointerId;
      slot.dragging = true;
      padEl.classList.add("is-dragging");
      try {
        padEl.setPointerCapture(e.pointerId);
      } catch (_err) {}
      updateFromClient(e.clientX, e.clientY);
      ensureStickHeartbeat();
      sendStickPayload(currentStickPayload(false), true);
    });

    padEl.addEventListener("pointermove", (e) => {
      if (!slot.dragging || e.pointerId !== slot.pointerId) return;
      e.preventDefault();
      updateFromClient(e.clientX, e.clientY);
      sendStickPayload(currentStickPayload(false), false);
    });

    padEl.addEventListener("pointerup", finishDrag);
    padEl.addEventListener("pointercancel", finishDrag);
    padEl.addEventListener("lostpointercapture", finishDrag);
  }

  function wireEvents() {
    // Launch & Topbar
    $("launchSourceSelect").addEventListener("change", () => {
      if ($("launchSourceSelect").value) {
        $("launchSourceCustom").value = "";
      }
    });
    $("btnLaunchStart").addEventListener("click", handleStartRuntime);
    $("btnStartStop").addEventListener("click", () => {
      const running = state.liveState && (state.liveState.status === "RUNNING" || state.liveState.status === "STARTING");
      if (running) handleStopRuntime();
      else handleStartRuntime();
    });

    $("btnRefreshDevices").addEventListener("click", async () => {
      try {
        const data = await apiGet("/api/devices?refresh=1");
        state.devices = data;
        renderDeviceOptions();
        showToast("已刷新视频与串口设备列表");
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    $("btnAutoToggle").addEventListener("click", async () => {
      if (!state.liveState) return;
      try {
        const res = await apiPost("/api/control/auto", { enabled: !state.liveState.auto_enabled });
        applyLiveState(res.state);
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    $("btnEstop").addEventListener("click", async () => {
      resetAllSticks(false);
      try {
        const res = await apiPost("/api/control/estop");
        applyLiveState(res.state);
        showToast("已急停并清空硬件队列", "err");
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    // Video Toolbar
    $("btnToggleDebug").addEventListener("click", () => {
      const cur = !!(state.liveConfig && state.liveConfig.debug_overlay);
      applyHotRuntimePatch(
        { debug_overlay: !cur },
        !cur ? "已开启 Debug 叠加层" : "已切至纯净原画",
        { clearRuntimeDirty: false }
      );
    });
    $("videoStream").addEventListener("error", () => {
      setTimeout(() => {
        if (state.liveState && state.liveState.status === "RUNNING") {
          state.streamActiveUrl = "";
          syncStreamElement(state.liveState);
        }
      }, 900);
    });
    $("btnSnapshot").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/actions/snapshot");
        showToast(`已保存截图: ${res.filename}`);
      } catch (err) {
        showToast(err.message, "err");
      }
    });
    $("btnSaveMatch").addEventListener("click", async () => {
      try {
        await apiPost("/api/actions/save-match");
        showToast("已永久保存当前对局数据");
      } catch (err) {
        showToast(err.message, "err");
      }
    });
    $("btnSwitchMap").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/actions/switch-map");
        showToast(`已切换地图 -> ${res.map_name}`);
      } catch (err) {
        showToast(err.message, "err");
      }
    });
    $("btnFullscreen").addEventListener("click", () => {
      const vp = $("videoViewport");
      if (!document.fullscreenElement) vp.requestFullscreen?.();
      else document.exitFullscreen?.();
    });

    // Tabs
    for (const tab of document.querySelectorAll(".dock-tab")) {
      tab.addEventListener("click", () => {
        state.activeTab = tab.dataset.tab;
        for (const t of document.querySelectorAll(".dock-tab")) t.classList.toggle("active", t === tab);
        for (const p of document.querySelectorAll(".tab-pane")) p.classList.remove("active");
        $(`tab-${state.activeTab}`).classList.add("active");
        if (state.activeTab === "stats") refreshStats();
      });
    }

    // Logs filter
    for (const chip of $("logFilterGroup").querySelectorAll(".chip")) {
      chip.addEventListener("click", () => {
        state.logFilter = chip.dataset.cat;
        for (const c of $("logFilterGroup").querySelectorAll(".chip")) c.classList.toggle("active", c === chip);
        renderLogsFeed(true);
      });
    }
    $("btnClearLogsUi").addEventListener("click", () => {
      state.logs = [];
      renderLogsFeed(true);
    });

    // Stats controls
    for (const btn of $("statsScopeSeg").querySelectorAll(".seg-btn")) {
      btn.addEventListener("click", () => {
        state.statsScope = btn.dataset.scope;
        for (const b of $("statsScopeSeg").querySelectorAll(".seg-btn")) b.classList.toggle("active", b === btn);
        refreshStats();
      });
    }
    for (const chip of $("statsGroupSeg").querySelectorAll(".chip")) {
      chip.addEventListener("click", () => {
        state.statsGroupBy = chip.dataset.group;
        for (const c of $("statsGroupSeg").querySelectorAll(".chip")) c.classList.toggle("active", c === chip);
        refreshStats();
      });
    }
    $("btnRefreshStats").addEventListener("click", refreshStats);
    $("btnExportStats").addEventListener("click", async () => {
      try {
        await apiPost("/api/actions/export-stats");
        showToast("已导出胜率报告到 debug_output/stats/");
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    // Virtual Gamepad & Advanced Settings
    $("btnPairLr").addEventListener("click", async () => {
      try {
        await apiPost("/api/control/pair");
        flashPadButton($("btnPairLr"));
        const nowStr = new Date().toLocaleTimeString("zh-CN", { hour12: false });
        if ($("padLastSent")) {
          $("padLastSent").textContent = `最近发送: L+R+A 配对 · ${nowStr}`;
        }
        showToast("已发送 L+R+A 配对指令");
      } catch (err) {
        showToast(err.message, "err");
      }
    });
    if ($("btnSendZrZl")) {
      $("btnSendZrZl").addEventListener("click", () => {
        sendGamepadButton("ZR+ZL", $("btnSendZrZl"), { showSuccessToast: true });
      });
    }
    for (const btn of document.querySelectorAll(".pad-btn[data-btn]")) {
      btn.addEventListener("click", () => {
        sendGamepadButton(btn.dataset.btn, btn, { showSuccessToast: false });
      });
    }
    bindStickPad("left", $("stickLeft"));
    bindStickPad("right", $("stickRight"));
    if ($("btnCenterSticks")) {
      $("btnCenterSticks").addEventListener("click", () => {
        resetAllSticks(true);
      });
    }
    window.addEventListener("blur", () => {
      if (stickState.left.dragging || stickState.right.dragging || areSticksDeflected()) {
        resetAllSticks(true);
      }
    });
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && (stickState.left.dragging || stickState.right.dragging || areSticksDeflected())) {
        resetAllSticks(true);
      }
    });
    const bindRuntimeCheckbox = (id, key, invert = false) => {
      $(id).addEventListener("change", () => {
        if (!state.runtimeDraft) state.runtimeDraft = pickRuntimeConfig(state.liveConfig || {});
        state.runtimeDraft[key] = invert ? !$(id).checked : $(id).checked;
        updateRuntimeDirtyBadge();
      });
    };
    bindRuntimeCheckbox("advSaveLosses", "save_losses", false);
    bindRuntimeCheckbox("advSaveWins", "save_wins", false);
    bindRuntimeCheckbox("advAutoRecord", "auto_record", false);
    bindRuntimeCheckbox("advAutoMap", "no_auto_map", true);
    bindRuntimeCheckbox("advSaveAutoMaps", "no_save_auto_maps", true);

    const bindRuntimeNumber = (id, key) => {
      $(id).addEventListener("input", () => {
        if (!state.runtimeDraft) state.runtimeDraft = pickRuntimeConfig(state.liveConfig || {});
        const raw = $(id).value.trim();
        state.runtimeDraft[key] = raw === "" ? "" : Number(raw);
        updateRuntimeDirtyBadge();
      });
    };
    bindRuntimeNumber("advFpsLimit", "fps_limit");
    bindRuntimeNumber("advHoldMs", "hold_ms");
    bindRuntimeNumber("advReleaseMs", "release_ms");
    bindRuntimeNumber("advSettleMs", "settle_ms");
    bindRuntimeNumber("advRolloutBudget", "rollout_budget");
    bindRuntimeNumber("advRolloutThreads", "rollout_threads");

    $("advWeightsSelect").addEventListener("change", () => {
      const liveW = (state.liveConfig && state.liveConfig.weights_path) || "";
      state.weightsDirty = $("advWeightsSelect").value !== liveW;
    });

    $("btnApplyRuntime").addEventListener("click", () => {
      applyHotRuntimePatch(
        {
          save_losses: $("advSaveLosses").checked,
          save_wins: $("advSaveWins").checked,
          auto_record: $("advAutoRecord").checked,
          no_auto_map: !$("advAutoMap").checked,
          no_save_auto_maps: !$("advSaveAutoMaps").checked,
          fps_limit: Number($("advFpsLimit").value) || 30,
          hold_ms: Number($("advHoldMs").value) || 48,
          release_ms: Number($("advReleaseMs").value) || 56,
          settle_ms: Number($("advSettleMs").value) || 220,
          rollout_budget:
            $("advRolloutBudget").value === "" ? 1600 : Math.max(0, Number($("advRolloutBudget").value)),
          rollout_threads:
            $("advRolloutThreads").value === "" ? 0 : Math.max(0, Number($("advRolloutThreads").value)),
        },
        null,
        { clearRuntimeDirty: true }
      );
    });
    $("btnReloadWeights").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/actions/reload-weights", {
          weights_path: $("advWeightsSelect").value,
        });
        state.weightsDirty = false;
        if (res.state) applyLiveState(res.state);
        showToast(res.reloaded ? `已热重载权重: ${res.source}` : "已保存权重选择");
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    // Right Sidebar Hot-Controls
    $("btnApplyHot").addEventListener("click", () => applyHotSessionConfig(null));
    $("btnRevertHot").addEventListener("click", () => {
      if (!state.liveConfig) return;
      state.draftConfig = deepClone(state.liveConfig);
      state.isDirty = false;
      syncDraftToUi();
      showToast("已还原为当前运行中的配置");
    });

    for (const btn of $("npcModeSeg").querySelectorAll(".seg-btn")) {
      btn.addEventListener("click", () => {
        if (!state.draftConfig) return;
        state.draftConfig.npc_mode = btn.dataset.mode;
        syncDraftToUi();
      });
    }
    $("inputNpcSingle").addEventListener("input", () => {
      if (!state.draftConfig) return;
      state.draftConfig.npc = $("inputNpcSingle").value;
      syncDraftToUi();
    });
    $("inputNpcList").addEventListener("input", () => {
      if (!state.draftConfig) return;
      state.draftConfig.npc_list = $("inputNpcList").value;
      syncDraftToUi();
    });
    $("chkLoopNpcs").addEventListener("change", () => {
      if (!state.draftConfig) return;
      state.draftConfig.loop_npcs = $("chkLoopNpcs").checked;
      syncDraftToUi();
    });

    for (const btn of $("levelButtons").querySelectorAll(".pill-btn")) {
      btn.addEventListener("click", () => {
        if (!state.draftConfig) return;
        const lv = btn.dataset.lv;
        if (lv === "0") {
          state.draftConfig.levels = "0";
          syncDraftToUi();
          return;
        }
        const cur = (state.draftConfig.levels || "0")
          .split(",")
          .map((s) => s.trim())
          .filter((x) => x && x !== "0");
        const idx = cur.indexOf(lv);
        if (idx >= 0) cur.splice(idx, 1);
        else cur.push(lv);
        state.draftConfig.levels = cur.length > 0 ? cur.join(",") : "0";
        syncDraftToUi();
      });
    }
    $("inputLevelsCustom").addEventListener("input", () => {
      if (!state.draftConfig) return;
      state.draftConfig.levels = $("inputLevelsCustom").value;
      updateDirtyBadge();
    });
    for (const btn of $("lockedPolicySeg").querySelectorAll(".seg-btn")) {
      btn.addEventListener("click", () => {
        if (!state.draftConfig) return;
        state.draftConfig.locked_level = btn.dataset.pol;
        syncDraftToUi();
      });
    }
    for (const btn of $("countModeSeg").querySelectorAll(".seg-btn")) {
      btn.addEventListener("click", () => {
        if (!state.draftConfig) return;
        state.draftConfig.count_mode = btn.dataset.cnt;
        syncDraftToUi();
      });
    }

    for (const btn of document.querySelectorAll(".step-btn")) {
      btn.addEventListener("click", () => {
        if (!state.draftConfig) return;
        const field = btn.dataset.target;
        const delta = parseInt(btn.dataset.delta, 10);
        const cur = parseInt(state.draftConfig[field], 10) || 0;
        state.draftConfig[field] = Math.max(0, cur + delta);
        syncDraftToUi();
      });
    }
    $("inputMaxBattles").addEventListener("input", () => {
      if (!state.draftConfig) return;
      state.draftConfig.max_battles = Math.max(0, parseInt($("inputMaxBattles").value, 10) || 0);
      syncDraftToUi();
    });
    $("inputStageBattles").addEventListener("input", () => {
      if (!state.draftConfig) return;
      state.draftConfig.battles_per_stage = Math.max(0, parseInt($("inputStageBattles").value, 10) || 0);
      syncDraftToUi();
    });

    for (const chip of $("maxPresets").querySelectorAll("[data-val]")) {
      chip.addEventListener("click", () => {
        if (!state.draftConfig) return;
        state.draftConfig.max_battles = parseInt(chip.dataset.val, 10) || 0;
        syncDraftToUi();
      });
    }
    for (const chip of $("maxPresets").querySelectorAll("[data-add]")) {
      chip.addEventListener("click", () => {
        if (!state.draftConfig) return;
        const add = parseInt(chip.dataset.add, 10) || 0;
        const prog = (state.liveState && state.liveState.session && state.liveState.session.global_progress) || 0;
        const base = Number(state.draftConfig.max_battles) > 0 ? Number(state.draftConfig.max_battles) : prog;
        const nextVal = base + add;
        state.draftConfig.max_battles = nextVal;
        syncDraftToUi();
        applyHotSessionConfig({ max_battles: nextVal });
      });
    }
    for (const chip of $("stagePresets").querySelectorAll("[data-val]")) {
      chip.addEventListener("click", () => {
        if (!state.draftConfig) return;
        state.draftConfig.battles_per_stage = parseInt(chip.dataset.val, 10) || 0;
        syncDraftToUi();
      });
    }

    $("btnResetCounters").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/control/reset-counters");
        applyLiveState(res.state);
        showToast("已重置本轮对局与胜场计数");
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    $("selectDefaultDeck").addEventListener("change", () => {
      if (!state.draftConfig) return;
      state.draftConfig.deck = parseInt($("selectDefaultDeck").value, 10) || 0;
      syncDraftToUi();
    });
    $("btnToggleMapDecks").addEventListener("click", () => {
      $("mapDecksDrawer").classList.toggle("hidden");
    });

    // Global Keyboard Shortcuts
    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code === "Space") {
        if (!$("btnAutoToggle").disabled) {
          e.preventDefault();
          $("btnAutoToggle").click();
        }
      } else if (e.key === "d" || e.key === "D") {
        if (state.liveState && state.liveState.status === "RUNNING") $("btnToggleDebug").click();
      } else if (e.key === "p" || e.key === "P") {
        if (state.liveState && state.liveState.status === "RUNNING") $("btnSnapshot").click();
      } else if (e.key === "s" || e.key === "S") {
        if (state.liveState && state.liveState.status === "RUNNING") $("btnSaveMatch").click();
      } else if (e.key === "c" || e.key === "C") {
        if (!$("btnEstop").disabled) $("btnEstop").click();
      }
    });
  }

  function connectEvents() {
    if (state.eventSource) {
      state.eventSource.close();
    }
    const es = new EventSource("/api/events");
    es.addEventListener("state", (ev) => {
      try {
        const st = JSON.parse(ev.data);
        const prevTot = state.liveState && state.liveState.session ? state.liveState.session.total_battles : 0;
        applyLiveState(st);
        const curTot = st.session ? st.session.total_battles : 0;
        if (curTot !== prevTot && state.activeTab === "stats") {
          refreshStats();
        }
      } catch (_e) {}
    });
    es.addEventListener("log", (ev) => {
      try {
        appendLogItem(JSON.parse(ev.data));
      } catch (_e) {}
    });
    es.onerror = () => {
      es.close();
      setTimeout(connectEvents, 1800);
    };
    state.eventSource = es;
  }

  async function init() {
    wireEvents();
    try {
      const boot = await apiGet("/api/bootstrap");
      state.catalog = boot.catalog || state.catalog;
      state.devices = boot.devices || state.devices;
      state.logs = boot.logs || [];

      renderNpcChips();
      renderDeckCatalogControls();
      applyLiveState(boot.state);
      renderDeviceOptions();
      renderLogsFeed(true);
      if (boot.stats) renderStats(boot.stats);
      connectEvents();
    } catch (err) {
      showToast(`初始化失败: ${err.message}`, "err");
    }
  }

  init();
})();

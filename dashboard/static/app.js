"use strict";

const colors = {
  static: "#c5d0dc",
  least_loaded: "#cf8fff",
  affinity: "#54d6a1",
  finance: "#45a7ff",
  coding: "#ff9a43",
};
const events = [];
const queuedEvents = [];
const statsHistory = [];
let currentStats = null;
let currentStatus = {};
let demoState = {};
let animationPending = false;
let config = null;

const byId = (id) => document.getElementById(id);
const fmt = (value, digits = 2) =>
  value === null || value === undefined || !Number.isFinite(Number(value))
    ? "n/a"
    : Number(value).toFixed(digits);

function setDot(id, state) {
  const dot = byId(id);
  dot.className = `dot ${state === "connected" || state === "replay" ? "green" :
    state === "down" ? "red" : "amber"}`;
}

function appendEvent(event) {
  queuedEvents.push(event);
  if (queuedEvents.length > 2000) queuedEvents.splice(0, queuedEvents.length - 2000);
  if (!animationPending) {
    animationPending = true;
    requestAnimationFrame(() => {
      // Keep the newest events: drop anything older than the 30 s timeline first, then the
      // oldest beyond the cap. (Dropping new events once the buffer filled froze the timeline.)
      events.push(...queuedEvents.splice(0));
      const cutoff = Date.now() / 1000 - 35;
      let stale = 0;
      while (stale < events.length && Number(events[stale].t) < cutoff) stale += 1;
      if (stale) events.splice(0, stale);
      if (events.length > 2000) events.splice(0, events.length - 2000);
      animationPending = false;
      drawEvents();
    });
  }
}

function canvasContext(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(1, canvas.clientWidth);
  const height = Math.max(1, canvas.clientHeight);
  if (canvas.width !== Math.round(width * ratio) ||
      canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { ctx, width, height };
}

function drawEvents() {
  const canvas = byId("events");
  const { ctx, width, height } = canvasContext(canvas);
  const left = 60;
  const right = width - 18;
  const top = 20;
  const bottom = height - 24;
  const now = Date.now() / 1000;
  const start = now - 30;
  ctx.clearRect(0, 0, width, height);
  ctx.font = "16px system-ui";
  ctx.fillStyle = "#f3f6fa";
  ctx.fillText("GPU 0", 10, top + 5);
  ctx.fillText("GPU 1", 10, bottom + 5);
  ctx.strokeStyle = "#536273";
  ctx.beginPath();
  ctx.moveTo(left, top);
  ctx.lineTo(right, top);
  ctx.moveTo(left, bottom);
  ctx.lineTo(right, bottom);
  ctx.stroke();
  [0, 10, 20, 30].forEach((seconds) => {
    const x = right - (seconds / 30) * (right - left);
    ctx.strokeStyle = "#2c3947";
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.fillStyle = "#c1ccd8";
    ctx.fillText(`${30 - seconds}s`, x - 16, height - 4);
  });
  events.forEach((event) => {
    const timestamp = Number(event.t);
    const replica = Number(event.replica);
    if (!Number.isFinite(timestamp) || timestamp < start ||
        timestamp > now || (replica !== 0 && replica !== 1)) return;
    const x = left + ((timestamp - start) / 30) * (right - left);
    const y = replica === 0 ? top : bottom;
    ctx.fillStyle = colors[event.domain] || "#f3f6fa";
    if (event.domain === "coding") {
      ctx.fillRect(x - 5, y - 5, 10, 10);
    } else {
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fill();
    }
    if (String(event.session_id || "").startsWith("chat-")) {
      ctx.strokeStyle = "#ffffff";
      ctx.fillStyle = "#ffffff";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(x, y, 11, 0, Math.PI * 2);
      ctx.stroke();
      ctx.font = "bold 13px system-ui";
      ctx.fillText("you", x - 11, y === top ? y + 26 : y - 16);
      ctx.font = "16px system-ui";
    }
    if (event.reason === "rebalance") {
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 9, 0, Math.PI * 2);
      ctx.stroke();
    }
  });
}

function drawLineChart(canvasId, series, options = {}) {
  const canvas = byId(canvasId);
  const { ctx, width, height } = canvasContext(canvas);
  ctx.clearRect(0, 0, width, height);
  const left = 56;
  const right = width - 16;
  const top = 20;
  const bottom = height - 30;
  ctx.font = "15px system-ui";
  ctx.fillStyle = "#dbe6f2";
  ctx.strokeStyle = "#536273";
  ctx.beginPath();
  ctx.moveTo(left, top);
  ctx.lineTo(left, bottom);
  ctx.lineTo(right, bottom);
  ctx.stroke();
  if (series.length === 0) {
    ctx.fillStyle = "#c1ccd8";
    ctx.fillText("n/a", left + 10, top + 25);
    return;
  }
  const times = series.map((item) => item.t);
  const maxTime = Math.max(...times);
  const minTime = maxTime - 120;
  const values = series.flatMap((item) => options.value(item))
    .filter((value) => Number.isFinite(value));
  const minValue = options.min ?? 0;
  const maxValue = options.max ?? Math.max(1, ...values) * 1.1;
  const x = (time) => left + ((time - minTime) / 120) * (right - left);
  const y = (value) => bottom - ((value - minValue) / (maxValue - minValue)) *
    (bottom - top);
  [0, 0.5, 1].forEach((fraction) => {
    const ypos = bottom - fraction * (bottom - top);
    ctx.strokeStyle = "#2c3947";
    ctx.beginPath();
    ctx.moveTo(left, ypos);
    ctx.lineTo(right, ypos);
    ctx.stroke();
    ctx.fillStyle = "#c1ccd8";
    const labelValue = minValue + fraction * (maxValue - minValue);
    ctx.fillText(options.label(labelValue), 4, ypos + 5);
  });
  if (Number.isFinite(options.hline)) {
    ctx.strokeStyle = "#8a97a6";
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    ctx.moveTo(left, y(options.hline));
    ctx.lineTo(right, y(options.hline));
    ctx.stroke();
    ctx.setLineDash([]);
  }
  const markers = currentStats?.switch_times || [];
  markers.forEach((timestamp) => {
    if (timestamp >= minTime && timestamp <= maxTime) {
      ctx.strokeStyle = "#ffe078";
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(x(timestamp), top);
      ctx.lineTo(x(timestamp), bottom);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  });
  for (const [key, color] of Object.entries(options.lines)) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    let active = false;
    series.forEach((item) => {
      const value = options.get(item, key);
      if (!Number.isFinite(value)) {
        active = false;
        return;
      }
      if (!active) {
        ctx.moveTo(x(item.t), y(value));
        active = true;
      } else {
        ctx.lineTo(x(item.t), y(value));
      }
    });
    ctx.stroke();
  }
  ctx.fillStyle = "#c1ccd8";
  ctx.fillText("120 s", left, height - 5);
  ctx.fillText("now", right - 28, height - 5);
}

function drawCharts() {
  drawLineChart("hit-chart", statsHistory, {
    min: 0,
    max: 1,
    value: (item) => item.replicas.map((replica) => replica.hit_rate),
    label: (value) => `${Math.round(value * 100)}%`,
    lines: { "0": "#45a7ff", "1": "#ff9a43", overall: "#ffe078" },
    get: (item, key) => key === "overall"
      ? item.overall_hit_rate
      : item.replicas[Number(key)]?.hit_rate,
  });
  const policyLines = {
    static: colors.static,
    least_loaded: colors.least_loaded,
    affinity: colors.affinity,
  };
  drawLineChart("attainment-chart", statsHistory, {
    min: 0,
    max: 1,
    hline: 0.9,
    value: (item) => [item.slo_attainment],
    label: (value) => `${Math.round(value * 100)}%`,
    lines: policyLines,
    get: (item, key) => item.policy === key ? item.slo_attainment : null,
  });
  drawLineChart("outcome-chart", statsHistory, {
    min: 0,
    max: Math.max(
      1,
      ...statsHistory.map((item) => item.goodput_rps).filter(Number.isFinite)
    ) * 1.1,
    value: (item) => [item.goodput_rps],
    label: (value) => fmt(value, 1),
    lines: policyLines,
    get: (item, key) => item.policy === key ? item.goodput_rps : null,
  });
}

function renderReplicaTable(stats) {
  const body = byId("replica-rows");
  body.replaceChildren();
  stats.replicas.forEach((replica) => {
    const row = document.createElement("tr");
    const values = [
      `GPU ${replica.replica}`,
      replica.finance_sessions,
      replica.coding_sessions,
      fmt(replica.request_rate),
      replica.hit_rate === null ? "n/a" : `${fmt(replica.hit_rate * 100, 1)}%`,
      fmt(replica.running, 0),
      fmt(replica.waiting, 0),
      replica.kv_cache_usage === null
        ? "n/a"
        : `${fmt(replica.kv_cache_usage * 100, 1)}%`,
    ];
    values.forEach((value) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.appendChild(cell);
    });
    body.appendChild(row);
  });
}

function renderStats(stats) {
  currentStats = stats;
  statsHistory.push(stats);
  const cutoff = Date.now() / 1000 - 120;
  while (statsHistory.length && statsHistory[0].t < cutoff) statsHistory.shift();
  byId("current-policy").textContent = stats.policy || "n/a";
  byId("current-mix").textContent = stats.mix || "n/a";
  byId("current-rate").textContent = fmt(stats.rate, 2);
  byId("outcome-readout").textContent =
    `Goodput: ${fmt(stats.goodput_rps)} req/s · SLO attainment: ` +
    `${stats.slo_attainment === null ? "n/a" : `${fmt(stats.slo_attainment * 100, 1)}%`}`;
  renderReplicaTable(stats);
  drawCharts();
}

function renderStatus(status) {
  currentStatus = { ...currentStatus, ...status };
  setDot("router-dot", currentStatus.router || "reconnecting");
  setDot("backend-0-dot", currentStatus.backend_0 || "reconnecting");
  setDot("backend-1-dot", currentStatus.backend_1 || "reconnecting");
  if (status.warning || status.error || status.message) {
    byId("warning").textContent = status.warning || status.error || status.message;
  }
}

function renderDemoState(value) {
  demoState = value;
  byId("demo-state").textContent = value.state || "idle";
  if (value.policy) byId("current-policy").textContent = value.policy;
  if (value.mix) byId("current-mix").textContent = value.mix;
  if (value.rate !== null && value.rate !== undefined) {
    byId("current-rate").textContent = fmt(value.rate, 2);
  }
  if (value.warning) byId("warning").textContent = value.warning;
  if (value.run) {
    byId("replay-run").hidden = false;
    byId("replay-run").textContent = `recorded run: ${value.run}`;
  }
  if (value.switch_at) {
    currentStats = currentStats || {};
    currentStats.switch_times = [
      ...(currentStats.switch_times || []),
      value.switch_at,
    ];
  }
}

function send(action, payload) {
  const options = {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  };
  return fetch(`/demo/${action}`, options).then(async (response) => {
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || response.statusText);
    renderDemoState(result);
    return result;
  }).catch((error) => {
    byId("warning").textContent = error.message;
    return null;
  });
}

function selectedMix() {
  if (byId("mix").value !== "custom") return byId("mix").value;
  const finance = Number(byId("custom-mix").value);
  return `${finance}_${100 - finance}`;
}

function selectedValues() {
  return {
    policy: byId("policy").value,
    mix: selectedMix(),
    rate: Number(byId("rate").value),
    duration_s: Number(byId("duration").value),
    think_mean_s: 1,
    seed: 0,
  };
}

function addOptions(select, values) {
  values.forEach((value) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  });
}

async function initialize() {
  config = await fetch("/config").then((response) => response.json());
  addOptions(byId("policy"), config.policies);
  addOptions(byId("mix"), config.mixes);
  const customOption = document.createElement("option");
  customOption.value = "custom";
  customOption.textContent = "custom…";
  byId("mix").appendChild(customOption);
  byId("mix").addEventListener("change", () => {
    byId("custom-mix-wrap").hidden = byId("mix").value !== "custom";
  });
  byId("custom-mix").addEventListener("input", () => {
    const finance = Number(byId("custom-mix").value);
    byId("custom-mix-out").textContent = `${finance}% finance · ${100 - finance}% coding`;
  });
  byId("custom-mix").dispatchEvent(new Event("input"));
  config.rates.forEach((value) => {
    const option = document.createElement("option");
    option.value = value;
    byId("rate-presets").appendChild(option);
  });
  byId("rate").value = config.rates[Math.floor(config.rates.length / 2)];
  byId("rate").max = config.max_rate || Math.max(...config.rates) * 1.5;
  byId("theta").textContent = config.theta;
  byId("window-label").textContent =
    `requests/s meeting the SLO (${config.window} s window)`;
  byId("replay-badge").hidden = !config.replay;
  document.querySelectorAll(".controls button, .controls select, .controls input")
    .forEach((element) => { element.disabled = config.replay; });
  if (config.replay) {
    byId("demo-state").textContent = `REPLAY · ${config.speed}×`;
  }

  const source = new EventSource("/stream");
  source.addEventListener("event", (message) => {
    try {
      appendEvent(JSON.parse(message.data));
    } catch (error) {
      byId("warning").textContent = `Invalid event message: ${error.message}`;
    }
  });
  source.addEventListener("stats", (message) => renderStats(JSON.parse(message.data)));
  source.addEventListener("status", (message) => renderStatus(JSON.parse(message.data)));
  source.addEventListener("demo_state", (message) =>
    renderDemoState(JSON.parse(message.data)));

  byId("start").addEventListener("click", () => send("start", selectedValues()));
  byId("switch").addEventListener("click", () => send("switch", selectedValues()));
  byId("stop").addEventListener("click", () => send("stop"));
  document.querySelectorAll(".presets button").forEach((button) => {
    button.addEventListener("click", () => {
      byId("policy").value = button.dataset.policy;
      byId("mix").value = "50_50";
      send(demoState.state === "running" ? "switch" : "start", selectedValues());
    });
  });
  byId("events").addEventListener("mousemove", (event) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const now = Date.now() / 1000;
    const seconds = 30 * (1 - (event.clientX - rect.left) / rect.width);
    const nearest = events.reduce((best, item) =>
      Math.abs((now - Number(item.t)) - seconds) <
      Math.abs((now - Number(best?.t || 0)) - seconds) ? item : best, null);
    byId("event-tip").textContent = nearest
      ? `${nearest.domain || "unknown"} · GPU ${nearest.replica} · ` +
        `${nearest.policy} · ${nearest.reason}`
      : "";
  });
  window.addEventListener("resize", () => {
    drawEvents();
    drawCharts();
  });
  setInterval(drawEvents, 1000);
}

initialize().catch((error) => {
  byId("warning").textContent = `Dashboard initialization failed: ${error.message}`;
});

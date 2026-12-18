"use strict";
// "Measured results" tab: draws the HPC grid results from /results (dashboard/export_results.py).
// Only recorded measurements are shown; nothing is modelled.

(() => {
  const POLICY_COLOR = { static: "#c5d0dc", least_loaded: "#cf8fff", affinity: "#54d6a1" };
  const POLICY_LABEL = { static: "Static split", least_loaded: "Least-loaded (pool)", affinity: "Affinity (pool)" };
  const DOMAIN_COLOR = { finance: "#45a7ff", coding: "#ff9a43" };
  const NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const mixLabel = (m) => m.replace("_", ":");
  const pct = (v, d = 1) => (v === null || v === undefined || !Number.isFinite(v) ? "n/a" : `${(v * 100).toFixed(d)}%`);
  let data = null;
  let loaded = false;

  // ---- tabs ----------------------------------------------------------------------------
  function showTab(name) {
    const results = name === "results";
    $("live-view").hidden = results;
    $("results-view").hidden = !results;
    $("tab-live").setAttribute("aria-selected", String(!results));
    $("tab-results").setAttribute("aria-selected", String(results));
    if (results && !loaded) load();
    if (results && data) renderAll();
    if (!results) window.dispatchEvent(new Event("resize")); // let the live canvases redraw
    history.replaceState(null, "", results ? "#results" : "#live");
  }
  $("tab-live").addEventListener("click", () => showTab("live"));
  $("tab-results").addEventListener("click", () => showTab("results"));

  async function load() {
    loaded = true;
    try {
      const response = await fetch("/results");
      if (!response.ok) throw new Error((await response.json()).detail || response.statusText);
      data = await response.json();
    } catch (error) {
      $("results-meta").textContent = `Results not available: ${error.message}`;
      return;
    }
    const m = data.meta;
    $("results-meta").textContent =
      `${m.runs} runs · ${m.requests.toLocaleString()} measured requests · ${m.repeats} repeats per point · ` +
      `${m.hardware} · SLO: TTFT ≤ ${m.slo_ttft_s} s and TPOT ≤ ${(m.slo_tpot_s * 1000).toFixed(1)} ms`;
    const select = $("results-mix");
    data.mixes.forEach((mix) => {
      const o = document.createElement("option");
      o.value = mix; o.textContent = mixLabel(mix); select.appendChild(o);
    });
    select.addEventListener("change", renderMixPanels);
    $("res-legend").replaceChildren(...m.policies.map((p) => {
      const span = document.createElement("span");
      span.innerHTML = `<i class="swatch" style="background:${POLICY_COLOR[p]}"></i>${POLICY_LABEL[p]}`;
      return span;
    }));
    renderAll();
  }

  // ---- svg helpers -----------------------------------------------------------------------
  function el(name, attrs = {}, parent = null, text = null) {
    const node = document.createElementNS(NS, name);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== null) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }
  function svg(container, width, height) {
    const s = el("svg", { viewBox: `0 0 ${width} ${height}`, class: "res-svg", role: "img" });
    container.appendChild(s);
    return s;
  }
  const tip = $("res-tip");
  function bindTip(node, html) {
    node.addEventListener("mousemove", (e) => {
      tip.innerHTML = html; tip.hidden = false;
      const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
      tip.style.left = `${x}px`; tip.style.top = `${e.clientY + 14}px`;
    });
    node.addEventListener("mouseleave", () => { tip.hidden = true; });
  }
  function frame(s, box, { xTicks, yTicks, xFmt, yFmt, xScale, yScale, xTitle, yTitle }) {
    yTicks.forEach((v) => {
      el("line", { x1: box.l, x2: box.r, y1: yScale(v), y2: yScale(v), class: "grid" }, s);
      el("text", { x: box.l - 6, y: yScale(v) + 4, "text-anchor": "end" }, s, yFmt(v));
    });
    xTicks.forEach((v) => el("text", { x: xScale(v), y: box.b + 16, "text-anchor": "middle" }, s, xFmt(v)));
    el("line", { x1: box.l, x2: box.r, y1: box.b, y2: box.b, class: "axis" }, s);
    if (xTitle) el("text", { x: (box.l + box.r) / 2, y: box.b + 34, "text-anchor": "middle" }, s, xTitle);
    if (yTitle) el("text", { x: 12, y: (box.t + box.b) / 2, transform: `rotate(-90 12 ${(box.t + box.b) / 2})`, "text-anchor": "middle" }, s, yTitle);
  }
  const cell = (mix, policy, rate) => data.cells.find((c) => c.mix === mix && c.policy === policy && c.rate === rate);

  // ---- 1. attainment vs load, one panel per mix ------------------------------------------
  function renderHeadline() {
    const root = $("res-headline"); root.replaceChildren();
    const W = 420, H = 280, box = { l: 52, r: W - 14, t: 30, b: H - 46 };
    const rates = data.rates, lo = Math.min(...rates), hi = Math.max(...rates);
    const xScale = (v) => box.l + (v - lo) / (hi - lo) * (box.r - box.l);
    const yScale = (v) => box.b - v * (box.b - box.t);
    data.mixes.forEach((mix) => {
      const s = svg(root, W, H);
      el("text", { x: box.l, y: 18, class: "title" }, s, `Mix ${mixLabel(mix)} (finance:coding)`);
      frame(s, box, { xTicks: rates, yTicks: [0, 0.25, 0.5, 0.75, 1], xFmt: String, yFmt: (v) => `${v * 100}%`, xScale, yScale, xTitle: "offered load (new sessions/s)" });
      el("line", { x1: box.l, x2: box.r, y1: yScale(0.9), y2: yScale(0.9), class: "target" }, s);
      data.meta.policies.forEach((p) => {
        const pts = rates.map((r) => cell(mix, p, r)).filter(Boolean);
        const band = pts.map((c) => `${xScale(c.rate)},${yScale(Math.min(1, c.attainment + c.attainment_ci95))}`)
          .concat(pts.slice().reverse().map((c) => `${xScale(c.rate)},${yScale(Math.max(0, c.attainment - c.attainment_ci95))}`));
        el("polygon", { points: band.join(" "), fill: POLICY_COLOR[p], opacity: 0.14 }, s);
        el("polyline", { points: pts.map((c) => `${xScale(c.rate)},${yScale(c.attainment)}`).join(" "), fill: "none", stroke: POLICY_COLOR[p], "stroke-width": 2 }, s);
        pts.forEach((c) => {
          el("circle", { cx: xScale(c.rate), cy: yScale(c.attainment), r: 4, fill: POLICY_COLOR[p], stroke: "#111820", "stroke-width": 2 }, s);
          const hit = el("circle", { cx: xScale(c.rate), cy: yScale(c.attainment), r: 11, class: "hit" }, s);
          bindTip(hit, `<b>${POLICY_LABEL[p]}</b> · mix ${mixLabel(mix)} · ${c.rate} sessions/s<br>` +
            `SLO attainment ${pct(c.attainment)} ± ${pct(c.attainment_ci95)}<br>` +
            `repeats: ${c.attainment_runs.map((v) => pct(v)).join(", ")}<br>` +
            `goodput ${c.goodput.toFixed(2)} req/s · cache hit ${pct(c.cache_hit, 0)}` +
            (c.failed_requests ? `<br>${c.failed_requests} requests timed out` : ""));
        });
      });
    });
  }

  // ---- 2. affinity − static table ------------------------------------------------------------
  function renderDiff() {
    const root = $("res-diff"); root.replaceChildren();
    const table = document.createElement("table"); table.className = "diff-table";
    const head = table.insertRow();
    head.appendChild(Object.assign(document.createElement("th"), { textContent: "mix \\ load" }));
    data.rates.forEach((r) => head.appendChild(Object.assign(document.createElement("th"), { textContent: r })));
    const maxAbs = Math.max(...data.affinity_minus_static.map((d) => Math.abs(d.diff)), 0.01);
    data.mixes.forEach((mix) => {
      const row = table.insertRow();
      row.appendChild(Object.assign(document.createElement("th"), { textContent: mixLabel(mix) }));
      data.rates.forEach((rate) => {
        const d = data.affinity_minus_static.find((x) => x.mix === mix && x.rate === rate);
        const td = row.insertCell();
        if (!d) { td.textContent = "–"; return; }
        const k = Math.min(1, Math.abs(d.diff) / maxAbs) ** 0.6;
        const rgb = d.diff >= 0 ? [84, 214, 161] : [197, 208, 220];
        td.style.background = `rgba(${rgb.join(",")},${0.08 + 0.55 * k})`;
        td.style.color = k > 0.6 ? "#0b1016" : "#f3f6fa";
        td.textContent = `${d.diff >= 0 ? "+" : ""}${(d.diff * 100).toFixed(1)}`;
        if (!d.significant) td.classList.add("ns");
        bindTip(td, `mix ${mixLabel(mix)} · ${rate} sessions/s<br>affinity − static: ${(d.diff * 100).toFixed(1)} ± ${(d.ci95 * 100).toFixed(1)} points` +
          `<br>${d.p === null ? "" : `p = ${d.p.toFixed(4)} · `}${d.significant ? (d.diff > 0 ? "affinity significantly better" : "static significantly better") : "no significant difference"}`);
      });
    });
    root.appendChild(table);
  }

  // ---- 3. capacity bars ------------------------------------------------------------------------
  function renderCapacity() {
    const root = $("res-capacity"); root.replaceChildren();
    const W = 640, H = 290, box = { l: 44, r: W - 10, t: 30, b: H - 40 };
    const s = svg(root, W, H);
    const maxRate = Math.max(...data.rates);
    const yScale = (v) => box.b - v / (maxRate * 1.12) * (box.b - box.t);
    frame(s, box, { xTicks: [], yTicks: [0, 1, 2, 3].filter((v) => v <= maxRate * 1.1), xFmt: String, yFmt: String, xScale: () => 0, yScale });
    const groups = [];
    data.mixes.forEach((mix) => [0.9, 0.95].forEach((target) => groups.push({ mix, target })));
    const gw = (box.r - box.l) / groups.length, bw = (gw - 14) / 3;
    groups.forEach((g, gi) => {
      const x0 = box.l + gi * gw + 7;
      el("text", { x: x0 + gw / 2 - 7, y: box.b + 16, "text-anchor": "middle" }, s, `${mixLabel(g.mix)} · ${Math.round(g.target * 100)}%`);
      data.meta.policies.forEach((p, pi) => {
        const c = data.capacity.find((x) => x.mix === g.mix && x.policy === p && x.target === g.target);
        const v = c && c.max_load !== null ? c.max_load : 0;
        const x = x0 + pi * bw;
        const bar = el("rect", { x: x + 1, y: yScale(v), width: bw - 2, height: Math.max(0, box.b - yScale(v)), rx: 3, fill: POLICY_COLOR[p] }, s);
        el("text", { x: x + bw / 2, y: yScale(v) - 4, "text-anchor": "middle", style: "font-size:10.5px" }, s, c.max_load === null ? "–" : `${c.max_load}${c.at_max_tested ? "+" : ""}`);
        bindTip(bar, `<b>${POLICY_LABEL[p]}</b> · mix ${mixLabel(g.mix)}<br>` + (c.max_load === null
          ? `never reached ${Math.round(g.target * 100)}% at any tested load`
          : `met ${Math.round(g.target * 100)}% up to ${c.max_load} sessions/s${c.at_max_tested ? " (highest tested)" : ""}`));
      });
    });
    el("text", { x: box.l, y: 18 }, s, "sessions/s");
  }

  // ---- 4. per-domain attainment (selected mix) ---------------------------------------------------
  function renderDomain(mix) {
    const root = $("res-domain"); root.replaceChildren();
    $("res-domain-title").textContent = `Per-domain attainment · mix ${mixLabel(mix)}`;
    const W = 560, H = 320, box = { l: 52, r: W - 14, t: 18, b: H - 86 };
    const rates = data.rates, lo = Math.min(...rates), hi = Math.max(...rates);
    const xScale = (v) => box.l + (v - lo) / (hi - lo) * (box.r - box.l);
    const yScale = (v) => box.b - v * (box.b - box.t);
    const s = svg(root, W, H);
    frame(s, box, { xTicks: rates, yTicks: [0, 0.25, 0.5, 0.75, 1], xFmt: String, yFmt: (v) => `${v * 100}%`, xScale, yScale, xTitle: "offered load (new sessions/s)" });
    el("line", { x1: box.l, x2: box.r, y1: yScale(0.9), y2: yScale(0.9), class: "target" }, s);
    ["static", "affinity"].forEach((p) => ["finance", "coding"].forEach((d) => {
      const pts = rates.map((r) => cell(mix, p, r)).filter(Boolean);
      const key = `${d}_attainment`;
      el("polyline", { points: pts.map((c) => `${xScale(c.rate)},${yScale(c[key])}`).join(" "), fill: "none", stroke: POLICY_COLOR[p], "stroke-width": 2, "stroke-dasharray": d === "coding" ? "6 4" : "" }, s);
      pts.forEach((c) => {
        const mark = d === "coding"
          ? el("rect", { x: xScale(c.rate) - 4, y: yScale(c[key]) - 4, width: 8, height: 8, fill: DOMAIN_COLOR[d], stroke: POLICY_COLOR[p], "stroke-width": 2 }, s)
          : el("circle", { cx: xScale(c.rate), cy: yScale(c[key]), r: 4.5, fill: DOMAIN_COLOR[d], stroke: POLICY_COLOR[p], "stroke-width": 2 }, s);
        bindTip(mark, `<b>${POLICY_LABEL[p]}</b> · ${d} requests<br>mix ${mixLabel(mix)} · ${c.rate} sessions/s<br>SLO attainment ${pct(c[key])}`);
      });
    }));
    const lg = [["Static · finance", "static", "finance"], ["Static · coding", "static", "coding"], ["Affinity · finance", "affinity", "finance"], ["Affinity · coding", "affinity", "coding"]];
    lg.forEach(([t, p, d], i) => {
      const x = box.l + (i % 2) * 220, y = box.b + 50 + Math.floor(i / 2) * 18;
      el("line", { x1: x, x2: x + 22, y1: y - 4, y2: y - 4, stroke: POLICY_COLOR[p], "stroke-width": 2, "stroke-dasharray": d === "coding" ? "6 4" : "" }, s);
      el("text", { x: x + 28, y }, s, t);
    });
  }

  // ---- 5. requests on each GPU (selected mix) ------------------------------------------------------
  function renderLoad(mix) {
    const root = $("res-load"); root.replaceChildren();
    $("res-load-title").textContent = `Requests on each GPU · mix ${mixLabel(mix)}`;
    const W = 560, H = 320, box = { l: 52, r: W - 14, t: 18, b: H - 86 };
    const rates = data.rates, lo = Math.min(...rates), hi = Math.max(...rates);
    const series = [
      ["Static · GPU 0 (finance)", "static", "gpu0_requests", ""],
      ["Static · GPU 1 (coding)", "static", "gpu1_requests", "6 4"],
      ["Affinity · GPU 0", "affinity", "gpu0_requests", ""],
      ["Affinity · GPU 1", "affinity", "gpu1_requests", "6 4"],
    ];
    const vals = series.flatMap(([, p, k]) => rates.map((r) => cell(mix, p, r)?.[k])).filter((v) => v > 0);
    const yMin = 0.1, yMax = Math.max(10, ...vals) * 1.3;
    const xScale = (v) => box.l + (v - lo) / (hi - lo) * (box.r - box.l);
    const yScale = (v) => box.b - (Math.log10(Math.max(yMin, v)) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin)) * (box.b - box.t);
    const s = svg(root, W, H);
    frame(s, box, { xTicks: rates, yTicks: [0.1, 1, 10, 100].filter((v) => v <= yMax), xFmt: String, yFmt: (v) => String(v), xScale, yScale, xTitle: "offered load (new sessions/s)" });
    series.forEach(([label, p, key, dash]) => {
      const pts = rates.map((r) => cell(mix, p, r)).filter(Boolean);
      el("polyline", { points: pts.map((c) => `${xScale(c.rate)},${yScale(c[key])}`).join(" "), fill: "none", stroke: POLICY_COLOR[p], "stroke-width": 2, "stroke-dasharray": dash }, s);
      pts.forEach((c) => {
        const dot = el("circle", { cx: xScale(c.rate), cy: yScale(c[key]), r: 4, fill: POLICY_COLOR[p], stroke: "#111820", "stroke-width": 2 }, s);
        bindTip(dot, `<b>${label}</b><br>mix ${mixLabel(mix)} · ${c.rate} sessions/s<br>${c[key].toFixed(1)} requests running + queued`);
      });
    });
    series.forEach(([label, p, , dash], i) => {
      const x = box.l + (i % 2) * 220, y = box.b + 50 + Math.floor(i / 2) * 18;
      el("line", { x1: x, x2: x + 22, y1: y - 4, y2: y - 4, stroke: POLICY_COLOR[p], "stroke-width": 2, "stroke-dasharray": dash }, s);
      el("text", { x: x + 28, y }, s, label);
    });
  }

  function renderMixPanels() {
    const mix = $("results-mix").value || data.mixes[0];
    renderDomain(mix);
    renderLoad(mix);
  }
  function renderAll() {
    renderHeadline();
    renderDiff();
    renderCapacity();
    renderMixPanels();
  }

  if (location.hash === "#results") showTab("results");
})();

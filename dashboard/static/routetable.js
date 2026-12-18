// Live view of the router's session table: which GPU each chat lives on, and why.
(() => {
  const $ = (id) => document.getElementById(id);
  const REASON = {
    new_session: "new chat → less busy GPU",
    affinity_hit: "stayed (its cache is here)",
    rebalance: "moved: GPU gap > θ",
    static: "fixed by domain",
    least_loaded: "sent to less busy GPU",
  };
  const POLICY = { static: "static", least_loaded: "least-loaded", affinity: "affinity" };
  let seen = new Map();
  let timer = null;

  function shortId(id) {
    if (!id) return "?";
    if (id.startsWith("chat-")) return "you";
    const m = id.match(/^s0*(\d+)/);
    return m ? `chat ${m[1]}` : id.slice(0, 12);
  }

  function cell(text, cls) {
    const td = document.createElement("td");
    if (cls) td.className = cls;
    td.textContent = text;
    return td;
  }

  function render(d) {
    if (!d.available) {
      $("rt-policy").textContent = d.why === "replay" ? "replay" : "router offline";
      $("rt-rows").innerHTML =
        `<tr><td colspan="4" class="empty">${d.why === "replay"
          ? "Live table needs the router (not shown in replay)"
          : "Waiting for the router…"}</td></tr>`;
      return;
    }
    const theta = d.theta;
    $("rt-policy").textContent = POLICY[d.policy] || d.policy;
    const inflight = d.inflight || [0, 0];
    const top = Math.max(1, ...inflight);
    [0, 1].forEach((i) => {
      $(`rt-in-${i}`).textContent = inflight[i] ?? 0;
      $(`rt-chats-${i}`).textContent = (d.chats_per_replica || [])[i] ?? 0;
      $(`rt-bar-${i}`).style.width = `${Math.round(((inflight[i] || 0) / top) * 100)}%`;
    });
    const gap = Math.abs((inflight[0] || 0) - (inflight[1] || 0));
    const gapEl = $("rt-gap");
    if (d.policy === "affinity") {
      gapEl.textContent = `In-flight gap ${gap} vs θ = ${theta}: ${gap > theta
        ? "next follow-up on the busier GPU moves"
        : "follow-ups stay on their GPU"} · ${d.moves_total} moves so far`;
      gapEl.classList.toggle("over", gap > theta);
    } else if (d.policy === "static") {
      gapEl.textContent = `In-flight gap ${gap} · static never moves: finance → GPU 0, coding → GPU 1`;
      gapEl.classList.toggle("over", gap > theta);
    } else {
      gapEl.textContent = `In-flight gap ${gap} · every request goes to the less busy GPU, chats scatter`;
      gapEl.classList.remove("over");
    }

    const rows = d.recent || [];
    const body = $("rt-rows");
    if (!rows.length) {
      body.innerHTML = '<tr><td colspan="4" class="empty">Start traffic to fill the table…</td></tr>';
      seen = new Map();
      return;
    }
    const next = new Map();
    body.replaceChildren(...rows.map((r) => {
      const tr = document.createElement("tr");
      const key = `${r.session_id}:${r.turns}`;
      if (!seen.has(key)) tr.classList.add("fresh");
      if (r.reason === "rebalance") tr.classList.add("moved");
      if ((r.session_id || "").startsWith("chat-")) tr.classList.add("you");
      next.set(key, true);
      const name = document.createElement("td");
      const dot = document.createElement("i");
      dot.className = `dom ${r.domain === "finance" ? "finance" : "coding"}`;
      name.append(dot, document.createTextNode(shortId(r.session_id)));
      tr.append(name, cell(String(r.turns)), cell(`GPU ${r.replica}`),
        cell(REASON[r.reason] || r.reason));
      return tr;
    }));
    seen = next;
  }

  async function poll() {
    if (document.hidden || $("live-view").hidden) return;
    try {
      const res = await fetch("/routing-table");
      if (res.ok) render(await res.json());
    } catch (_) { /* dashboard restarting; try again next tick */ }
  }

  poll();
  timer = setInterval(poll, 1000);
  window.addEventListener("beforeunload", () => clearInterval(timer));
})();

"use strict";
// Live chat through the router, with an inspector that shows what happened to the request:
// which GPU the router chose and why, how much of the prompt was reused from the prefix cache,
// and how the time splits into time-to-first-token (queue + prefill) and decode.

(() => {
  const $ = (id) => document.getElementById(id);
  const EXAMPLES = {
    finance: [
      "Revenue was $41.2M in 2018 and $47.9M in 2019. What was the percentage change? Answer with a number.",
      "Classify the sentiment of this headline as positive, negative or neutral: \"Shares slide after the retailer cuts its full-year outlook.\"",
      "Net income fell from 12.4 to 9.1 million. By how much did it decrease, in percent?",
    ],
    coding: [
      "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
      "Explain what this does and fix the bug:\n\ndef mean(xs):\n    return sum(xs) / len(xs) - 1",
      "Write a Python function that checks whether a string is a palindrome, ignoring case and spaces.",
    ],
  };
  let sessionId = newSessionId();
  let messages = [];
  let busy = false;
  let exampleIndex = 0;
  let replayMode = false;

  function newSessionId() {
    const rand = Math.random().toString(36).slice(2, 10);
    return `chat-${Date.now().toString(36)}-${rand}`;
  }

  function addBubble(role, text = "") {
    const empty = document.querySelector(".chat-empty");
    if (empty) empty.remove();
    const bubble = document.createElement("div");
    bubble.className = `bubble ${role}`;
    const body = document.createElement("div");
    body.className = "bubble-text";
    body.textContent = text;
    bubble.appendChild(body);
    $("chat-log").appendChild(bubble);
    $("chat-log").scrollTop = $("chat-log").scrollHeight;
    return bubble;
  }

  function setStep(step, state) {
    const item = document.querySelector(`#pipeline li[data-step="${step}"]`);
    item.classList.remove("active", "done");
    if (state) item.classList.add(state);
  }
  function resetPipeline() {
    ["router", "gpu", "prefill", "decode"].forEach((s) => setStep(s, null));
    $("pl-router").textContent = "picks a GPU";
    $("pl-gpu-name").textContent = "GPU";
    $("pl-gpu").textContent = "Llama 3.1 8B + LoRA adapter";
    $("pl-prefill").textContent = "reads the whole prompt once";
    $("pl-decode").textContent = "writes the reply token by token";
  }

  const REASON = {
    static: "static policy: this domain always goes to its own GPU",
    affinity_hit: "affinity: this conversation stays on the GPU that already caches it",
    new_session: "affinity: new conversation, so it goes to the less busy GPU",
    rebalance: "affinity: its usual GPU was too busy, so it moved",
    least_loaded: "least-loaded: sent to whichever GPU had fewer requests in flight",
  };

  function fmtS(v) {
    if (v === null || v === undefined) return "n/a";
    return v < 1 ? `${Math.round(v * 1000)} ms` : `${v.toFixed(2)} s`;
  }

  function renderDone(info, routed) {
    const prompt = info.prompt_tokens || 0;
    const cached = Math.min(info.cached_tokens || 0, prompt);
    const computed = Math.max(prompt - cached, 0);
    const cachedPct = prompt ? (cached / prompt) * 100 : 0;
    $("insp-prompt").querySelector(".cached").style.width = `${cachedPct}%`;
    $("insp-prompt").querySelector(".computed").style.width = `${100 - cachedPct}%`;
    $("insp-prompt-n").textContent = prompt
      ? `${prompt.toLocaleString()} total · ${cached.toLocaleString()} reused (${cachedPct.toFixed(0)}%)`
      : "";
    const ttft = info.ttft_s || 0;
    const total = info.e2e_s || 0;
    const ttftPct = total ? Math.min(100, (ttft / total) * 100) : 0;
    $("insp-time").querySelector(".ttft").style.width = `${ttftPct}%`;
    $("insp-time").querySelector(".decode").style.width = `${100 - ttftPct}%`;
    $("insp-time-n").textContent = `${fmtS(total)} total`;
    const ttftOk = info.ttft_s !== null && info.ttft_s <= info.slo_ttft_s;
    const tpotOk = info.tpot_s === null || info.tpot_s <= info.slo_tpot_s;
    const rows = [
      ["GPU", `GPU ${routed.replica ?? "?"}`],
      ["Router policy", routed.policy || "n/a"],
      ["Time to first token", `${fmtS(info.ttft_s)} ${ttftOk ? "✓" : "✗"} (SLO ${fmtS(info.slo_ttft_s)})`],
      ["Time per output token", `${info.tpot_s === null ? "n/a" : fmtS(info.tpot_s)} ${tpotOk ? "✓" : "✗"} (SLO ${fmtS(info.slo_tpot_s)})`],
      ["Tokens generated", `${info.output_tokens ?? "n/a"}`],
      ["Speed", info.tpot_s ? `${(1 / info.tpot_s).toFixed(0)} tokens/s` : "n/a"],
    ];
    const dl = $("insp-stats");
    dl.replaceChildren();
    rows.forEach(([k, v]) => {
      dl.appendChild(Object.assign(document.createElement("dt"), { textContent: k }));
      dl.appendChild(Object.assign(document.createElement("dd"), { textContent: v }));
    });
    $("pl-prefill").textContent = `${computed.toLocaleString()} new tokens computed, ${cached.toLocaleString()} reused`;
    $("pl-decode").textContent = `${info.output_tokens ?? "?"} tokens, ${info.tpot_s ? fmtS(info.tpot_s) : "n/a"} each`;
    const turn = messages.filter((m) => m.role === "user").length;
    $("insp-explain").textContent = turn > 1 && cachedPct > 50
      ? `Turn ${turn} of this conversation: ${cachedPct.toFixed(0)}% of the prompt (the earlier turns) was already in GPU ${routed.replica}'s KV cache, so only the new part had to be computed. That is what affinity routing protects.`
      : turn > 1
        ? `Turn ${turn}, but little of the prompt was reused: the conversation's earlier turns were not in this GPU's cache (moved GPU, or evicted under load).`
        : "First turn: nothing is cached yet, so the whole prompt is computed (prefill). Send a follow-up to see the cache reused.";
  }

  function chip(text, cls = "") {
    return Object.assign(document.createElement("span"), { className: `chip ${cls}`, textContent: text });
  }

  async function send(text) {
    if (busy || !text.trim()) return;
    if (replayMode) {
      addBubble("system", "Chat needs the live router; it is off in replay mode.");
      return;
    }
    busy = true;
    $("chat-send").disabled = true;
    const domain = $("chat-domain").value;
    $("chat-domain").disabled = true; // one adapter per conversation
    messages.push({ role: "user", content: text });
    addBubble("user", text);
    const reply = addBubble("assistant");
    const replyText = reply.querySelector(".bubble-text");
    const meta = document.createElement("div");
    meta.className = "bubble-meta";
    reply.appendChild(meta);
    resetPipeline();
    setStep("router", "active");
    let routed = {};
    let answer = "";
    try {
      const response = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, domain, messages, max_tokens: domain === "coding" ? 384 : 128 }),
      });
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(detail.detail || response.statusText);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = buffer.indexOf("\n\n")) >= 0) {
          const block = buffer.slice(0, cut);
          buffer = buffer.slice(cut + 2);
          const type = /^event: (.*)$/m.exec(block)?.[1];
          const dataLine = /^data: (.*)$/m.exec(block)?.[1];
          if (!type || !dataLine) continue;
          const data = JSON.parse(dataLine);
          if (type === "routed") {
            routed = data;
            setStep("router", "done");
            setStep("gpu", "done");
            setStep("prefill", "active");
            $("pl-router").textContent = REASON[data.reason] || data.reason || "routed";
            $("pl-gpu-name").textContent = `GPU ${data.replica}`;
            $("pl-gpu").textContent = `Llama 3.1 8B + ${domain} LoRA adapter`;
            meta.append(chip(`GPU ${data.replica}`, `gpu${data.replica}`), chip(data.reason || "routed"));
          } else if (type === "first") {
            setStep("prefill", "done");
            setStep("decode", "active");
            meta.append(chip(`first token ${fmtS(data.ttft_s)}`));
          } else if (type === "token") {
            answer += data.text;
            replyText.textContent = answer;
            $("chat-log").scrollTop = $("chat-log").scrollHeight;
          } else if (type === "done") {
            setStep("decode", "done");
            renderDone(data, routed);
            const cached = data.prompt_tokens ? Math.round(((data.cached_tokens || 0) / data.prompt_tokens) * 100) : 0;
            meta.append(chip(`${cached}% cached`), chip(`${data.output_tokens} tokens · ${fmtS(data.e2e_s)}`));
          } else if (type === "failed") {
            throw new Error(data.error);
          }
        }
      }
      messages.push({ role: "assistant", content: answer });
    } catch (error) {
      replyText.textContent = `Request failed: ${error.message}`;
      reply.classList.add("error");
      messages.pop(); // drop the unanswered user turn
      resetPipeline();
    } finally {
      busy = false;
      $("chat-send").disabled = false;
    }
  }

  $("chat-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const text = $("chat-input").value;
    $("chat-input").value = "";
    send(text);
  });
  $("chat-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      $("chat-form").requestSubmit();
    }
  });
  $("chat-examples").addEventListener("click", () => {
    const list = EXAMPLES[$("chat-domain").value];
    $("chat-input").value = list[exampleIndex++ % list.length];
    $("chat-input").focus();
  });
  $("chat-new").addEventListener("click", () => {
    sessionId = newSessionId();
    messages = [];
    $("chat-domain").disabled = false;
    $("chat-log").replaceChildren();
    addBubble("system", "New conversation: a new session id, so the router treats it as a new session.");
    resetPipeline();
  });

  fetch("/config").then((r) => r.json()).then((config) => {
    replayMode = Boolean(config.replay);
    if (replayMode) {
      $("chat-panel").classList.add("disabled");
      $("chat-input").disabled = true;
      $("chat-send").disabled = true;
      $("chat-input").placeholder = "Chat is available in live mode (needs the router and GPUs).";
    }
  }).catch(() => {});
})();

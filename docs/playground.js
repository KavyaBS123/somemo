/* opensomem playground: chat on the left, the real memory forming on the right.
   The work happens in pg-worker.js (real opensomem package running in Pyodide). */
{
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const PROV = {
  openai: { provider: "openai", base: "" }, anthropic: { provider: "anthropic", base: "" },
  gemini: { provider: "gemini", base: "" }, groq: { provider: "local", base: "https://api.groq.com/openai/v1" },
  openrouter: { provider: "local", base: "https://openrouter.ai/api/v1" }, custom: { provider: "local", base: null }
};
const log = $("log"), setup = $("setup"), input = $("input"), sendBtn = $("send"), tabp = $("tabp");
let worker = null, loaded = false, busy = false, mode = null, askMode = false;
let ex = null, exStep = 0, snap = null, prevText = new Map(), changed = {}, tab = "graph", hl = new Set(), typingEl = null;
const G = window.d3 && window.PGGraph ? window.PGGraph : null;
const checks = { ok: 0, bad: 0 }, activity = [];

/* ---------- chat helpers ---------- */
const scroll = () => { log.scrollTop = log.scrollHeight; };
function add(el) { log.insertBefore(el, typingEl && typingEl.parentNode === log ? typingEl : null); scroll(); return el; }
function bubble(cls, text) { const d = document.createElement("div"); d.className = "msg " + cls; d.textContent = text; return add(d); }
function sys(kind, html) {
  const d = document.createElement("div"); d.className = "sys " + kind; d.innerHTML = `<i></i><span>${html}</span>`; add(d);
  activity.push({ t: new Date().toTimeString().slice(0, 8), html }); if (tab === "activity") render();
}
function day(label) { const d = document.createElement("div"); d.className = "day"; d.textContent = label; add(d); }
function typing(text) {
  if (!typingEl) { typingEl = document.createElement("div"); typingEl.className = "typing"; }
  typingEl.innerHTML = `<span><i></i><i></i><i></i></span>${esc(text)}`; log.appendChild(typingEl); scroll();
}
function stopTyping() { if (typingEl) typingEl.remove(); }
function setStatus(t, live) { const s = $("status"); s.textContent = t; s.classList.toggle("live", !!live); }
const fmtDate = d => { try { return new Date(d + "T12:00:00").toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" }); } catch (e) { return d; } };
const today = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };

/* ---------- describing steps ---------- */
function stepHtml(m) {
  const who = m.role === "writer" ? "Writer" : "Reader", a = m.args || {};
  if (m.kind === "tool") {
    const q = a.query ? ` for “${esc(a.query)}”` : "", where = a.path_filter ? ` in <code>${esc(a.path_filter)}</code>` : "";
    if (/search/.test(m.tool)) return `<b>${who}</b> searched memory${q}${where}`;
    if (m.tool === "read_memory_file") return `<b>${who}</b> read <code>${esc(a.path || "")}</code>`;
    if (m.tool === "list_memory_files") return `<b>${who}</b> listed <code>${esc(a.path || "all files")}</code>`;
    if (m.tool === "shell") return `<b>${who}</b> ran <code>${esc(a.command || "")}</code>`;
    return `<b>${who}</b> called ${esc(m.tool)}`;
  }
  if (m.kind === "edits") {
    const ops = m.ops || [], n = ops.length;
    if (!n) return `<b>${who}</b> found nothing to change`;
    const parts = ops.slice(0, 3).map(o => o.id ? `update <code>^${esc(o.id)}</code>` : o.path ? `write <code>${esc(o.path)}</code>` : esc(o.op)).join(", ");
    return `<b>${who}</b> proposed ${n} change${n === 1 ? "" : "s"}: ${parts}${n > 3 ? ", …" : ""}`;
  }
  if (m.kind === "answer") return `<b>${who}</b> wrote the answer`;
  return `<b>${who}</b> replied without a valid action, so it was asked again`;
}

/* ---------- messages from the worker ---------- */
function onMsg(m) {
  switch (m.type) {
    case "status": setStatus(m.text); break;
    case "loaded": loaded = true; setStatus("Ready"); enableSetup(); render(); break;
    case "fatal": setStatus("Unavailable"); sys("bad", esc(m.message)); break;
    case "ready":
      stopTyping();
      $("changeKey").hidden = m.mode !== "live";
      busy = false; snap = m.snapshot; prevText = paraMap(snap); changed = {}; checks.ok = checks.bad = 0; render();
      if (G) { G.reset(); G.update(snap); }
      if (m.mode === "example") {
        mode = "example"; exStep = 0; setStatus("Example", true);
        sys("", "Example loaded: two short conversations about a reading group, then a question. Press <b>Send</b> to add each one and watch the memory on the right.");
      } else {
        mode = "live"; setStatus("Connected", true);
        sys("", `Connected to ${esc(current)}. Tell it things to remember, then switch to <b>Ask</b> to question its memory. Use <b>Change model or key</b> above to switch anytime.`);
      }
      prepare(); break;
    case "thinking": typing(m.role === "writer" ? "Writer is organizing memory…" : "Reader is looking through memory…"); break;
    case "step":
      sys(m.role === "writer" ? "w" : "r", stepHtml(m));
      if (G && m.kind === "tool") { if (/search/.test(m.tool)) G.pulse("scan"); else if (m.tool === "read_memory_file") G.pulse("read", (m.args || {}).path); }
      break;
    case "validator":
      if (m.event === "accept") { checks.ok++; sys("ok", "Checks passed, changes saved to memory"); if (G) G.pulse("ok", m.touched); }
      else if (m.event === "reject") { checks.bad++; const e = (m.errors || [])[0] || "a rule failed"; sys("bad", `Rejected by the validator: ${esc(e.replace(/^\[(\w+)\]\s*/, "$1: "))}${m.errors.length > 1 ? ` (+${m.errors.length - 1} more)` : ""}. Sent back to the Writer.`); }
      if (G && m.event === "reject") G.pulse("bad");
      if (m.event === "give_up") sys("bad", "The Writer could not produce a valid change, so memory stays as it was.");
      renderStats(); break;
    case "told":
      stopTyping();
      sys("", `Saved word for word as session <b>D${m.session}</b> (${m.ids.map(esc).join(", ")})`);
      if (!m.accepted) sys("bad", m.attempts === 0 ? "The Writer made no change this time (it ran out of steps). The conversation is still in Source." : "No change was accepted for this session. The conversation is still in Source.");
      if (m.reorganized !== null && m.reorganized !== undefined) sys("w", `<b>Writer</b> reorganized the notes (${m.reorganized ? "accepted" : "rejected"})`);
      update(m.snapshot); done(); break;
    case "answered": {
      stopTyping();
      const d = bubble("ans", m.answer || "(no answer found in memory)");
      if (G) G.pulse("evidence", m.evidence || []);
      if (m.evidence && m.evidence.length) {
        const ev = document.createElement("div"); ev.className = "ev";
        ev.innerHTML = "evidence " + m.evidence.map(x => `<button type="button" class="chip" data-src="${esc(String(x).match(/D\d+:\d+/g) || x)}">${esc(x)}</button>`).join("");
        d.appendChild(ev);
      }
      done(); break;
    }
    case "note": sys("", esc(m.text)); break;
    case "reconfigured": stopTyping(); busy = false; setup.hidden = true; sys("ok", `Now using ${esc(current)}. Everything in memory was kept.`); prepare(); break;
    case "error": stopTyping(); sys("bad", esc(m.message)); if (m.snapshot) update(m.snapshot); done(); break;
  }
}

function done() {
  busy = false;
  if (mode === "example") { exStep++; if (exStep > 2) finishExample(); }
  prepare();
}

/* ---------- composer ---------- */
function setAsk(v) { askMode = v; $("mTell").setAttribute("aria-pressed", String(!v)); $("mAsk").setAttribute("aria-pressed", String(v)); prepare(); }
function prepare() {
  const ready = !!mode && !busy;
  if (mode === "example") {
    const exDone = exStep > 2;
    input.readOnly = true; $("mTell").disabled = $("mAsk").disabled = true;
    askMode = exStep === 2; $("mTell").setAttribute("aria-pressed", String(!askMode)); $("mAsk").setAttribute("aria-pressed", String(askMode));
    input.value = exDone ? "" : exStep < 2 ? ex.sessions[exStep].messages[0].text : ex.question;
    input.placeholder = exDone ? "Example finished" : "";
    sendBtn.disabled = !ready || exDone; input.disabled = exDone;
  } else {
    input.readOnly = false; $("mTell").disabled = $("mAsk").disabled = !mode;
    input.disabled = !mode; sendBtn.disabled = !ready;
    input.placeholder = !mode ? "Start with the example above" : askMode ? "Ask something about what it remembers…" : "Tell it something to remember…";
  }
  sendBtn.textContent = busy ? "Working…" : "Send";
}
function submit() {
  if (!mode || busy) return;
  if (mode === "example") {
    if (exStep > 2) return;
    busy = true; prepare();
    if (exStep < 2) {
      const s = ex.sessions[exStep]; day(fmtDate(s.date));
      s.messages.forEach(x => bubble(x.speaker === "user" ? "user" : "bot", x.text));
      typing("Saving to Source…"); worker.postMessage({ type: "tell", messages: s.messages, date: s.date });
    } else {
      day(`Question, ${fmtDate(ex.question_date)}`); bubble("user", ex.question);
      typing("Reader is looking through memory…"); worker.postMessage({ type: "ask", question: ex.question, date: ex.question_date });
    }
    return;
  }
  const text = input.value.trim(); if (!text) return;
  input.value = ""; autosize(); busy = true; prepare(); bubble("user", text);
  if (askMode) { typing("Reader is looking through memory…"); worker.postMessage({ type: "ask", question: text, date: today() }); }
  else { typing("Saving to Source…"); worker.postMessage({ type: "tell", messages: [{ speaker: "user", text }], date: today() }); }
}
function autosize() { input.style.height = "48px"; input.style.height = Math.min(140, input.scrollHeight) + "px"; }

/* ---------- setup ---------- */
function enableSetup() { $("playEx").disabled = !(loaded && ex); $("connect").disabled = !loaded; }
function resetChat() { [...log.children].forEach(c => { if (c !== setup) c.remove(); }); activity.length = 0; hl = new Set(); }
function startExample() {
  if (!loaded || !ex) return;
  resetChat(); setup.hidden = true; busy = true; prepare(); typing("Loading the example…");
  worker.postMessage({ type: "setup", mode: "example", writer_script: ex.writer_script, reader_script: ex.reader_script });
}
function finishExample() {
  sys("ok", "That's the whole example: the note was revised in place, both sessions are cited, and the answer points back to the original messages.");
  sys("", "Now try your own conversation with your own model below.");
  openSetup(false);
}
let current = "";
function openSetup(keep) {
  setup.dataset.keep = keep ? "1" : "0";
  $("connect").textContent = keep ? "Update, keep memory" : "Connect";
  $("fresh").hidden = $("cancelSetup").hidden = !keep;
  $("playEx").hidden = $("orLine").hidden = keep;
  log.appendChild(setup); setup.hidden = false; scroll(); if (keep) $("key").focus();
}
function connect() {
  const p = $("prov").value, conf = PROV[p], model = $("model").value.trim(), key = $("key").value.trim();
  const base = conf.base === null ? $("base").value.trim() : conf.base;
  if (!model || !key || (conf.base === null && !base)) { sys("bad", "Fill in the model id, the API key" + (conf.base === null ? " and the base URL" : "") + "."); return; }
  try { localStorage.setItem("pg-prefs", JSON.stringify({ p, model, base: $("base").value.trim() })); } catch (e) { /* optional */ }
  current = `${$("prov").selectedOptions[0].textContent} · ${model}`;
  const msg = { provider: conf.provider, base_url: base, model, key, max_tokens: 8192 };
  if (setup.dataset.keep === "1" && mode === "live") {
    setup.hidden = true; busy = true; prepare(); typing("Switching model…");
    worker.postMessage({ type: "reconfigure", ...msg });
  } else {
    resetChat(); setup.hidden = true; busy = true; askMode = false; prepare(); typing("Connecting…");
    worker.postMessage({ type: "setup", mode: "live", ...msg });
  }
  $("key").value = "";
}
function provChanged() { $("baseRow").hidden = $("prov").value !== "custom"; }

/* ---------- memory panel ---------- */
function paraMap(s) { const m = new Map(); (s ? s.files : []).forEach(f => f.blocks.forEach(b => { if (b.k === "p" && b.pid) m.set(b.pid, b.text); })); return m; }
function update(s) {
  const now = paraMap(s); changed = {};
  now.forEach((t, pid) => { if (!prevText.has(pid)) changed[pid] = "new"; else if (prevText.get(pid) !== t) changed[pid] = "upd"; });
  prevText = now; snap = s; render();
  if (G) G.update(s, changed);
}
const chip = c => `<button type="button" class="chip" data-src="${esc(c.sources.join(","))}" title="${esc(c.time ? "Time: " + c.time : "No time given")}">${esc(c.sources.join(" · ") || "no source")}</button>`;
function rich(text, cites) {
  const by = {}; (cites || []).forEach(c => { by[c.label] = c; });
  return esc(text)
    .replace(/\[([^\]\n]*)\]\(([^)\s]*)#\^([0-9a-f]{8})\)/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/\[\^([^\]\s]+)\]/g, (_, l) => by[l] ? chip(by[l]) : "");
}
const plainStmt = t => esc(String(t).replace(/\[\^[^\]\s]+\]/g, "").replace(/\[([^\]\n]*)\]\([^)\s]*\)/g, "$1"));
function renderStats() {
  const s = snap || { files: [], source: [] };
  const sessions = new Set(s.source.map(r => r.session)).size;
  let notes = 0, cites = 0; s.files.forEach(f => f.blocks.forEach(b => { if (b.k === "p") { notes++; cites += b.cites.length; } }));
  $("stats").innerHTML = `<span>Sessions <b>${sessions}</b></span><span>Notes <b>${notes}</b></span><span>Citations <b>${cites}</b></span><span>Checks passed <b>${checks.ok}</b></span><span>Rejected <b>${checks.bad}</b></span>`;
}
function render() {
  renderStats();
  if (tab === "graph") return;
  if (!snap) { tabp.innerHTML = `<p class="empty">${loaded ? "Choose the example or connect a model. The memory will appear here." : "Loading Python in your browser. The first visit downloads about 10 MB."}</p>`; return; }
  let h = "";
  if (tab === "notes") {
    snap.files.forEach(f => {
      const isCore = f.path === snap.core, paras = f.blocks.filter(b => b.k === "p");
      h += `<article class="file"><header><code>${esc(f.path)}</code><span>${isCore ? "Core · shown with every request" : `${paras.length} note${paras.length === 1 ? "" : "s"}`}</span></header><div class="body">`;
      f.blocks.forEach(b => {
        if (b.k === "h") { if (b.level > 1) h += `<h4>${esc(b.text)}</h4>`; }
        else { const c = changed[b.pid]; h += `<p class="mnote ${c || ""}">${rich(b.text, b.cites)}<span class="pid">^${esc(b.pid || "")}</span>${c ? `<span class="tag">${c === "new" ? "new" : "updated"}</span>` : ""}</p>`; }
      });
      if (!paras.length) h += `<p class="fine">${isCore ? "Empty. The Writer puts lasting facts here, like who you are and standing preferences." : "No notes yet."}</p>`;
      h += `</div></article>`;
    });
    if (snap.files.length === 1 && !snap.source.length) h += `<p class="empty">Memory is empty. Send a message and watch it get organized here.</p>`;
  } else if (tab === "source") {
    if (!snap.source.length) h = `<p class="empty">Nothing archived yet. Every message is stored here word for word, with an ID.</p>`;
    const groups = {}; snap.source.forEach(r => (groups[r.session] = groups[r.session] || []).push(r));
    Object.keys(groups).forEach(k => {
      const rs = groups[k];
      h += `<article class="sess"><header><b>Session D${esc(k)}</b><span>${esc(rs[0].observed)}</span></header>` +
        rs.map(r => `<div class="rec ${hl.has(r.id) ? "hl" : ""}" data-id="${esc(r.id)}"><code>${esc(r.id)}</code><div><b>${esc(r.speaker)}</b> ${esc(r.text)}</div></div>`).join("") + `</article>`;
    });
  } else if (tab === "timeline") {
    if (!snap.timeline.length) h = `<p class="empty">No dated facts yet. Every claim with a date is filed here automatically.</p>`;
    else h = `<div>` + snap.timeline.map(t => `<div class="tl"><time>${esc(t.time)}</time><ul>${t.entries.map(e => `<li>${plainStmt(e.statement)} ${chip({ sources: e.sources, time: t.time })}</li>`).join("")}</ul></div>`).join("") + `</div>`;
  } else {
    h = activity.length ? activity.map(a => `<div class="act"><time>${a.t}</time><span>${a.html}</span></div>`).join("") : `<p class="empty">Each step the Writer, Reader and validator take is listed here.</p>`;
  }
  tabp.innerHTML = h;
}
function showTab(t) {
  tab = t; document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === t)));
  $("graph").hidden = t !== "graph"; tabp.hidden = t === "graph"; render();
  if (t === "graph" && G) G.fit();
}
function showSources(list) {
  hl = new Set(String(list).split(",").filter(Boolean)); showTab("source");
  const first = tabp.querySelector(".rec.hl"); if (first) first.scrollIntoView({ block: "center", behavior: "smooth" });
}

/* ---------- wiring ---------- */
document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));
document.addEventListener("click", e => { const c = e.target.closest(".chip"); if (c && c.dataset.src) showSources(c.dataset.src); });
$("playEx").addEventListener("click", startExample);
$("connect").addEventListener("click", connect);
$("fresh").addEventListener("click", () => { setup.dataset.keep = "0"; connect(); });
$("cancelSetup").addEventListener("click", () => { setup.hidden = true; });
$("changeKey").addEventListener("click", () => openSetup(true));
$("prov").addEventListener("change", provChanged);
$("mTell").addEventListener("click", () => setAsk(false));
$("mAsk").addEventListener("click", () => setAsk(true));
$("form").addEventListener("submit", e => { e.preventDefault(); submit(); });
input.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); } });
input.addEventListener("input", autosize);
try { const p = JSON.parse(localStorage.getItem("pg-prefs") || "null"); if (p) { $("prov").value = p.p in PROV ? p.p : "openai"; $("model").value = p.model || ""; $("base").value = p.base || ""; } } catch (e) { /* optional */ }
if (G) G.init($("graph")); else { document.querySelector('.tabs button[data-tab="graph"]').remove(); tab = "notes"; }
showTab(tab); provChanged(); prepare();
fetch("pg-example.json").then(r => r.json()).then(d => { ex = d; enableSetup(); }).catch(() => {});
try { worker = new Worker("pg-worker.js?v=b9b0178f"); worker.onmessage = e => onMsg(e.data); worker.onerror = e => { setStatus("Unavailable"); sys("bad", "The playground could not start in this browser."); }; }
catch (e) { setStatus("Unavailable"); }
}

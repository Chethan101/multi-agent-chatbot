/* =====================================================================
   Nexus frontend - plain JavaScript, no build step.
   - Streams agent events from /api/chat (Server-Sent Events over fetch)
   - Live pipeline: Planner -> Experts (parallel) -> Checker -> Answer
   - Safe markdown renderer (escapes HTML first), citations, sources
   - Chats saved in this browser (localStorage); installable as an app
   ===================================================================== */
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
const store = {
  get(key, fallback) { try { const v = localStorage.getItem(key); return v == null ? fallback : JSON.parse(v); } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode / full */ } },
};
const fmtTime = (ms) => (ms < 1000 ? `${ms}ms` : `${(ms / 1000).toFixed(1)}s`);
const touch = matchMedia("(pointer: coarse)").matches;

const ICON = {
  planner: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M15.5 8.5l-2 5-5 2 2-5z"/></svg>',
  experts: '<svg viewBox="0 0 24 24"><circle cx="9" cy="8" r="3.2"/><path d="M3.5 19a5.5 5.5 0 0111 0"/><circle cx="17" cy="9" r="2.6"/><path d="M15.5 14.2A4.6 4.6 0 0121 18.5"/></svg>',
  checker: '<svg viewBox="0 0 24 24"><path d="M12 3l7 3v5c0 4.4-3 8.3-7 9.5C8 19.3 5 15.4 5 11V6z"/><path d="M9 11.5l2 2 4-4"/></svg>',
  answer: '<svg viewBox="0 0 24 24"><path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/></svg>',
  check: '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
  chev: '<svg class="chev" viewBox="0 0 24 24"><path d="M6 9l6 6 6-6"/></svg>',
  copy: '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2.5"/><path d="M5 15V6a2 2 0 012-2h9"/></svg>',
  file: '<svg viewBox="0 0 24 24"><path d="M14 3H7a2 2 0 00-2 2v14a2 2 0 002 2h10a2 2 0 002-2V8z"/><path d="M14 3v5h5"/></svg>',
  x: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  trash: '<svg viewBox="0 0 24 24"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/></svg>',
  retry: '<svg viewBox="0 0 24 24"><path d="M20 11a8 8 0 10-2.3 5.7M20 4v7h-7"/></svg>',
};

const SUGGESTIONS = [
  ["💰", "Finance", "Compare renting vs buying a home: what should a first-time buyer consider?"],
  ["🎮", "Live web", "Who was the first streamer to finish GTA 6?"],
  ["📚", "Learning", "Plan a 4-week study schedule to learn Python for data analysis."],
  ["🚀", "Tech", "Should a startup choose PostgreSQL or MongoDB? Compare the trade-offs."],
];

/* ------------------------------------------------------------------ state */
const state = {
  chats: store.get("nexus.chats", []),
  chat: null,
  // the agent team and web search are always on; users only choose these two
  opts: Object.assign({ deep: false, view: false }, store.get("nexus.opts", {}), { web: true, team: true }),
  busy: false,
  controller: null,
  pending: [],                       // attachments: {name, status: uploading|ok|err}
  password: store.get("nexus.pw", ""),
  info: { demo: false, password: false, lan_url: "" },
};

const els = {
  thread: $("#thread"), welcome: $("#welcome"), scroller: $("#scroller"), input: $("#input"),
  send: $("#sendBtn"), composer: $("#composer"), chips: $("#chips"), history: $("#history"),
  title: $("#chatTitle"), sidebar: $("#sidebar"), scrim: $("#scrim"), attachments: $("#attachments"),
  fileInput: $("#fileInput"), toast: $("#toast"),
};

function toast(msg) {
  els.toast.textContent = msg;
  els.toast.classList.add("show");
  clearTimeout(toast.t);
  toast.t = setTimeout(() => els.toast.classList.remove("show"), 2400);
}

/* ===================================================== markdown (safe) == */
function inline(text, sources) {
  const codes = [];
  let s = esc(text).replace(/`([^`]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = s
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*(?!\s)([^*]+?)\*(?!\*)/g, "$1<em>$2</em>")
    .replace(/(^|[^\w])_(?!\s)([^_]+?)_(?!\w)/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
    .replace(/\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]/g, (_, nums) => nums.split(/\s*,\s*/).map((n) => cite(n, sources)).join(""))
    .replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g, '$1<a href="$2" target="_blank" rel="noopener noreferrer">$2</a>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[+i]}</code>`);
}

function cite(n, sources) {
  const src = sources && sources[+n - 1];
  if (src && /^https?:\/\//.test(src.location)) {
    return `<a class="cite" href="${esc(src.location)}" target="_blank" rel="noopener noreferrer" title="${esc(src.title)}">${n}</a>`;
  }
  return `<span class="cite" title="${src ? esc(src.title) : "source"}">${n}</span>`;
}

function mdList(lines, i, sources) {
  let html = "";
  const stack = [];
  while (i < lines.length) {
    const m = lines[i].match(/^(\s*)([-*+•]|\d+[.)])\s+(.*)$/);
    if (!m) {
      if (stack.length && /^\s{2,}\S/.test(lines[i])) { html += " " + inline(lines[i].trim(), sources); i++; continue; }
      break;
    }
    const indent = m[1].replace(/\t/g, "  ").length;
    const type = /\d/.test(m[2]) ? "ol" : "ul";
    while (stack.length && indent < stack[stack.length - 1].indent) html += `</li></${stack.pop().type}>`;
    const top = stack[stack.length - 1];
    if (!top || indent > top.indent) { html += `<${type}>`; stack.push({ type, indent }); }
    else html += "</li>";
    html += `<li>${inline(m[3], sources)}`;
    i++;
  }
  while (stack.length) html += `</li></${stack.pop().type}>`;
  return [html, i];
}

function md(src, sources) {
  const lines = String(src || "").replace(/\r/g, "").split("\n");
  let html = "";
  let i = 0;
  const isBlockStart = (l) => /^(```|#{1,6}\s|>|\s*([-*+•]|\d+[.)])\s+|\s*\|)/.test(l) || /^\s*(---|\*\*\*|___)\s*$/.test(l);
  while (i < lines.length) {
    const line = lines[i];
    let m;
    if (/^\s*```/.test(line)) {                                   // code block
      const lang = line.trim().slice(3).trim();
      const buf = [];
      i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) buf.push(lines[i++]);
      i++;
      html += `<pre><div class="code-head"><span>${esc(lang || "code")}</span><button type="button" data-copy>Copy</button></div><code>${esc(buf.join("\n"))}</code></pre>`;
    } else if (/^\s*$/.test(line)) {
      i++;
    } else if ((m = line.match(/^(#{1,6})\s+(.*)$/))) {           // heading
      const level = Math.min(m[1].length + 1, 5);
      html += `<h${level}>${inline(m[2].replace(/#+\s*$/, ""), sources)}</h${level}>`;
      i++;
    } else if (/^\s*(---|\*\*\*|___)\s*$/.test(line)) {
      html += "<hr>";
      i++;
    } else if (/^\s*>/.test(line)) {                               // quote
      const buf = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ""));
      html += `<blockquote>${md(buf.join("\n"), sources)}</blockquote>`;
    } else if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      const row = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
      const head = row(line);
      i += 2;
      let body = "";
      while (i < lines.length && /^\s*\|/.test(lines[i])) {
        body += "<tr>" + row(lines[i++]).map((c) => `<td>${inline(c, sources)}</td>`).join("") + "</tr>";
      }
      html += `<div class="table-wrap"><table><thead><tr>${head.map((c) => `<th>${inline(c, sources)}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
    } else if (/^\s*([-*+•]|\d+[.)])\s+/.test(line)) {            // list
      const [list, next] = mdList(lines, i, sources);
      html += list;
      i = next;
    } else {                                                       // paragraph
      const buf = [line];
      i++;
      while (i < lines.length && !/^\s*$/.test(lines[i]) && !isBlockStart(lines[i])) buf.push(lines[i++]);
      html += `<p>${buf.map((l) => inline(l, sources)).join("<br>")}</p>`;
    }
  }
  return html;
}

const stripConfidence = (t) => t.replace(/^\W*confidence\W*\s*(high|medium|low)?\W*$/gim, "").replace(/^\s*DIRECT\s*$/m, "").trim();

/* ======================================================= copy helper == */
async function copyText(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); }
    else {
      const ta = Object.assign(document.createElement("textarea"), { value: text });
      ta.style.cssText = "position:fixed;opacity:0";
      document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove();
    }
    toast("Copied");
  } catch { toast("Couldn't copy"); }
}
document.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-copy]");
  if (btn) copyText(btn.closest("pre").querySelector("code").textContent);
});

/* =========================================================== bot view == */
const NODES = [["planner", "Planner"], ["experts", "Experts"], ["checker", "Checker"], ["answer", "Answer"]];

class BotView {
  constructor({ live = false, open = false } = {}) {
    this.live = live;
    this.data = { run: { planner: null, experts: [], checker: null }, text: "", final: null, error: "" };
    this.cards = {};
    this.t0 = performance.now();
    this.el = document.createElement("div");
    this.el.className = "msg bot";
    this.el.innerHTML = `
      <div class="avatar"><img src="/icons/icon-192.png" alt=""></div>
      <div class="body">
        <div class="run${live ? " live" : ""}${open ? " open" : ""}">
          <button class="run-head" type="button"><span class="run-ico"><span class="spin"></span></span><span class="run-label">Connecting to agents</span><span class="run-time"></span>${ICON.chev}</button>
          <div class="run-detail"><div class="run-inner"><div class="panel">
            <div class="pipeline"><div class="flow"></div>${NODES.map(([k, n]) => `<div class="node" data-node="${k}"><div class="ring">${ICON[k]}</div><b>${n}</b><span class="nt"></span></div>`).join("")}</div>
            <pre class="plan-raw" hidden></pre>
            <div class="experts"></div>
            <div class="check" hidden></div>
            <div class="metrics" hidden></div>
          </div></div></div>
        </div>
        <div class="busy-box" hidden>⏳ The AI service is busy right now - this is a sample reply. Try again in a minute.</div>
        <div class="md answer"></div>
        <div class="notes" hidden></div>
        <div class="sources"></div>
        <div class="afoot"></div>
      </div>`;
    const q = (s) => this.el.querySelector(s);
    Object.assign(this, {
      run: q(".run"), label: q(".run-label"), timeEl: q(".run-time"), ico: q(".run-ico"), pipe: q(".pipeline"),
      planRaw: q(".plan-raw"), expertsEl: q(".experts"), checkEl: q(".check"), metricsEl: q(".metrics"),
      answerEl: q(".answer"), notesEl: q(".notes"), sourcesEl: q(".sources"), footEl: q(".afoot"), busyEl: q(".busy-box"),
    });
    q(".run-head").addEventListener("click", () => this.run.classList.toggle("open"));
    if (live) {
      this.answerEl.classList.add("streaming");
      this.timer = setInterval(() => { this.timeEl.textContent = fmtTime(Math.round(performance.now() - this.t0)); }, 100);
    }
  }

  /* ---- small DOM helpers ---- */
  node(key, cls, t) {
    const el = this.pipe.querySelector(`[data-node="${key}"]`);
    el.classList.remove("active", "done", "warn", "skip");
    if (cls) el.classList.add(cls);
    if (t != null) el.querySelector(".nt").textContent = fmtTime(t);
    const order = NODES.map(([k]) => k);
    let p = 0;
    order.forEach((k, i) => { const n = this.pipe.querySelector(`[data-node="${k}"]`); if (n.matches(".active,.done,.warn")) p = i; });
    this.pipe.style.setProperty("--p", p / 3);
  }
  setLabel(text) { this.label.textContent = text; }

  card(spec) {
    if (this.cards[spec.name]) return this.cards[spec.name];
    const hue = [...spec.name].reduce((a, c) => a + c.charCodeAt(0), 0) % 360;
    const initials = spec.name.split(/\s+/).map((w) => w[0]).join("").slice(0, 2).toUpperCase();
    const el = document.createElement("div");
    el.className = "xcard active";
    el.style.setProperty("--h", hue);
    el.innerHTML = `
      <div class="xhead"><div class="xav">${esc(initials)}</div><div class="xname">${esc(spec.name)}</div><div class="xstate">working</div></div>
      <p class="xinstr">${esc(spec.instruction || "")}</p>
      <div class="tags">${(spec.tools || []).map((t) => `<span class="tag" data-tool="${esc(t)}">${t === "web" ? "🌐 web" : "📄 docs"}</span>`).join("") || '<span class="tag">🧠 own knowledge</span>'}</div>
      <div class="xtext"></div>`;
    this.expertsEl.append(el);
    const record = { name: spec.name, instruction: spec.instruction, tools: spec.tools || [], text: "", t: null, revised: false };
    this.data.run.experts.push(record);
    return (this.cards[spec.name] = { el, text: el.querySelector(".xtext"), state: el.querySelector(".xstate"), record });
  }

  /* ---- live events from the server ---- */
  on(ev) {
    const run = this.data.run;
    switch (ev.type) {
      case "planner_start":
        this.node("planner", "active");
        this.setLabel("Planner is reading your question");
        break;
      case "planner_token":
        this.planRaw.hidden = false;
        this.planRaw.textContent += ev.text;
        break;
      case "planner_done":
        run.planner = { mode: ev.mode, experts: ev.experts, t: ev.t, fallback: ev.fallback };
        this.node("planner", "done", ev.t);
        if (ev.mode === "direct") {
          this.node("experts", "skip"); this.node("checker", "skip"); this.node("answer", "active");
          this.setLabel("Planner is answering directly");
        } else {
          ev.experts.forEach((x) => this.card(x));
          this.node("experts", "active");
          this.setLabel(`${ev.experts.length} expert${ev.experts.length > 1 ? "s" : ""} working in parallel`);
        }
        break;
      case "expert_tools": {
        const c = this.cards[ev.name];
        if (c) c.el.querySelectorAll(".tag[data-tool]").forEach((t) => t.classList.add("hit"));
        break;
      }
      case "expert_token": {
        const c = this.cards[ev.name];
        if (c) { c.text.textContent += ev.text; c.record.text += ev.text; c.text.scrollTop = c.text.scrollHeight; }
        break;
      }
      case "expert_done": {
        const c = this.cards[ev.name] || this.card({ name: ev.name });
        c.record.text = ev.text; c.record.t = ev.t;
        c.text.innerHTML = md(ev.text);
        c.el.classList.replace("active", "done") || c.el.classList.add("done");
        c.state.textContent = `done · ${fmtTime(ev.t)}`;
        if (run.experts.every((x) => x.t != null)) this.node("experts", "done", ev.t);
        break;
      }
      case "checker_start":
        this.node("checker", "active");
        this.setLabel(state.opts.deep ? "Checker is reviewing the experts" : "Writing answer · Checker verifying in parallel");
        break;
      case "checker_done":
        run.checker = { approved: ev.approved, issues: ev.issues, t: ev.t };
        this.node("checker", ev.approved ? "done" : "warn", ev.t);
        this.checkEl.hidden = false;
        this.checkEl.className = `check ${ev.approved ? "ok" : "warn"}`;
        this.checkEl.innerHTML = ev.approved
          ? "<b>🛡️ Checker: all expert claims verified</b>No errors, gaps or contradictions found."
          : `<b>🛡️ Checker found ${ev.issues.length} issue${ev.issues.length > 1 ? "s" : ""}</b><ul>${ev.issues.map((i) => `<li><b style="display:inline">${esc(i.expert)}:</b> ${esc(i.issue)}</li>`).join("")}</ul>`;
        break;
      case "revise_start":
        this.setLabel("Flagged experts are revising");
        ev.names.forEach((n) => {
          const c = this.cards[n];
          if (!c) return;
          c.el.classList.remove("done"); c.el.classList.add("active");
          c.state.textContent = "revising"; c.text.textContent = ""; c.record.text = "";
          c.el.querySelector(".tags").insertAdjacentHTML("beforeend", '<span class="tag rev">✏️ revised</span>');
        });
        break;
      case "revise_token": {
        const c = this.cards[ev.name];
        if (c) { c.text.textContent += ev.text; c.text.scrollTop = c.text.scrollHeight; }
        break;
      }
      case "revise_done": {
        const c = this.cards[ev.name];
        if (c) {
          c.record.text = ev.text; c.record.revised = true; c.text.innerHTML = md(ev.text);
          c.el.classList.replace("active", "done"); c.state.textContent = `revised · ${fmtTime(ev.t)}`;
        }
        break;
      }
      case "answer_start":
        if (!run.planner) { this.node("planner", "skip"); this.node("experts", "skip"); this.node("checker", "skip"); this.setLabel("Single agent answering"); }
        this.node("answer", "active");
        if (run.planner && run.planner.mode !== "direct" && !state.opts.deep) break;
        break;
      case "answer_reset":  // Planner switched from a direct reply to a team: start over
        cancelAnimationFrame(this.raf); this.raf = 0;
        this.data.text = ""; this.shown = 0; this.firstToken = null;
        this.answerEl.innerHTML = "";
        break;
      case "answer_token":
        if (!this.firstToken) {
          this.firstToken = ev.t;
          if (run.planner && run.planner.mode === "team") this.setLabel(run.checker ? "Writing the final answer" : "Writing answer · Checker verifying in parallel");
        }
        this.data.text += ev.text;
        this.paintAnswer();
        break;
      case "final":
        this.finish(ev);
        break;
      case "error":
        this.fail(ev.message);
        break;
    }
  }

  /* Typewriter: models send text in big chunks; reveal it smoothly.
     Speed adapts to the backlog, so it never lags far behind the model. */
  paintAnswer() {
    if (this.raf) return;
    this.shown = this.shown || 0;
    const step = () => {
      const target = this.data.text.length;
      const backlog = target - this.shown;
      if (backlog > 0) {
        this.shown += Math.max(3, Math.ceil(backlog / 7));
        this.answerEl.innerHTML = md(stripConfidence(this.data.text.slice(0, this.shown)));
        autoScroll();
      }
      if (this.shown < this.data.text.length) { this.raf = requestAnimationFrame(step); return; }
      this.raf = 0;
      if (this.pendingFinal) { const f = this.pendingFinal; this.pendingFinal = null; this.finish(f); }
    };
    this.raf = requestAnimationFrame(step);
  }

  summary(final) {
    const run = this.data.run;
    if (final.mode === "direct") return "Answered instantly by the Planner";
    if (final.mode === "single") return "Single agent";
    const n = run.experts.length;
    const team = `${n} expert${n > 1 ? "s" : ""}`;
    if (final.verified === true) return `${team} · verified by Checker`;
    if (final.verified === false) return `${team} · checked with notes`;
    return team;
  }

  finish(final, restoring = false) {
    if (!restoring && this.raf) {          // let the typewriter finish first
      this.data.text = this.data.text || final.text;
      this.data.final = final;             // saved even if the user leaves mid-animation
      this.pendingFinal = final;
      return;
    }
    if (!restoring && !this.data.text && final.text) {  // nothing streamed: type the final text
      this.data.text = final.text;
      this.data.final = final;
      this.pendingFinal = final;
      return this.paintAnswer();
    }
    this.data.final = final;
    this.data.text = final.text;
    clearInterval(this.timer);
    cancelAnimationFrame(this.raf); this.raf = 0;
    this.run.classList.remove("live");
    this.answerEl.classList.remove("streaming");
    this.ico.innerHTML = `<span class="ok-ico">${ICON.check}</span>`;
    this.setLabel(this.summary(final));
    this.timeEl.textContent = fmtTime(final.t);
    this.node("answer", "done", final.t);
    if (final.mode !== "direct" && final.mode !== "single" && !this.data.run.checker) this.node("checker", "skip");
    this.planRaw.hidden = !this.planRaw.textContent;

    const sources = final.sources || [];
    this.answerEl.innerHTML = md(final.text, sources);
    this.busyEl.hidden = !final.busy;

    // checker notes (fast mode found issues)
    if (final.notes && final.notes.length) {
      this.notesEl.hidden = false;
      const title = final.verified ? "🛡️ Improved after review" : "⚠️ Checker notes";
      this.notesEl.innerHTML = `<b>${title}</b><ul>${final.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>`;
    }

    // sources
    this.sourcesEl.innerHTML = sources.map((s, i) => {
      const isUrl = /^https?:\/\//.test(s.location);
      const dom = isUrl ? new URL(s.location).hostname.replace(/^www\./, "") : `📄 ${s.location}`;
      const tag = isUrl ? "a" : "div";
      const attrs = isUrl ? ` href="${esc(s.location)}" target="_blank" rel="noopener noreferrer"` : "";
      return `<${tag} class="src"${attrs}><span class="fav">${i + 1}</span><span class="meta"><span class="dom">${esc(dom)}</span><span class="ttl">${esc(s.title)}</span></span></${tag}>`;
    }).join("");

    // metrics (inside the agent panel)
    const tps = final.tokens && final.t ? Math.round(final.tokens / (final.t / 1000)) : 0;
    this.metricsEl.hidden = false;
    this.metricsEl.innerHTML = [
      ["latency", fmtTime(final.t)], ["llm calls", final.calls ?? "-"],
      ["tokens", final.tokens ? `~${(final.tokens / 1000).toFixed(1)}k` : "-"], ["throughput", tps ? `${tps}/s` : "-"],
    ].map(([k, v]) => `<div class="metric"><small>${k}</small><b>${v}</b></div>`).join("");

    // footer badges
    const conf = final.confidence ? `<span class="badge ${final.confidence.toLowerCase()}"><i></i>${esc(final.confidence)} confidence</span>` : "";
    const ver = final.verified ? `<span class="badge ver">${ICON.check}Verified</span>` : "";
    this.footEl.innerHTML = `${conf}${ver}<span class="badge mono">${fmtTime(final.t)}</span><span class="spacer"></span>
      <button class="ghost" type="button" title="Copy answer" data-act="copy">${ICON.copy}</button>`;
    this.footEl.querySelector('[data-act="copy"]').onclick = () => copyText(final.text);
    if (!restoring) autoScroll();
  }

  fail(message) {
    clearInterval(this.timer);
    this.run.classList.remove("live");
    this.answerEl.classList.remove("streaming");
    this.ico.innerHTML = "⚠️";
    this.setLabel("Interrupted");
    this.data.error = message;
    if (!this.data.text) this.answerEl.innerHTML = `<div class="error-box">${esc(message)}</div>`;
    else this.answerEl.insertAdjacentHTML("beforeend", `<div class="error-box" style="margin-top:10px">${esc(message)}</div>`);
  }

  /* ---- rebuild a finished message from saved data ---- */
  static restore(saved) {
    const v = new BotView({ live: false, open: false });
    const r = saved.run || {};
    v.on({ type: "planner_start" });
    if (r.planner) {
      v.on({ type: "planner_done", ...r.planner, experts: r.planner.experts || [] });
      (r.experts || []).forEach((x) => {
        v.card(x);
        v.on({ type: "expert_done", name: x.name, text: x.text, t: x.t ?? 0 });
        if (x.revised) {
          v.cards[x.name].el.querySelector(".tags").insertAdjacentHTML("beforeend", '<span class="tag rev">✏️ revised</span>');
          v.cards[x.name].record.revised = true;
        }
      });
      // card() pushed duplicates for experts listed in planner_done; keep one each
      const seen = new Set();
      v.data.run.experts = v.data.run.experts.filter((x) => !seen.has(x.name) && seen.add(x.name));
    } else {
      v.on({ type: "answer_start" });
    }
    if (r.checker) v.on({ type: "checker_done", ...r.checker });
    if (saved.final) v.finish(saved.final, true);
    else if (saved.error) { v.data.text = saved.text || ""; v.answerEl.innerHTML = md(saved.text || ""); v.fail(saved.error); }
    return v;
  }
}

/* ============================================================ chats ==== */
function saveChats() {
  state.chats = state.chats.filter((c) => c.messages.length).slice(0, 30);
  store.set("nexus.chats", state.chats);
}

function renderHistory() {
  if (!state.chats.length) { els.history.innerHTML = '<div class="empty-history">Your chats will appear here.</div>'; return; }
  els.history.innerHTML = "";
  for (const c of state.chats) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "hitem" + (state.chat && state.chat.id === c.id ? " active" : "");
    b.innerHTML = `<span>${esc(c.title)}</span><span class="del" title="Delete">${ICON.trash}</span>`;
    b.onclick = (e) => {
      if (e.target.closest(".del")) {
        state.chats = state.chats.filter((x) => x.id !== c.id);
        saveChats();
        if (state.chat && state.chat.id === c.id) newChat(); else renderHistory();
        return;
      }
      openChat(c.id);
    };
    els.history.append(b);
  }
}

function newChat() {
  if (state.busy) stop();
  state.chat = { id: uid(), title: "New chat", messages: [] };
  state.pending = [];
  renderAttachments();
  renderThread();
  renderHistory();
  closeSidebar();
  els.input.focus({ preventScroll: true });
}

function openChat(id) {
  if (state.busy) stop();
  const c = state.chats.find((x) => x.id === id);
  if (!c) return;
  state.chat = c;
  renderThread();
  renderHistory();
  closeSidebar();
}

function renderThread() {
  els.thread.innerHTML = "";
  const msgs = state.chat.messages;
  els.welcome.hidden = msgs.length > 0;
  els.title.textContent = msgs.length ? state.chat.title : "Nexus";
  for (const m of msgs) {
    if (m.role === "user") els.thread.append(userEl(m));
    else if (m.meta) els.thread.append(BotView.restore(m.meta).el);
    else els.thread.append(simpleBotEl(m.content));
  }
  els.scroller.scrollTop = msgs.length ? els.scroller.scrollHeight : 0;  // welcome starts at the top
}

function userEl(m) {
  const el = document.createElement("div");
  el.className = "msg user";
  if (m.files && m.files.length) {
    el.innerHTML = `<div class="files">${m.files.map((f) => `<span class="file-chip">${ICON.file}${esc(f)}</span>`).join("")}</div>`;
  }
  if (m.content) {
    const b = document.createElement("div");
    b.className = "bubble";
    b.textContent = m.content;
    el.append(b);
  }
  return el;
}

function simpleBotEl(text) {
  const el = document.createElement("div");
  el.className = "msg bot";
  el.innerHTML = `<div class="avatar"><img src="/icons/icon-192.png" alt=""></div><div class="body"><div class="md">${md(text)}</div></div>`;
  return el;
}

function autoScroll(force) {
  const s = els.scroller;
  if (force || s.scrollHeight - s.scrollTop - s.clientHeight < 160) s.scrollTop = s.scrollHeight;
}

/* ===================================================== attachments ==== */
function renderAttachments() {
  els.attachments.innerHTML = state.pending.map((f, i) => `
    <span class="att ${f.status === "err" ? "err" : ""}">${f.status === "uploading" ? '<span class="spin"></span>' : ICON.file}${esc(f.name)}
      <button class="x" type="button" data-i="${i}" aria-label="Remove">${ICON.x}</button></span>`).join("");
  els.attachments.querySelectorAll(".x").forEach((b) => (b.onclick = () => { state.pending.splice(+b.dataset.i, 1); renderAttachments(); updateSend(); }));
  updateSend();
}

async function uploadFiles(files) {
  if (!files.length) return;
  const items = [...files].map((f) => ({ name: f.name, status: "uploading" }));
  state.pending.push(...items);
  renderAttachments();
  const form = new FormData();
  form.append("session_id", state.chat.id);
  [...files].forEach((f) => form.append("files", f));
  try {
    const res = await fetch("/api/upload", { method: "POST", body: form, headers: authHeaders() });
    if (res.status === 401) { items.forEach((x) => (x.status = "err")); askPassword(); return; }
    const data = await res.json();
    items.forEach((x) => (x.status = res.ok && data.ok && data.added.includes(x.name) ? "ok" : "err"));
    if (!res.ok || !data.ok) toast(data.error || data.note || "Couldn't read that file");
  } catch {
    items.forEach((x) => (x.status = "err"));
    toast("Upload failed");
  }
  renderAttachments();
}

/* ============================================================ send ==== */
function authHeaders() { return state.password ? { "X-App-Password": state.password } : {}; }

function updateSend() {
  const hasText = els.input.value.trim().length > 0;
  const hasFiles = state.pending.some((f) => f.status === "ok");
  els.send.disabled = !state.busy && !hasText && !hasFiles;
  els.send.classList.toggle("stop", state.busy);
  els.send.setAttribute("aria-label", state.busy ? "Stop" : "Send");
}

function stop() {
  if (state.controller) state.controller.abort();
}

async function send(textArg) {
  if (state.busy) return stop();
  const text = (textArg ?? els.input.value).trim();
  if (state.pending.some((f) => f.status === "uploading")) return toast("Still reading your file…");
  const files = state.pending.filter((f) => f.status === "ok").map((f) => f.name);
  if (!text && !files.length) return;

  const chat = state.chat;
  if (!state.chats.includes(chat)) state.chats.unshift(chat);
  if (chat.title === "New chat") chat.title = (text || files[0]).slice(0, 48);
  const history = chat.messages.filter((m) => m.content).slice(-6).map((m) => ({ role: m.role, content: m.content }));
  const userMsg = { role: "user", content: text, files };
  chat.messages.push(userMsg);
  els.welcome.hidden = true;
  els.title.textContent = chat.title;
  els.thread.append(userEl(userMsg));
  els.input.value = "";
  autosize();
  state.pending = [];
  renderAttachments();
  renderHistory();
  autoScroll(true);

  if (!text) {  // files only: confirm, no LLM call
    const reply = `Got it - I've read **${files.join(", ")}**. Ask me anything about ${files.length > 1 ? "them" : "it"}.`;
    chat.messages.push({ role: "assistant", content: reply });
    els.thread.append(simpleBotEl(reply));
    saveChats();
    return autoScroll(true);
  }

  const view = new BotView({ live: true, open: state.opts.view });
  els.thread.append(view.el);
  autoScroll(true);
  state.busy = true;
  state.controller = new AbortController();
  updateSend();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ message: text, history, session_id: chat.id, web: true, team: true, deep: state.opts.deep }),
      signal: state.controller.signal,
    });
    if (res.status === 401) { view.fail("This demo is private - enter the password and resend."); askPassword(); }
    else if (!res.ok || !res.body) view.fail("The server didn't respond. Is it still running?");
    else await readEvents(res.body, (ev) => view.on(ev));
    if (!view.data.final && !view.data.error) view.fail("The answer was cut off.");
  } catch (err) {
    view.fail(err.name === "AbortError" ? "Stopped." : "Connection lost. Check that your phone is on the same Wi-Fi.");
  } finally {
    state.busy = false;
    state.controller = null;
    updateSend();
    const { run, final, error } = view.data;
    chat.messages.push({ role: "assistant", content: final ? final.text : view.data.text, meta: { run, final, error, text: view.data.text } });
    saveChats();
  }
}

async function readEvents(body, onEvent) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, cut);
      buf = buf.slice(cut + 2);
      for (const line of chunk.split("\n")) {
        if (line.startsWith("data: ")) {
          try { onEvent(JSON.parse(line.slice(6))); } catch (e) { console.warn("bad event", e); }
        }
      }
    }
  }
}

/* ======================================================= composer ==== */
function autosize() {
  els.input.style.height = "auto";
  els.input.style.height = Math.min(els.input.scrollHeight, 210) + "px";
  updateSend();
}

function renderChips() {
  els.chips.querySelectorAll(".chip").forEach((c) => {
    const k = c.dataset.opt;
    c.classList.toggle("on", !!state.opts[k]);
    c.setAttribute("aria-pressed", String(!!state.opts[k]));
  });
}

els.chips.addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (!chip) return;
  const k = chip.dataset.opt;
  state.opts[k] = !state.opts[k];
  store.set("nexus.opts", state.opts);
  renderChips();
  if (k === "view") document.querySelectorAll(".run").forEach((r) => r.classList.toggle("open", state.opts.view));
  const msg = {
    deep: state.opts.deep ? "Deep check: review → revise → answer" : "Fast mode: verify while answering",
    view: state.opts.view ? "Agent view on - watch the team work" : "Agent view off",
  }[k];
  toast(msg);
});

els.composer.addEventListener("submit", (e) => { e.preventDefault(); send(); });
els.input.addEventListener("input", autosize);
els.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !touch && !e.isComposing) { e.preventDefault(); send(); }
});
$("#attachBtn").onclick = () => els.fileInput.click();
els.fileInput.onchange = () => { uploadFiles(els.fileInput.files); els.fileInput.value = ""; };

// drag & drop files anywhere
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files); });

/* ===================================================== sidebar etc ==== */
function openSidebar() { els.sidebar.classList.add("open"); els.scrim.classList.add("show"); }
function closeSidebar() { els.sidebar.classList.remove("open"); els.scrim.classList.remove("show"); }
$("#menuBtn").onclick = openSidebar;
els.scrim.onclick = closeSidebar;
$("#newChat").onclick = newChat;
$("#newChatTop").onclick = newChat;
addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); newChat(); }
  if (e.key === "Escape" && state.busy) stop();
});

$("#phoneBtn").onclick = () => {
  // best address for a phone: the internet link if there is one, else the Wi-Fi one
  const local = /^(localhost|127\.|\[::1\])/.test(location.hostname);
  const url = local ? (state.info.public_url || state.info.lan_url || location.origin) : location.origin;
  $("#qrImg").src = "/api/qr.svg?url=" + encodeURIComponent(url);
  $("#lanUrl").textContent = url;
  $("#phoneHint").textContent = url.startsWith("https://")
    ? "Works anywhere - Wi-Fi or mobile data. Scan:"
    : "Connect your phone to the same Wi-Fi, then scan:";
  $("#phoneDialog").showModal();
};

function askPassword() {
  const dlg = $("#lockDialog");
  if (!dlg.open) dlg.showModal();
  setTimeout(() => $("#lockInput").focus(), 50);
}
$("#lockForm").onsubmit = async (e) => {
  e.preventDefault();
  const attempt = $("#lockInput").value;
  try {
    const res = await fetch("/api/check", { headers: { "X-App-Password": attempt } });
    if (!res.ok) { toast("Wrong password"); $("#lockInput").select(); return; }
  } catch { toast("Can't reach the server"); return; }
  state.password = attempt;
  store.set("nexus.pw", state.password);
  $("#lockDialog").close();
  toast("Unlocked");
};

// install as an app (Chrome/Edge/Android when served over https or localhost)
let installEvent = null;
addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); installEvent = e; $("#installBtn").hidden = false; });
$("#installBtn").onclick = async () => { if (!installEvent) return; installEvent.prompt(); await installEvent.userChoice; installEvent = null; $("#installBtn").hidden = true; };
if ("serviceWorker" in navigator && window.isSecureContext) navigator.serviceWorker.register("/sw.js").catch(() => {});

/* ============================================================ boot ===== */
function greet() {
  const h = new Date().getHours();
  $("#hello").textContent = h < 5 ? "Working late" : h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
}

function renderSuggestions() {
  const box = $("#suggest");
  box.innerHTML = SUGGESTIONS.map(([icon, tag, text], i) =>
    `<button class="sg" type="button" data-i="${i}"><span class="si">${icon}</span><span><small>${tag}</small><span>${esc(text)}</span></span></button>`).join("");
  box.querySelectorAll(".sg").forEach((b) => (b.onclick = () => send(SUGGESTIONS[+b.dataset.i][2])));
}

async function loadInfo() {
  try {
    const info = await (await fetch("/api/info")).json();
    state.info = info;
    const dot = $("#engineDot"), pill = $("#topPill");
    if (info.demo) {
      dot.className = "dot demo"; $("#engineText").textContent = "demo mode · sample replies";
      pill.classList.add("demo"); $("#topPillText").textContent = "demo mode";
    } else {
      dot.className = "dot on"; $("#engineText").textContent = "4 agents · online";
    }
    if (info.password) {  // ask unless the saved password still works
      const ok = state.password && (await fetch("/api/check", { headers: authHeaders() })).ok;
      if (!ok) askPassword();
    }
  } catch {
    $("#engineText").textContent = "offline";
  }
}

greet();
renderSuggestions();
renderChips();
newChat();
loadInfo().then(() => {
  // shareable "ask" links:  /?q=your+question   (&view=1 opens the agent view)
  const params = new URLSearchParams(location.search);
  if (params.get("view") === "1") { state.opts.view = true; renderChips(); }
  if (params.get("q")) { history.replaceState(null, "", "/"); send(params.get("q")); }
});

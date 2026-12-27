/* =====================================================================
   Nexus frontend: plain JavaScript, no build step.
   - reads the agents' events from /api/chat (Server-Sent Events over fetch)
   - shows the answer, who worked on it, and what the fact check found
   - safe markdown (HTML is escaped first), numbered citations, sources
   - chats are saved in this browser (localStorage); installable as an app
   ===================================================================== */
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
const store = {
  get(key, fallback) { try { const v = localStorage.getItem(key); return v == null ? fallback : JSON.parse(v); } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode / full */ } },
};
const secs = (ms) => `${(ms / 1000).toFixed(1)} s`;
const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const names = (list) => (list.length < 2 ? list.join("") : `${list.slice(0, -1).join(", ")} and ${list[list.length - 1]}`);
const isUrl = (s) => /^https?:\/\//.test(s || "");
const touch = matchMedia("(pointer: coarse)").matches;

const ICON = {
  file: '<svg viewBox="0 0 24 24"><path d="M14 3H7a2 2 0 00-2 2v14a2 2 0 002 2h10a2 2 0 002-2V8z"/><path d="M14 3v5h5"/></svg>',
  x: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  trash: '<svg viewBox="0 0 24 24"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/></svg>',
};

const SUGGESTIONS = [
  "Should a first-time buyer rent or buy a home?",
  "PostgreSQL or MongoDB for a new startup?",
  "Plan four weeks of Python for data analysis",
  "Who won the last IPL final?",
];

/* ------------------------------------------------------------------ state */
const state = {
  chats: store.get("nexus.chats", []),
  chat: null,
  opts: Object.assign({ deep: false, view: false }, store.get("nexus.opts", {})),   // view: show the work while it happens
  busy: false,
  controller: null,
  pending: [],                       // attachments: {name, status: uploading|ok|err}
  password: store.get("nexus.pw", ""),
  info: { demo: false, password: false, lan_url: "" },
};

const els = {
  main: $("#main"), thread: $("#thread"), welcome: $("#welcome"), scroller: $("#scroller"), input: $("#input"),
  send: $("#sendBtn"), composer: $("#composer"), history: $("#history"), title: $("#chatTitle"),
  sidebar: $("#sidebar"), scrim: $("#scrim"), attachments: $("#attachments"), fileInput: $("#fileInput"),
  toast: $("#toast"), status: $("#status"), deep: $("#deepOpt"),
};

function toast(msg) {
  els.toast.textContent = msg;
  els.toast.classList.add("show");
  clearTimeout(toast.t);
  toast.t = setTimeout(() => els.toast.classList.remove("show"), 2600);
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
    .replace(/\s*\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]/g, (_, nums) => nums.split(/\s*,\s*/).map((n) => cite(n, sources)).join(""))
    .replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g, '$1<a href="$2" target="_blank" rel="noopener noreferrer">$2</a>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[+i]}</code>`);
}

function cite(n, sources) {
  const src = sources && sources[+n - 1];
  if (src && isUrl(src.location)) {
    return `<a class="cite" href="${esc(src.location)}" target="_blank" rel="noopener noreferrer" title="${esc(src.title)}" aria-label="Source ${n}">${n}</a>`;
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
      html += `<pre><div class="code-head"><span>${esc(lang || "code")}</span><button type="button" data-copy>Copy</button></div><code tabindex="0">${esc(buf.join("\n"))}</code></pre>`;
    } else if (/^\s*$/.test(line)) {
      i++;
    } else if ((m = line.match(/^(#{1,6})\s+(.*)$/))) {           // heading
      const level = Math.min(m[1].length + 2, 5);                  // the question itself is the h2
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
      html += `<div class="table-wrap" tabindex="0"><table><thead><tr>${head.map((c) => `<th>${inline(c, sources)}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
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
  } catch { toast("Your browser did not allow copying"); }
}
document.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-copy]");
  if (btn) copyText(btn.closest("pre").querySelector("code").textContent);
});

/* ============================================================ sources == */
// Titles from Google News and Wikipedia end in " - Publisher"; other pages show their address.
const shorten = (text, max) => (text.length > max ? `${text.slice(0, max).replace(/\s+\S*$/, "")}…` : text);
function describe(source) {
  const title = shorten(String(source.title || ""), 110);
  if (!isUrl(source.location)) return { title, from: "your file" };
  let host = "";
  try { host = new URL(source.location).hostname.replace(/^www\./, ""); } catch { /* odd address: show the title only */ }
  const cut = title.lastIndexOf(" - ");
  if (cut > 0 && /(^|\.)(news\.google\.com|wikipedia\.org)$/.test(host)) {
    return { title: title.slice(0, cut), from: title.slice(cut + 3), href: source.location };
  }
  return { title, from: host, href: source.location };
}

const sourceLink = (source, brackets) => {
  const s = describe(source);
  const text = esc(s.title || s.from);
  return (s.href ? `<a href="${esc(s.href)}" target="_blank" rel="noopener noreferrer">${text}</a>` : text) + (brackets ? ` (${esc(s.from)})` : ` <small>${esc(s.from)}</small>`);
};

function sourcesHtml(sources, text) {
  if (!sources.length) return "";
  const used = new Set([...text.matchAll(/\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]/g)].flatMap((m) => m[1].split(",").map(Number)));
  const row = (s, i) => `<li><span>${i + 1}</span><span>${sourceLink(s)}</span></li>`;
  const pick = (want) => sources.map((s, i) => (used.has(i + 1) === want ? row(s, i) : "")).join("");
  const cited = pick(true), other = pick(false);
  const rest = sources.filter((_, i) => !used.has(i + 1)).length;
  return (cited ? `<h3>Sources</h3><ol>${cited}</ol>` : "")
    + (other ? `<details class="more"><summary>${count(rest, "page")} read but not used</summary><ol>${other}</ol></details>` : "");
}

/* ========================================================= fact check == */
// verdicts from the server: found | missing | conflict
function factsHtml(facts, open = false) {
  const items = facts.items || [];
  if (!items.length) return "";
  const total = items.length, n = (v) => items.filter((x) => x.verdict === v).length;
  const found = n("found"), conflict = n("conflict"), missing = n("missing");
  let result;
  if (found === total) result = total === 1 ? "it matches a source" : `${total === 2 ? "both" : `all ${total}`} match a source`;
  else if (missing === total) result = total === 1 ? "not found in the pages read" : "none found in the pages read";
  else {
    result = names([conflict && `${conflict} ${conflict === 1 ? "disagrees" : "disagree"} with a source`,
      found && `${found} ${found === 1 ? "matches" : "match"} a source`, missing && `${missing} ${missing === 1 ? "was" : "were"} not found`].filter(Boolean));
  }
  const mark = conflict ? "stop" : missing > found ? "none" : missing ? "slow" : "go";
  const quote = (x) => sourceLink(x.source, true) + (x.quote.startsWith("News headline (") ? "" : `: “${esc(x.quote)}”`);   // the link is the headline
  const word = { conflict: "Disagrees", found: "Matches", missing: "Not found" };
  const order = Object.keys(word);                                 // problems first
  const rows = [...items].sort((a, b) => order.indexOf(a.verdict) - order.indexOf(b.verdict));
  const why = (x, i) => (x.verdict !== "missing" ? quote(x)
    : i === total - 1 ? `The pages Nexus read don't say. ${missing === 1 ? "It" : "These"} may still be right.` : "");
  return `<details${open ? " open" : ""}><summary><i class="sig ${mark}"></i><span><b>Fact check</b> of ${count(total, "statement")}: ${result}.</span></summary>
    <ul>${rows.map((x, i) => `<li class="${esc(x.verdict)}"><b>${word[x.verdict] || ""}</b><div><p>${esc(x.text)}</p>${why(x, i) ? `<p class="why">${why(x, i)}</p>` : ""}</div></li>`).join("")}</ul></details>`;
}

/* ============================================= one answer in the chat == */
class AnswerView {
  constructor({ live = false, open = false } = {}) {
    this.data = { run: { planner: null, experts: [], checker: null }, text: "", final: null, facts: null, error: "" };
    this.stage = {};                   // planner | checker | answer | facts -> "active" | "done"
    this.working = new Set();          // experts typing right now
    this.t0 = performance.now();
    this.el = document.createElement("article");
    this.el.className = "a";
    this.el.innerHTML = `
      <div class="work${live ? " live" : ""}">
        <button class="work-head" type="button" aria-expanded="${open}"><span class="station active"></span><span class="work-text"><span aria-live="polite">Reading your question</span> <span class="work-more" hidden>${open ? "Hide work" : "Show work"}</span></span><span class="work-time"></span></button>
        <div class="route"${open ? "" : " hidden"}></div>
      </div>
      <p class="busy" hidden>The free AI service is busy or has reached today's limit, so this is only a sample reply. Please try again later.</p>
      <div class="md answer"></div>
      <div class="flagged" hidden></div>
      <div class="facts" hidden></div>
      <section class="sources" hidden></section>
      <div class="afoot"></div>`;
    const q = (s) => this.el.querySelector(s);
    Object.assign(this, {
      work: q(".work"), head: q(".work-head"), label: q(".work-text > span"), more: q(".work-more"), timeEl: q(".work-time"), route: q(".route"),
      answerEl: q(".answer"), notesEl: q(".flagged"), factsEl: q(".facts"), sourcesEl: q(".sources"), footEl: q(".afoot"), busyEl: q(".busy"),
    });
    this.head.addEventListener("click", () => {
      const show = this.route.hidden;
      this.route.hidden = !show;
      this.head.setAttribute("aria-expanded", String(show));
      this.more.textContent = show ? "Hide work" : "Show work";
      if (this.work.classList.contains("live")) { state.opts.view = show; store.set("nexus.opts", state.opts); }
    });
    if (live) {
      this.timer = setInterval(() => { this.timeEl.textContent = secs(performance.now() - this.t0); }, 100);
      this.slow = setTimeout(() => this.say("Waking the server up. After a quiet spell this takes up to a minute"), 7000);
    }
  }

  say(text) { this.label.textContent = text; }

  /* ---- "Show work": the junction, drawn from the data ---- */
  drawRoute() {
    const { planner, experts, checker } = this.data.run;
    this.more.hidden = !experts.length;
    if (!experts.length) { this.route.innerHTML = ""; return; }
    const { final, facts } = this.data;
    const n = experts.length || 1;
    const rails = experts.map((_, i) => `<span class="rail r${i % 3}" style="--track:${i}"></span>`).join("");
    const curve = (i, down) => { const x = 9 + i * 18; return `<path class="t${i % 3}" d="${down ? `M9 0C9 15 ${x} 9 ${x} 24` : `M${x} 0C${x} 15 9 9 9 24`}"/>`; };
    const fork = (down) => `<svg class="fork" viewBox="0 0 ${n * 18} 24" style="width:${n * 18}px" aria-hidden="true">${experts.map((_, i) => curve(i, down)).reverse().join("")}</svg>`;
    const step = (cls, st, title, body, t, inner = '<span class="rail"></span>', style = "") =>
      `<div class="step ${cls} ${st}"${style}>${inner}<span class="station ${st}"></span><div><b>${esc(title)}</b>${body}</div><time title="Time since the question was asked">${t ? secs(t) : ""}</time></div>`;
    const note = (text) => `<p class="note">${text}</p>`;

    const rows = [step("first", "done", "Planner", note(planner.fallback ? "The plan could not be read, so one general expert answers." : `Chose ${esc(names(experts.map((x) => x.name)))}.`), planner.t), fork(true)];
    experts.forEach((x, i) => {
      const active = this.working.has(x.name);
      const read = x.read || x.t != null ? { web: "web results", docs: "your files" } : {};
      const tools = (x.tools || []).map((t) => read[t]).filter(Boolean);
      rows.push(step(`expert r${i % 3}`, active ? "active" : x.t != null ? "done" : "wait", x.name,
        note(esc(x.instruction || "") + (tools.length ? ` <span>Read ${names(tools)}.</span>` : "") + (x.revised ? " <span>Rewritten after the checker's notes.</span>" : ""))
        + `<div class="xtext md" data-x="${i}">${active ? esc(x.text) : md(x.text)}</div>`, x.t, rails, ` style="--track:${i}"`));
    });
    rows.push(fork(false));
    const alone = experts.length === 1 && !checker;   // one expert was enough and wrote the answer itself
    const review = checker
      ? (checker.approved ? note("Found no mistakes in the experts' notes.") : `<ul class="issues">${checker.issues.map((x) => `<li><b>${esc(x.expert)}:</b> ${esc(x.issue)}</li>`).join("")}</ul>`)
      : note(this.stage.checker === "active" ? "Reading the experts' notes." : final ? (alone ? "Not needed, because there was only one expert." : "Was not needed.") : "");
    rows.push(step("", checker ? (checker.approved ? "done" : "warn") : this.stage.checker || "wait", "Checker", review, checker && checker.t));
    const checking = this.stage.facts === "active" || facts;
    rows.push(step(checking ? "" : "last", final ? "done" : this.stage.answer || "wait", "Answer", note(final ? (alone ? "Written by the expert directly." : "Written from the notes above.") : this.stage.answer ? "Writing." : ""), final && final.t));
    if (checking) {
      rows.push(step("last", facts ? "done" : "active", "Fact check", note(facts ? this.factsNote(facts) : "Comparing the facts with web pages."), facts && facts.t));
    }
    const figures = final ? `<p class="figures">${count(final.calls || 0, "AI call")}${final.tokens ? `, about ${final.tokens.toLocaleString("en-IN")} tokens` : ""}.</p>
      <details class="plan"><summary>The planner's plan as data</summary><pre>${esc(JSON.stringify({ mode: planner.mode, experts: planner.experts }, null, 2))}</pre></details>` : "";
    this.route.style.setProperty("--n", n);
    this.route.innerHTML = rows.join("") + figures;
  }

  factsNote(facts) {
    if (!facts.items.length) return "Nothing to compare: this answer has no facts to look up.";
    return `Compared ${count(facts.items.length, "statement")} with ${count(facts.passages, "passage")} from ${count(facts.pages, "page")}.`;
  }

  expert(name) { return this.data.run.experts.find((x) => x.name === name); }
  type(name, text) {                 // tokens arrive often: touch only this expert's text
    const i = this.data.run.experts.findIndex((x) => x.name === name);
    if (i < 0) return;
    this.data.run.experts[i].text += text;
    const el = this.route.querySelector(`[data-x="${i}"]`);
    if (el) el.textContent = this.data.run.experts[i].text;
  }

  /* ---- live events from the server ---- */
  on(ev) {
    clearTimeout(this.slow);
    const run = this.data.run;
    switch (ev.type) {
      case "planner_start":
        this.say("Reading your question");
        break;
      case "planner_done":
        run.planner = { mode: ev.mode, experts: ev.experts, t: ev.t, fallback: ev.fallback };
        if (ev.mode === "direct") { this.work.classList.add("quick"); this.say("Answering"); break; }
        this.work.classList.remove("quick");
        run.experts = ev.experts.map((x) => ({ name: x.name, instruction: x.instruction, tools: x.tools || [], text: "", t: null, revised: false }));
        run.experts.forEach((x) => this.working.add(x.name));
        this.say(run.experts.length > 1 ? `${names(run.experts.map((x) => x.name))} are working on it` : `${run.experts[0].name} is working on it`);
        this.drawRoute();
        break;
      case "expert_tools": {
        const x = this.expert(ev.name);
        if (x) { x.read = true; this.drawRoute(); }
        break;
      }
      case "expert_token":
      case "revise_token":
        this.type(ev.name, ev.text);
        break;
      case "expert_done":
      case "revise_done": {
        const x = this.expert(ev.name);
        if (!x) break;
        x.text = ev.text; x.t = ev.t;
        if (ev.type === "revise_done") x.revised = true;
        this.working.delete(ev.name);
        this.drawRoute();
        break;
      }
      case "checker_start":
        this.stage.checker = "active";
        this.say("The checker is reading the experts' notes");
        this.drawRoute();
        break;
      case "checker_done":
        run.checker = { approved: ev.approved, issues: ev.issues, t: ev.t };
        this.drawRoute();
        break;
      case "revise_start":
        this.say(`${names(ev.names)} ${ev.names.length > 1 ? "are" : "is"} fixing what the checker found`);
        ev.names.forEach((name) => { const x = this.expert(name); if (x) { x.text = ""; this.working.add(name); } });
        this.drawRoute();
        break;
      case "answer_start":
        this.stage.answer = "active";
        if (!run.planner) this.work.classList.add("quick");
        this.say(this.stage.checker === "active" && !run.checker ? "Writing the answer while the checker reads the notes" : "Writing the answer");
        this.drawRoute();
        break;
      case "answer_reset":  // the Planner switched from a direct reply to a team: start over
        cancelAnimationFrame(this.raf); this.raf = 0;
        this.data.text = ""; this.shown = 0;
        this.answerEl.innerHTML = "";
        break;
      case "answer_token":
        this.data.text += ev.text;
        this.paintAnswer();
        break;
      case "final":
        this.finish(ev);
        break;
      case "facts_start":
        this.stage.facts = "active";
        this.drawFacts();
        this.drawRoute();
        break;
      case "facts_done":
        this.data.facts = { items: ev.items, passages: ev.passages, pages: ev.pages, t: ev.t };
        this.stage.facts = "done";
        if (this.data.final) {
          if (ev.confidence) this.data.final.confidence = ev.confidence;
          if (!this.pendingFinal) this.paintFinal();
        }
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
      const backlog = this.data.text.length - this.shown;
      if (backlog > 0) {
        this.shown += Math.max(3, Math.ceil(backlog / 7));
        this.answerEl.innerHTML = md(stripConfidence(this.data.text.slice(0, this.shown)));
        autoScroll();
      }
      if (this.shown < this.data.text.length) { this.raf = requestAnimationFrame(step); return; }
      this.raf = 0;
      if (this.pendingFinal) { this.pendingFinal = false; this.done(); }
    };
    this.raf = requestAnimationFrame(step);
  }

  finish(final) {
    this.data.final = final;                       // saved even if the user leaves mid-animation
    if (this.raf) { this.pendingFinal = true; return; }          // let the typewriter finish first
    if (!this.data.text && final.text) {                         // nothing streamed: type the final text
      this.data.text = final.text;
      this.pendingFinal = true;
      return this.paintAnswer();
    }
    this.done();
  }

  done() {
    clearInterval(this.timer);
    this.work.classList.remove("live");
    this.work.classList.toggle("quick", this.data.final.mode !== "team");
    this.stage.answer = "done";
    this.paintFinal();
    autoScroll();
  }

  /* everything that is known once the answer is complete */
  paintFinal() {
    const { final, run } = this.data;
    const sources = final.sources || [];
    if (final.mode === "team") {
      const who = names(run.experts.map((x) => x.name));
      this.say(`${who} worked on this${run.checker ? ", and a checker read their notes" : ""}.`);
    }
    this.answerEl.innerHTML = md(final.text, sources);
    this.busyEl.hidden = !final.busy;
    this.data.text = final.text;

    if (final.notes && final.notes.length) {
      const fixed = final.verified;                // deep check: the experts already fixed these
      this.notesEl.hidden = false;
      this.notesEl.innerHTML = `<b>${fixed ? "Fixed before answering" : "The checker's notes on this answer"}</b>
        <ul>${final.notes.map((x) => `<li>${esc(x.replace(/^Fixed after review - /, ""))}</li>`).join("")}</ul>`;
    }
    this.drawFacts();
    this.sourcesEl.innerHTML = sourcesHtml(sources, final.text);
    this.sourcesEl.hidden = !sources.length;

    const level = final.confidence;
    this.footEl.innerHTML = `${level ? `<span class="conf ${esc(level.toLowerCase())}"><i></i>${esc(level)} confidence</span>` : ""}
      <span>${final.mode === "team" ? "Answered" : "Quick reply"} in ${secs(final.t)}</span>
      <button class="copy" type="button">Copy</button>`;
    this.footEl.querySelector(".copy").onclick = () => copyText(final.text);
    this.drawRoute();
  }

  drawFacts() {
    const { facts, final } = this.data;
    const typing = this.pendingFinal || !final;
    if (facts) this.factsEl.innerHTML = typing ? "" : factsHtml(facts, !!this.factsEl.querySelector("details[open]"));
    else if (this.stage.facts === "active" && !typing) {
      this.factsEl.innerHTML = `<p class="comparing" role="status"><span class="station active"></span>Comparing the facts with web pages</p>`;
    } else this.factsEl.innerHTML = "";
    this.factsEl.hidden = !this.factsEl.innerHTML;
  }

  fail(message, stopped = false) {
    clearInterval(this.timer); clearTimeout(this.slow);
    this.work.classList.remove("live");
    if (this.data.final) { this.stage.facts = ""; return this.drawFacts(); }   // only the fact check was lost
    this.working.clear();
    this.data.error = message;
    this.work.classList.toggle("quick", !this.data.run.experts.length);
    this.say("This answer was not finished.");
    this.answerEl.insertAdjacentHTML("beforeend", `<p class="${stopped ? "stopped" : "error"}">${esc(message)}</p>`);
    this.drawRoute();
  }

  /* ---- rebuild a finished answer from saved data ---- */
  static restore(saved) {
    const v = new AnswerView();
    const run = saved.run || {};
    v.data.run = { planner: run.planner || null, experts: run.experts || [], checker: run.checker || null };
    v.data.facts = saved.facts || null;
    if (saved.final) { v.data.final = saved.final; v.done(); }
    else { v.data.text = saved.text || ""; v.answerEl.innerHTML = md(stripConfidence(v.data.text)); v.fail(saved.error || "The answer was cut off.", /^(You stopped|Stopped)/.test(saved.error)); }
    return v;
  }
}

/* ============================================================ chats ==== */
function saveChats() {
  state.chats = state.chats.filter((c) => c.messages.length).slice(0, 30);
  store.set("nexus.chats", state.chats);
}

const bornAt = (chat) => chat.at || parseInt(chat.id.slice(-8), 36) || 0;   // older chats have the time in their id

function renderHistory() {
  if (!state.chats.length) { els.history.innerHTML = "<p>Your chats will be listed here. They stay in this browser.</p>"; return; }
  const today = new Date().setHours(0, 0, 0, 0);
  const group = (c) => (bornAt(c) >= today ? "Today" : bornAt(c) >= today - 864e5 ? "Yesterday" : "Earlier");
  let last = "";
  els.history.innerHTML = state.chats.map((c) => {
    const g = group(c);
    const head = g === last ? "" : `<h2>${g}</h2>`;
    last = g;
    const active = state.chat && state.chat.id === c.id;
    return `${head}<div class="chat${active ? " active" : ""}"><button class="open" type="button" data-open="${esc(c.id)}"${active ? ' aria-current="page"' : ""}>${esc(c.title)}</button>
      <button class="del" type="button" data-del="${esc(c.id)}" aria-label="Delete “${esc(c.title)}”" title="Delete">${ICON.trash}</button></div>`;
  }).join("");
}

els.history.addEventListener("click", (e) => {
  const open = e.target.closest("[data-open]"), del = e.target.closest("[data-del]");
  if (open) openChat(open.dataset.open);
  if (del) {
    state.chats = state.chats.filter((c) => c.id !== del.dataset.del);
    saveChats();
    if (state.chat && state.chat.id === del.dataset.del) newChat(); else renderHistory();
  }
});

function newChat() {
  if (state.busy) stop();
  state.chat = { id: uid(), at: Date.now(), title: "New chat", messages: [] };
  state.pending = [];
  renderAttachments();
  renderThread();
  renderHistory();
  closeSidebar();
  if (!touch) els.input.focus({ preventScroll: true });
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

function showTitle() {
  const started = state.chat.messages.length > 0;
  els.welcome.hidden = started;
  els.main.classList.toggle("home", !started);
  els.title.textContent = started ? state.chat.title : "Nexus";
  document.title = started ? `${state.chat.title} - Nexus` : "Nexus";
}

function renderThread() {
  els.thread.innerHTML = "";
  for (const m of state.chat.messages) {
    if (m.role === "user") els.thread.append(questionEl(m));
    else if (m.meta) els.thread.append(AnswerView.restore(m.meta).el);
    else els.thread.append(plainEl(m.content));
  }
  showTitle();
  els.scroller.scrollTop = state.chat.messages.length ? els.scroller.scrollHeight : 0;
}

function questionEl(m) {
  const el = document.createElement("div");
  const text = m.content || "";
  el.className = "q" + (text.length > 140 || text.includes("\n") ? " long" : "");
  el.innerHTML = (m.files && m.files.length ? `<div class="files">${m.files.map((f) => `<span>${ICON.file}${esc(f)}</span>`).join("")}</div>` : "")
    + (text ? `<h2>${esc(text)}</h2>` : "");
  return el;
}

function plainEl(text) {
  const el = document.createElement("article");
  el.className = "a";
  el.innerHTML = `<div class="md">${md(text)}</div>`;
  return el;
}

function autoScroll(force) {
  const s = els.scroller;
  if (force || s.scrollHeight - s.scrollTop - s.clientHeight < 160) s.scrollTop = s.scrollHeight;
}

/* ===================================================== attachments ==== */
function renderAttachments() {
  els.attachments.innerHTML = state.pending.map((f, i) => `
    <span class="att ${f.status === "err" ? "err" : ""}">${f.status === "uploading" ? '<span class="station active"></span>' : ICON.file}${esc(f.name)}${f.status === "uploading" ? " (reading)" : f.status === "err" ? " (could not be read)" : ""}
      <button type="button" data-i="${i}" aria-label="Remove ${esc(f.name)}">${ICON.x}</button></span>`).join("");
  els.attachments.querySelectorAll("button").forEach((b) => (b.onclick = () => { state.pending.splice(+b.dataset.i, 1); renderAttachments(); }));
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
    if (res.status === 401) { items.forEach((x) => (x.status = "err")); renderAttachments(); askPassword(); return; }
    const data = await res.json();
    items.forEach((x) => (x.status = res.ok && data.ok && data.added.includes(x.name) ? "ok" : "err"));
    if (!res.ok || !data.ok) toast(data.error || data.note || "That file could not be read");
  } catch {
    items.forEach((x) => (x.status = "err"));
    toast("The upload did not go through");
  }
  renderAttachments();
}

/* ============================================================ send ==== */
function authHeaders() { return state.password ? { "X-App-Password": state.password } : {}; }

function updateSend() {
  const ready = els.input.value.trim().length > 0 || state.pending.some((f) => f.status === "ok");
  els.send.disabled = !state.busy && !ready;
  els.send.classList.toggle("stop", state.busy);
  els.send.textContent = state.busy ? "Stop" : "Ask";
}

function stop() {
  if (state.controller) state.controller.abort();
}

async function send(textArg) {
  if (state.busy) return stop();
  const text = (textArg ?? els.input.value).trim();
  if (state.pending.some((f) => f.status === "uploading")) return toast("Your file is still being read");
  const files = state.pending.filter((f) => f.status === "ok").map((f) => f.name);
  if (!text && !files.length) return;

  const chat = state.chat;
  if (!state.chats.includes(chat)) state.chats.unshift(chat);
  if (chat.title === "New chat") chat.title = (text || files[0]).slice(0, 60);
  const history = chat.messages.filter((m) => m.content).slice(-6).map((m) => ({ role: m.role, content: m.content }));
  const question = { role: "user", content: text, files };
  chat.messages.push(question);
  showTitle();
  els.thread.append(questionEl(question));
  els.input.value = "";
  state.pending = [];
  renderAttachments();
  autosize();
  renderHistory();
  autoScroll(true);

  if (!text) {  // files only: confirm, no AI call
    const reply = `I have read **${names(files)}**. What would you like to know about ${files.length > 1 ? "them" : "it"}?`;
    chat.messages.push({ role: "assistant", content: reply });
    els.thread.append(plainEl(reply));
    saveChats();
    return autoScroll(true);
  }

  const view = new AnswerView({ live: true, open: state.opts.view });
  els.thread.append(view.el);
  autoScroll(true);
  const controller = new AbortController();
  state.busy = true;
  state.controller = controller;
  updateSend();

  // The answer is saved and the box is free again as soon as the answer is
  // complete. The fact check arrives a little later and is saved with it.
  let message = null;
  const save = () => {
    const { run, final, facts, error, text: partial } = view.data;
    if (!message) { message = { role: "assistant" }; chat.messages.push(message); }
    message.content = final ? final.text : partial;
    message.meta = { run, final, facts, error, text: final ? "" : partial };
    saveChats();
  };
  const release = () => {
    if (state.controller !== controller) return;
    state.busy = false;
    state.controller = null;
    updateSend();
  };

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({
        message: text, history, session_id: chat.id, web: true, team: true, deep: state.opts.deep,
        utc_offset: -new Date().getTimezoneOffset(),  // this device's clock: the server runs on UTC
      }),
      signal: controller.signal,
    });
    if (res.status === 401) { view.fail("This demo is private. Enter the password, then ask again."); askPassword(); }
    else if (!res.ok || !res.body) view.fail("The server did not answer. Please try again in a minute.");
    else {
      await readEvents(res.body, (ev) => {
        view.on(ev);
        if (ev.type === "final") { save(); release(); }
      });
    }
    if (!view.data.final && !view.data.error) view.fail("The answer was cut off. Please ask again.");
    else if (view.stage.facts === "active") view.fail();
  } catch (err) {
    if (err.name === "AbortError") view.fail("You stopped this answer.", true);
    else view.fail("The connection was lost. Check your internet and ask again.");
  } finally {
    release();
    save();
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

els.deep.checked = !!state.opts.deep;
els.deep.addEventListener("change", () => { state.opts.deep = els.deep.checked; store.set("nexus.opts", state.opts); });
els.composer.addEventListener("submit", (e) => { e.preventDefault(); send(); });
els.composer.addEventListener("click", (e) => { if (e.target === els.composer) els.input.focus(); });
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
function openSidebar() { els.sidebar.classList.add("open"); els.scrim.classList.add("show"); $("#newChat").focus(); }
function closeSidebar() { els.sidebar.classList.remove("open"); els.scrim.classList.remove("show"); }
$("#menuBtn").onclick = openSidebar;
els.scrim.onclick = closeSidebar;
$("#newChat").onclick = newChat;
$("#newChatTop").onclick = newChat;
addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); newChat(); }
  if (e.key !== "Escape" || $("dialog[open]")) return;
  if (els.sidebar.classList.contains("open")) { closeSidebar(); $("#menuBtn").focus(); }
  else if (state.busy) stop();
});

$("#phoneBtn").onclick = () => {
  // best address for a phone: the internet link if there is one, else the Wi-Fi one
  const local = /^(localhost|127\.|\[::1\])/.test(location.hostname);
  const url = local ? (state.info.public_url || state.info.lan_url || location.origin) : location.origin;
  $("#qrImg").src = "/api/qr.svg?url=" + encodeURIComponent(url);
  $("#lanUrl").textContent = url;
  $("#phoneHint").textContent = url.startsWith("https://")
    ? "Scan this code with your phone's camera. It works on Wi-Fi and on mobile data."
    : "Connect your phone to the same Wi-Fi as this computer, then scan this code.";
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
  const problem = (text) => { $("#lockError").textContent = text; $("#lockError").hidden = !text; };
  problem("");
  try {
    const res = await fetch("/api/check", { headers: { "X-App-Password": attempt } });
    if (!res.ok) { problem("That password is not right."); $("#lockInput").select(); return; }
  } catch { problem("The server cannot be reached. Please try again in a minute."); return; }
  state.password = attempt;
  store.set("nexus.pw", state.password);
  $("#lockDialog").close();
};

// install as an app (Chrome/Edge/Android when served over https or localhost)
let installEvent = null;
addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); installEvent = e; $("#installBtn").hidden = false; });
$("#installBtn").onclick = async () => { if (!installEvent) return; installEvent.prompt(); await installEvent.userChoice; installEvent = null; $("#installBtn").hidden = true; };
if ("serviceWorker" in navigator && window.isSecureContext) navigator.serviceWorker.register("/sw.js").catch(() => {});

/* ============================================================ boot ===== */
$("#suggest").innerHTML = SUGGESTIONS.map((q) => `<li><button type="button">${esc(q)}</button></li>`).join("");
$("#suggest").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) send(b.textContent); });

async function loadInfo() {
  const say = (text) => { els.status.textContent = text; els.status.hidden = !text; };
  try {
    state.info = await (await fetch("/api/info")).json();
    say(state.info.demo ? "Demo mode: sample replies, no AI is connected." : "");
    if (state.info.password) {  // ask unless the saved password still works
      const ok = state.password && (await fetch("/api/check", { headers: authHeaders() })).ok;
      if (!ok) askPassword();
    }
  } catch {
    say("The server cannot be reached.");
  }
}

newChat();
loadInfo().then(() => {
  // shareable "ask" links:  /?q=your+question   (&view=1 shows the work)
  const params = new URLSearchParams(location.search);
  if (params.get("view") === "1") state.opts.view = true;
  if (params.get("q")) { history.replaceState(null, "", "/"); send(params.get("q")); }
});

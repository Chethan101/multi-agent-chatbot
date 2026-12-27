"""Streamlit UI: a ChatGPT-style chatbot powered by a team of AI agents.

Run:  streamlit run app.py
Visitors only see the chat. The LLM provider, API key and model names live
ONLY on the backend (.env locally, or Secrets on Streamlit Cloud). Nothing
about keys or models is shown or editable in the browser.

Layout:
- Message box with a 📎 attach button (PDF/TXT) - like ChatGPT.
- Option chips above it: Web search · Agent team · Show how agents work.
- Optional live "agent view": Planner -> Experts -> Checker -> Answer.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import time

import streamlit as st

from agents.executor import ToolContext
from agents.pipeline import PipelineResult, run_multi_agent, run_single_agent
from llm import LLMClient, get_setting, load_config
from rag import build_index

log = logging.getLogger("nexus")  # technical details go to the server log, not the page

APP_NAME = "Nexus"
USER_AVATAR = ":material/person:"
BOT_AVATAR = ":material/auto_awesome:"
OPT_WEB, OPT_TEAM, OPT_SHOW = "🌐 Web search", "👥 Agent team", "🔍 Show how agents work"
MODE_LABELS = {"direct": "Answered by Planner", "team": "Agent team", "single": "Single agent"}
SUGGESTIONS = [
    ("💰", "Compare renting vs buying a home: what should I consider financially?"),
    ("📚", "Plan a 4-week study schedule to learn Python for data analysis."),
    ("🎮", "Who was the first streamer to finish GTA 6?"),
    ("🚀", "How should a small startup choose between PostgreSQL and MongoDB?"),
]
HOW_IT_WORKS = [
    ("🧭", "Planner", "Reads your question. Answers simple ones itself, or assembles a team."),
    ("🧑‍🔬", "Experts", "1-3 specialists work in parallel, using web and document search."),
    ("🔎", "Checker", "Reviews their work for errors, gaps and contradictions."),
    ("📝", "Answer", "Merges everything into one reply with sources and confidence."),
]

CSS = """
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {display: none;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 800px; padding-top: 2.5rem; padding-bottom: 9rem;}
.hero {text-align: center; margin: 6vh 0 1.6rem 0;}
.hero .logo {font-size: 2.6rem;}
.hero h1 {font-size: 2.1rem; font-weight: 600; margin: .3rem 0 .4rem 0; padding: 0;}
.hero p {opacity: .65; font-size: 1.02rem; margin: 0;}
.how {display: grid; grid-template-columns: repeat(4, 1fr); gap: .5rem; margin: 0 0 1.4rem 0;}
.how div {border: 1px solid rgba(127,127,127,.25); border-radius: 14px; padding: .7rem .75rem;
          font-size: .82rem; line-height: 1.35;}
.how b {display: block; font-size: .92rem; margin-bottom: .2rem;}
.how span {opacity: .7;}
@media (max-width: 640px) {.how {grid-template-columns: repeat(2, 1fr);}}
/* user messages: right-aligned bubble, like ChatGPT */
[data-testid="stChatMessage"] {background: transparent; padding: .4rem 0;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {flex-direction: row-reverse;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    background: rgba(127,127,127,.14); border-radius: 18px; padding: .55rem 1rem;
    flex-grow: 0; max-width: 80%; margin-left: auto;}
.chips {display: flex; flex-wrap: wrap; gap: .35rem; margin-top: .35rem;}
.chips span {border: 1px solid rgba(127,127,127,.35); border-radius: 999px;
             padding: .1rem .6rem; font-size: .78rem; opacity: .85;}
/* suggestion cards */
div[data-testid="stButton"] > button {text-align: left; justify-content: flex-start;
    border-radius: 14px; padding: .8rem 1rem; min-height: 4.2rem; white-space: normal;}
div[data-testid="stButton"] > button > div {justify-content: flex-start; text-align: left; width: 100%;}
.meta {opacity: .55; font-size: .8rem; margin-top: .2rem;}
</style>
"""

st.set_page_config(page_title=f"{APP_NAME} · Multi-Agent Assistant", page_icon="✨",
                   layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.session_state.setdefault("messages", [])    # chat memory: {role, content, files?, meta?}
st.session_state.setdefault("docs", {})        # attached files: name -> bytes
st.session_state.setdefault("doc_index", None) # in-memory FAISS index over all docs


# ------------------------------------------------------------ password gate --
def password_gate() -> None:
    """Optional: if APP_PASSWORD is set in secrets, ask for it before the chat."""
    password = get_setting("APP_PASSWORD")
    if not password or st.session_state.get("authed"):
        return
    st.markdown(f'<div class="hero"><div class="logo">✨</div><h1>{APP_NAME}</h1>'
                f"<p>This demo is private. Enter the password to continue.</p></div>",
                unsafe_allow_html=True)
    entered = st.text_input("Password", type="password", label_visibility="collapsed",
                            placeholder="Password")
    if entered and hmac.compare_digest(entered, password):
        st.session_state.authed = True
        st.rerun()
    elif entered:
        st.error("Wrong password.")
    st.stop()


# ------------------------------------------------------------ backend bits --
def make_client() -> LLMClient:
    """Provider, key and models come only from backend config (.env / Secrets)."""
    behind_utc = st.context.timezone_offset  # the browser's clock, in minutes (None if unknown)
    return LLMClient(load_config(), utc_offset=None if behind_utc is None else -behind_utc)


def add_documents(files) -> str:
    """Add attached files to the chat's document set and rebuild the index."""
    for f in files:
        st.session_state.docs[f.name] = f.getvalue()
    index, note = build_index(list(st.session_state.docs.items()), make_client().embeddings())
    st.session_state.doc_index = index
    return note


def new_chat() -> None:
    st.session_state.messages = []
    st.session_state.docs = {}
    st.session_state.doc_index = None


# ---------------------------------------------------------- live agent view --
class LiveView:
    """Turns pipeline events into st.status boxes (only when 'show agents' is on)."""

    def __init__(self):
        self.boxes = {}

    def _open(self, key: str, label: str):
        self.boxes[key] = st.status(label, state="running", expanded=False)

    def _done(self, key: str, label: str, body: str = "", state: str = "complete"):
        self.boxes[key].update(label=label, state=state)
        if body:
            self.boxes[key].markdown(body)

    def __call__(self, event: str, **data) -> None:
        if event == "planner_start":
            self._open("planner", "🧭 Planner is reading your question...")
        elif event == "planner_done":
            plan = data["plan"]
            if plan.mode == "direct" and plan.answer.strip():
                self._done("planner", "🧭 Planner: simple message → answered it directly",
                           "No team needed, so the Planner replied itself (1 LLM call).")
            elif plan.mode == "direct":
                self._done("planner", "🧭 Planner: simple question → direct answer")
            else:
                note = " (fallback)" if data["fallback"] else ""
                body = "\n".join(f"- **{e.name}**: {e.instruction}  \n  tools: "
                                 f"{', '.join(e.tools) or 'none'}" for e in plan.experts)
                self._done("planner", f"🧭 Planner: assembled a team of {len(plan.experts)}{note}", body)
        elif event == "experts_start":
            for e in data["experts"]:
                self._open(e.name, f"🧑‍🔬 {e.name} is working...")
        elif event == "expert_done":
            r = data["result"]
            self._done(r.spec.name, f"✅ {r.spec.name}: done", r.answer)
        elif event == "checker_start":
            self._open("checker", "🔎 Checker is reviewing the answers...")
        elif event == "checker_done":
            review = data["review"]
            if review.approved:
                self._done("checker", "🔎 Checker: approved ✅", "No issues found.")
            else:
                body = "\n".join(f"- **{i.expert}**: {i.issue}" for i in review.issues)
                self._done("checker", f"🔎 Checker: found {len(review.issues)} issue(s) → revision",
                           body, state="error")
        elif event == "revise_start":
            for name in data["names"]:
                self._open(f"rev:{name}", f"✏️ {name} is revising...")
        elif event == "revise_done":
            r = data["result"]
            self._done(f"rev:{r.spec.name}", f"✅ {r.spec.name}: revised", r.answer)
        elif event == "answer_start":
            self._open("answer", "📝 Writing the final answer...")
        elif event == "answer_done":
            self._done("answer", "📝 Final answer ready")


# ------------------------------------------------------------------ chat ---
def chips(names: list[str]) -> None:
    """Small 'attachment' chips under a user message."""
    html = "".join(f"<span>📎 {n}</span>" for n in names)
    st.markdown(f'<div class="chips">{html}</div>', unsafe_allow_html=True)


def render_extras(meta: dict, show_agents: bool) -> None:
    """Confidence + sources under an answer; stats and trace if 'show agents'."""
    bits = [f"Confidence: {meta['confidence']}"] if meta.get("confidence") else []
    if show_agents and meta.get("trace"):
        bits += [meta["label"], f"{meta['seconds']}s", f"{meta['calls']} LLM call(s)",
                 f"~{meta['tokens']} tokens"]
    if bits:
        st.markdown(f'<div class="meta">{" · ".join(bits)}</div>', unsafe_allow_html=True)
    if meta.get("sources"):
        with st.expander("📚 Sources"):
            st.markdown(meta["sources"])
    if show_agents and meta.get("trace"):
        if meta.get("fallback"):
            st.caption("⚠️ The AI service was unavailable, so the agents used sample replies.")
        with st.expander("🔍 How the agents answered this"):
            for step in meta["trace"]:
                st.markdown(f"**{step['agent']}**")
                st.markdown(step["output"])
                st.divider()


def type_out(text: str):
    """Yield the answer word by word for a ChatGPT-like typing effect."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.012)


def handle_message(text: str, files, options: list[str]) -> None:
    """Show the user's message, run the agents, and save everything to memory."""
    names = [f.name for f in files]
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": text, "files": names})
    with st.chat_message("user", avatar=USER_AVATAR):
        if text:
            st.markdown(text)
        if names:
            chips(names)

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        if files:
            with st.spinner("Reading your document(s)..."):
                note = add_documents(files)
            if st.session_state.doc_index is None:
                st.warning(note)
        if not text:  # files only: confirm, no LLM call needed
            reply = (f"Got it, I've read **{', '.join(names)}**. Ask me anything about it."
                     if st.session_state.doc_index is not None else
                     "I couldn't read any text from that file. Is it a scanned PDF?")
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
            return

        show = OPT_SHOW in options
        client = make_client()
        ctx = ToolContext(doc_index=st.session_state.doc_index,
                          web_enabled=OPT_WEB in options and not client.demo)
        runner = run_multi_agent if OPT_TEAM in options else run_single_agent
        if show:
            result: PipelineResult = asyncio.run(runner(client, text, history, ctx, LiveView()))
        else:
            with st.spinner("Thinking..."):
                result = asyncio.run(runner(client, text, history, ctx))
        for warning in result.warnings:  # details (already key-redacted) -> server log only
            log.warning(warning)
        if result.warnings:
            st.info("The AI service is busy or unavailable right now, so this is a sample "
                    "reply. Please try again in a minute.", icon="⏳")
        st.write_stream(type_out(result.answer.text))
        meta = {"label": MODE_LABELS.get(result.mode, result.mode), "seconds": result.stats.seconds,
                "calls": result.stats.llm_calls, "tokens": result.stats.approx_tokens,
                "confidence": result.answer.confidence, "sources": result.answer.sources,
                "trace": result.trace, "fallback": bool(result.warnings)}
        render_extras(meta, show)
    st.session_state.messages.append({"role": "assistant", "content": result.answer.text,
                                      "meta": meta})


def welcome() -> str | None:
    """Empty-chat screen: greeting, how it works, suggestion cards."""
    st.markdown(f'<div class="hero"><div class="logo">✨</div><h1>How can I help you today?</h1>'
                f"<p>Ask anything, in any domain. Attach a PDF/TXT with <b>＋</b> to chat with it.</p></div>",
                unsafe_allow_html=True)
    cards = "".join(f"<div><b>{icon} {name}</b><span>{text}</span></div>"
                    for icon, name, text in HOW_IT_WORKS)
    st.markdown(f'<div class="how">{cards}</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, (icon, text) in enumerate(SUGGESTIONS):
        if cols[i % 2].button(f"{icon}  {text}", key=f"suggest_{i}", use_container_width=True):
            return text
    return None


def input_bar():
    """Option chips + message box (with 📎 attach), pinned at the bottom."""
    bottom = getattr(st, "_bottom", None) or st.container()  # pinned bar if available
    with bottom:
        options = st.pills("Options", [OPT_WEB, OPT_TEAM, OPT_SHOW], selection_mode="multi",
                           default=[OPT_WEB, OPT_TEAM], key="options",
                           label_visibility="collapsed")
        submitted = st.chat_input(f"Message {APP_NAME}...", accept_file="multiple",
                                  file_type=["pdf", "txt"])
    return options or [], submitted


def main() -> None:
    password_gate()
    with st.sidebar:
        st.markdown(f"### ✨ {APP_NAME}")
        st.button("＋ New chat", on_click=new_chat, use_container_width=True)
        if st.session_state.docs:
            st.caption("Documents in this chat:")
            chips(list(st.session_state.docs))
        st.caption("A multi-agent assistant · LangChain & Streamlit")

    options, submitted = input_bar()
    clicked = welcome() if not st.session_state.messages else None
    for msg in st.session_state.messages:
        avatar = USER_AVATAR if msg["role"] == "user" else BOT_AVATAR
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["content"]:
                st.markdown(msg["content"])
            if msg.get("files"):
                chips(msg["files"])
            if msg.get("meta"):
                render_extras(msg["meta"], OPT_SHOW in options)

    if submitted is not None:
        text = submitted if isinstance(submitted, str) else (submitted.text or "")
        files = [] if isinstance(submitted, str) else list(submitted.files or [])
        if text.strip() or files:
            handle_message(text.strip(), files, options)
    elif clicked:
        handle_message(clicked, [], options)
        st.rerun()  # hide the welcome screen once the chat has started


main()

"""LLM layer: one small, pluggable, STREAMING wrapper around LangChain chat models.

What lives here:
- PROVIDERS registry  -> add a new provider with ONE line.
- Settings loading    -> from .env or .streamlit/secrets.toml (never hard-coded,
                         never sent to the browser).
- DemoChatModel       -> fake, offline replies that stream word by word.
- LLMClient           -> FAST / SMART slots, token streaming, timeout, retry with
                         backoff, friendly errors, automatic fallback to demo
                         mode, and per-question stats (calls, time, approx tokens).
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterator

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))


# --------------------------------------------------------------------------
# Provider registry. To add OpenAI later, add ONE line (and pip install it):
#   "openai": Provider("OPENAI_API_KEY", "gpt-4o-mini", "gpt-4o",
#                      "langchain_openai.ChatOpenAI"),
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Provider:
    key_name: str            # env / secrets variable holding the API key
    fast_model: str          # default FAST model (experts)
    smart_model: str         # default SMART model (planner/checker/answer)
    chat_class: str          # dotted path to the LangChain chat model class
    embed_class: str = ""    # dotted path to a FREE embeddings class ("" = none)
    embed_model: str = ""
    extra: tuple = ()        # extra constructor kwargs, e.g. (("thinking_level", "low"),)
    backups: tuple = ()      # used while the models above are at their limit or slow; each has its own free limit


PROVIDERS: dict[str, Provider] = {
    "google_genai": Provider("GOOGLE_API_KEY", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite",
                             "langchain_google_genai.ChatGoogleGenerativeAI",
                             "langchain_google_genai.GoogleGenerativeAIEmbeddings",
                             "models/gemini-embedding-001",
                             extra=(("thinking_level", "low"),),    # less "thinking" = faster
                             backups=("gemini-3.1-flash-lite", "gemini-3-flash-preview")),
    "groq": Provider("GROQ_API_KEY", "llama-3.1-8b-instant", "llama-3.3-70b-versatile",
                     "langchain_groq.ChatGroq"),
    "demo": Provider("", "demo-fast", "demo-smart", ""),
}

TIMEOUT_SECONDS = 45     # max time for one LLM call
FIRST_WORD_SECONDS = 2.5 # a model that has not started by then gets company from the next one
SLOW_SECONDS = 120       # after that, the slow one is asked last for this long, and for longer if it happens again
MAX_RETRIES = 3          # retries on rate-limit / overload / timeout errors
BACKOFF_SECONDS = 1.5    # first wait; doubles each retry (1.5, 3, 6)
CONTINUE = "Your reply was cut off. Continue with the next word{}. Do not repeat or explain anything else."
log = logging.getLogger("nexus.llm")


def get_setting(name: str, default: str = "") -> str:
    """Read a setting from Streamlit secrets (if any), then environment/.env."""
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass  # no secrets.toml, or Streamlit not used
    return os.getenv(name, default)


def _load_class(dotted_path: str):
    """Import a class from a dotted path like 'pkg.module.ClassName'."""
    module_name, class_name = dotted_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)


# --------------------------------------------------------------------------
# Demo model: deterministic fake replies, chosen by the "ROLE: X" line.
# --------------------------------------------------------------------------
def _find(pattern: str, text: str, default: str = "") -> str:
    match = re.search(pattern, text, re.MULTILINE)
    return match.group(1).strip() if match else default


# keyword -> expert name, used by the demo planner to look "domain aware"
DEMO_EXPERTS = {
    ("health", "diet", "sleep", "exercise", "symptom", "medical"): "Health Expert",
    ("money", "invest", "budget", "financ", "rent", "mortgage", "stock", "loan", "tax"): "Finance Expert",
    ("code", "python", "software", "api", "database", "bug", "program"): "Software Engineer",
    ("travel", "trip", "visit", "flight", "itinerary"): "Travel Planner",
    ("law", "legal", "contract", "rights"): "Legal Analyst",
    ("learn", "study", "exam", "course", "teach"): "Learning Coach",
    ("market", "startup", "business", "product", "customer"): "Business Strategist",
}
COMPLEX_WORDS = ("compare", " vs", "versus", "pros", "cons", "plan", "strategy",
                 "should i", "how do i", "difference", "analy", "steps", "trade-off")


def _demo_planner(question: str, system: str) -> str:
    q = question.lower()
    if len(q.split()) < 7 and not any(w in q for w in COMPLEX_WORDS):
        if re.match(r"^\W*(hi|hello|hey|thanks|thank you|good (morning|evening))\b", q):
            return "DIRECT\nHello! 👋 I'm **Nexus**, a multi-agent assistant. Ask me anything, in any domain."
        return (f"DIRECT\n(demo) A quick answer to \"{question}\" would go here. "
                f"This is a sample reply: no AI model is connected.")
    tools = [t for t in ("docs", "web") if f'"{t}"' in system]
    experts = [name for words, name in DEMO_EXPERTS.items() if any(w in q for w in words)]
    experts = (experts or ["Domain Expert"])[:2] + ["Critical Reviewer"]
    return json.dumps({"mode": "team", "experts": [
        {"name": n, "instruction": f"Cover the question from the view of a {n}.", "tools": tools}
        for n in experts[:3]]})


def _demo_reply(system: str, user: str) -> str:
    """Return a plausible fake reply for the agent role in the system prompt."""
    role = _find(r"^ROLE: (\w+)", system, "DIRECT")
    question = _find(r"^QUESTION: (.*)$", user, "your question")
    cite = " [1]" if "<data" in user else ""

    if role == "PLANNER":
        return _demo_planner(question, system)
    if role == "EXPERT":
        name = _find(r'You are "(.*?)"', system, "Expert")
        return (f"(demo) As the {name}: for \"{question}\" the key points are "
                f"(1) clarify the goal and constraints, (2) weigh the main options "
                f"and their trade-offs{cite}, (3) pick a practical next step.")
    if role == "REVISE":
        name = _find(r'You are "(.*?)"', system, "Expert")
        return (f"(demo, revised) As the {name}: same points, now with an example "
                f"and stated assumptions{cite}.")
    if role == "CHECKER":
        names = re.findall(r"^### Expert: (.*)$", user, re.MULTILINE)
        if names and "(demo, revised)" not in user:
            return json.dumps({"approved": False, "issues": [
                {"expert": names[0], "issue": "Add a concrete example and state assumptions."}]})
        return json.dumps({"approved": True, "issues": []})
    if role == "JUDGE":
        answer = _find(r"^ANSWER:\s*([\s\S]*)", user, "")
        score = 3 + (len(answer) > 300) + (len(answer) > 600)  # simple length heuristic
        return json.dumps({"score": min(score, 5), "reason": "demo heuristic (length based)"})
    if role == "ANSWER":
        points = re.findall(r"^\(demo.*?\) As the (.*?):", user, re.MULTILINE)
        team = ", ".join(dict.fromkeys(points)) or "the team"
        return (f"**Demo answer** to \"{question}\".\n\n"
                f"Combining the views of {team}:\n"
                f"- Start by clarifying your goal and constraints.\n"
                f"- Compare the main options and their trade-offs{cite}.\n"
                f"- Choose one practical next step and review the result.\n\n"
                f"_Demo mode: sample reply, no AI model is connected._\n\n"
                f"Confidence: Medium")
    # DIRECT / SINGLE / anything else
    return (f"**Demo answer** to \"{question}\": this is a short placeholder reply{cite}. "
            f"This is a sample reply: no AI model is connected.\n\n"
            f"Confidence: Low")


class DemoChatModel(BaseChatModel):
    """Fake chat model: no API key, no internet. Streams word by word."""

    delay: float = 0.25        # "thinking" time before the first word
    word_delay: float = 0.015  # time between streamed words

    @property
    def _llm_type(self) -> str:
        return "demo"

    @staticmethod
    def _texts(messages: list[BaseMessage]) -> tuple[str, str]:
        system = "\n".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        user = "\n".join(str(m.content) for m in messages if isinstance(m, HumanMessage))
        return system, user

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        time.sleep(self.delay * random.uniform(0.5, 1.5))
        text = _demo_reply(*self._texts(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        time.sleep(self.delay * random.uniform(0.5, 1.5))
        for word in re.split(r"(?<= )", _demo_reply(*self._texts(messages))):
            time.sleep(self.word_delay)
            yield ChatGenerationChunk(message=AIMessageChunk(content=word))


# --------------------------------------------------------------------------
# Config, stats and the client used by all agents.
# --------------------------------------------------------------------------
@dataclass
class LLMConfig:
    provider: str = "demo"
    api_key: str = ""        # kept in memory only; never printed, logged or sent to the browser
    fast_model: str = ""
    smart_model: str = ""

    def __repr__(self) -> str:  # make sure the key never shows up in logs
        return f"LLMConfig(provider={self.provider!r}, fast={self.fast_model!r}, smart={self.smart_model!r})"


def default_models(provider: str) -> tuple[str, str]:
    """FAST/SMART model names: from settings if they belong to this provider."""
    p = PROVIDERS[provider]
    if provider == get_setting("LLM_PROVIDER", "demo"):
        return get_setting("FAST_MODEL") or p.fast_model, get_setting("SMART_MODEL") or p.smart_model
    return p.fast_model, p.smart_model


def load_config(provider: str = "", api_key: str = "", fast_model: str = "",
                smart_model: str = "", use_saved_key: bool = True) -> LLMConfig:
    """Build a config: explicit values win, then secrets/.env, then defaults."""
    provider = provider or get_setting("LLM_PROVIDER", "demo")
    if provider not in PROVIDERS:
        provider = "demo"
    p = PROVIDERS[provider]
    saved_key = get_setting(p.key_name) if (p.key_name and use_saved_key) else ""
    fast, smart = default_models(provider)
    return LLMConfig(provider=provider, api_key=api_key or saved_key,
                     fast_model=fast_model or fast, smart_model=smart_model or smart)


@dataclass
class Stats:
    """Per-question counters shown in the UI and saved by the evaluation."""
    llm_calls: int = 0
    approx_tokens: int = 0
    started: float = field(default_factory=time.time)

    @property
    def seconds(self) -> float:
        return round(time.time() - self.started, 2)


def _to_text(content: Any) -> str:
    """Model replies can be a string or a list of parts; return plain text."""
    if isinstance(content, str):
        return content
    parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content or []]
    return "".join(parts)


def _error_kind(error: Exception) -> str:
    """Classify an exception so we know whether to retry or fall back."""
    text = f"{type(error).__name__} {error}".lower()
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)) or "timeout" in text or "timed out" in text:
        return "timeout"
    if any(w in text for w in ("429", "rate limit", "ratelimit", "resource_exhausted",
                               "resourceexhausted", "quota", "too many requests",
                               "503", "unavailable", "overloaded", "high demand")):
        return "rate_limit"
    if any(w in text for w in ("401", "403", "api key", "api_key", "permission", "unauthorized",
                               "authentication")):
        return "auth"
    return "other"


FRIENDLY = {
    "rate_limit": "The free-tier rate limit or daily quota was reached.",
    "auth": "The API key is missing or invalid.",
    "timeout": "The provider took too long to answer.",
    "other": "The provider returned an error (check the model name).",
}

TokenHandler = Callable[[str], None]

# Model objects are shared by ALL questions, so their HTTP connections stay
# open ("warm"). Creating a fresh client per question cost ~3-5 s per call.
_MODEL_CACHE: dict[tuple, BaseChatModel] = {}


def _shared_model(provider: str, name: str, api_key: str) -> BaseChatModel:
    key = (provider, name, hash(api_key))
    if key not in _MODEL_CACHE:
        p = PROVIDERS[provider]
        _MODEL_CACHE[key] = _load_class(p.chat_class)(
            model=name, api_key=api_key, temperature=0.3,
            timeout=TIMEOUT_SECONDS, max_retries=0, **dict(p.extra))  # we retry ourselves
    return _MODEL_CACHE[key]


# Models that refused a request, and until when they are left alone.
_resting: dict[str, float] = {}
# Models that were slow to start, and until when the others are asked first.
_slow: dict[str, float] = {}
_slow_in_a_row: Counter[str] = Counter()


def _rest(name: str, error: str) -> None:
    """Until the daily limit is reset (Google says how many seconds that takes), or for a minute."""
    wait = re.search(r"retryDelay\W+(\d+)", error) if "PerDay" in error else None
    _resting[name] = time.time() + (int(wait.group(1)) if wait else 60)


def _was_slow(name: str) -> None:
    """The others are asked first for two minutes, then four, then eight, up to an hour. Some
    models are slow all day, and trying them again costs a visitor 2.5 seconds each time."""
    _slow_in_a_row[name] += 1
    _slow[name] = time.time() + min(SLOW_SECONDS * 2 ** (_slow_in_a_row[name] - 1), 3600)


async def warm_up(config: LLMConfig) -> str:
    """Open connections before the first user arrives (one tiny call per model)."""
    client = LLMClient(config)
    if client.demo:
        return "demo"
    for name in PROVIDERS[config.provider].backups:      # prepared, but not asked: that would cost a request
        await asyncio.to_thread(client._model, name)
    slots = ("fast",) if config.fast_model == config.smart_model else ("fast", "smart")
    await asyncio.gather(*(client.ask(slot, "Reply with OK.", "OK?") for slot in slots))
    return client.mode_label


def _continue(messages: list, text: str) -> tuple[list, str]:
    """Ask for the rest of a reply that broke off. Returns the messages and the last
    word, which may be cut in half: the rest starts with it, so nothing gets glued
    together ("University of" + "Helsinki") or split ("sys" + "tem")."""
    word = "" if text[-1].isspace() else text.split()[-1]
    before = text[:len(text) - len(word)]
    ask = CONTINUE.format(f', which begins with "{word}"' if word else "")
    return [*messages, *([AIMessage(content=before)] if before.strip() else []), HumanMessage(content=ask)], word


def user_now(utc_offset: int | None = None) -> datetime:
    """The date and time on the USER's clock, not the server's.

    Cloud servers run on UTC, where it is still yesterday until 5:30 AM in India.
    utc_offset: minutes ahead of UTC, sent by the browser (India: 330).
    None: this computer's own clock (terminal and evaluation).
    """
    zone = None if utc_offset is None else timezone(timedelta(minutes=utc_offset))
    return datetime.now(timezone.utc).astimezone(zone)


COUNTS_DAYS = re.compile(r"\b(?:days?|weeks?|months?|countdown)\b", re.IGNORECASE)


def day_counts(now: datetime) -> str:
    """The days until the first of each coming month. AI models miscount them:
    on 27 December many answers said "4 days left until New Year's Day"."""
    today = now.date()
    firsts = [date(today.year + (today.month + n) // 12, (today.month + n) % 12 + 1, 1) for n in range(12)]
    return ("Days from today, counted with a calendar: "
            + ", ".join(f"{(first - today).days} until 1 {first:%B %Y}" for first in firsts)
            + ". Work out every number of days from these, and do not count yourself.")


class LLMClient:
    """Gives agents `await client.ask(...)` and `await client.stream(...)`."""

    def __init__(self, config: LLMConfig, utc_offset: int | None = None):
        self.config = config
        self.utc_offset = utc_offset
        self.stats = Stats()
        self.warnings: list[str] = []   # details for the server log (never the key)
        self.demo = config.provider == "demo"
        self._models: dict[str, BaseChatModel] = {}
        if not self.demo and not config.api_key:
            self._switch_to_demo("auth")

    # ---- which model ----------------------------------------------------
    def _chosen(self, slot: str) -> str:
        return self.config.fast_model if slot == "fast" else self.config.smart_model

    def _names(self, slot: str) -> list[str]:
        """The models for slot 'fast' or 'smart' that can be asked now, best first: the chosen
        one, then the backups. One that was slow comes last, one that refused is left out."""
        if self.demo:
            return ["demo"]
        now = time.time()
        names = dict.fromkeys((self._chosen(slot), *PROVIDERS[self.config.provider].backups))
        return sorted((n for n in names if _resting.get(n, 0) <= now), key=lambda n: _slow.get(n, 0) > now)

    def _model(self, name: str) -> BaseChatModel:
        """Return (and cache) a chat model."""
        if self.demo:
            return self._models.setdefault("demo", DemoChatModel())
        return _shared_model(self.config.provider, name, self.config.api_key)

    async def _first_to_start(self, names: list[str], work, writer: list[str]) -> None:
        """Run work(name) for the first model. If it has not written a word in time, the second
        one gets the same request too, and whoever starts first writes the reply. Free models
        sometimes take 10 to 20 seconds to start, but hardly ever two of them at once.
        writer: gets the name of the model that started first. Raises the error if none finishes."""
        until = time.time() + TIMEOUT_SECONDS + 5
        running: dict[asyncio.Task, str] = {}

        def start(name: str) -> None:
            task = asyncio.create_task(asyncio.to_thread(work, name))
            task.add_done_callback(lambda t: t.cancelled() or t.exception())   # the slower one may fail unnoticed
            running[task] = name

        start(names[0])
        await asyncio.wait(running, timeout=FIRST_WORD_SECONDS)
        if len(names) > 1 and not writer and not any(task.done() for task in running):
            log.warning("%s has not started after %.1f s, asking %s too", names[0], FIRST_WORD_SECONDS, names[1])
            self.stats.llm_calls += 1
            start(names[1])
        while True:
            done, _ = await asyncio.wait(running, timeout=max(0, until - time.time()), return_when=asyncio.FIRST_COMPLETED)
            if not done:
                for name in running.values():
                    _rest(name, "timeout")
                raise asyncio.TimeoutError
            for task in done:
                name, error = running.pop(task), task.exception()
                if writer[:1] == [name] or not running:      # this one wrote the reply, or nobody is left
                    if error:
                        raise error
                    return

    def embeddings(self):
        """Free provider embeddings, or None (RAG then uses local hashing)."""
        p = PROVIDERS[self.config.provider]
        if self.demo or not p.embed_class:
            return None
        return _load_class(p.embed_class)(model=p.embed_model, google_api_key=self.config.api_key)

    def _switch_to_demo(self, kind: str, detail: str = "") -> None:
        if not self.demo:
            self.demo = True
            if self.config.api_key:  # never leak the key through an error message
                detail = detail.replace(self.config.api_key, "***")
            detail = f" ({detail[:160]})" if detail else ""
            self.warnings.append(f"{FRIENDLY[kind]} Switched to demo mode for this answer.{detail}")

    @property
    def mode_label(self) -> str:
        return "demo" if self.demo else self.config.provider

    # ---- the calls every agent uses ---------------------------------------
    async def ask(self, slot: str, system: str, user: str) -> str:
        """Full reply as one string (no token callback)."""
        return await self.stream(slot, system, user, None)

    async def stream(self, slot: str, system: str, user: str,
                     on_token: TokenHandler | None = None) -> str:
        """Stream the FAST or SMART model; call on_token(text) for each piece.

        If a model is at its limit, overloaded or slow to start, a backup model takes over.
        Without a free backup: retries with backoff, then demo mode. A reply that breaks off
        halfway is continued once, so half an answer is not shown as if it were complete.
        Never raises. Returns the full reply text.
        """
        now = user_now(self.utc_offset)
        system += (f"\n\nFor the user it is now {now:%A, %d %B %Y, %I:%M %p} (UTC{now:%z}). Use this "
                   f"for any question about today's date, the day of the week or the time. "
                   f"Your training data may be out of date: for recent events trust the "
                   f"provided context, or say you are not sure.")
        if COUNTS_DAYS.search(user):
            system += " " + day_counts(now)
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        loop = asyncio.get_running_loop()

        parts: list[str] = []       # kept when the stream breaks off: the user has already seen it
        continued = False

        async def request(names: list[str]) -> str:
            """One reply, or the rest of one, into parts. Returns the reason why it ended."""
            ask, last_word = _continue(messages, "".join(parts)) if parts else (messages, "")
            writer: list[str] = []      # the model that started first; the others stop
            reason = ""

            def work(name: str) -> None:
                try:
                    write(name)
                except Exception as error:
                    if _error_kind(error) != "auth" and not self.demo:
                        _rest(name, str(error))
                    raise

            def write(name: str) -> None:
                nonlocal reason
                start, cut = "", last_word
                for chunk in self._model(name).stream(ask):
                    piece = _to_text(chunk.content)
                    if piece and not writer:
                        writer.append(name)
                        if name != names[0]:
                            _was_slow(names[0])
                        else:
                            _slow_in_a_row.pop(name, None)
                    if writer and writer[0] != name:
                        return
                    reason = (getattr(chunk, "response_metadata", None) or {}).get("finish_reason") or reason
                    if cut:             # the rest starts with a word that is already on the screen
                        start = (start + piece).lstrip()
                        if len(start) < len(cut):
                            continue
                        if start.startswith(cut):
                            piece = start[len(cut):]
                        else:           # not repeated: "perform" + "ing", but "designed by" + "Jørn Utzon"
                            piece = start if start[0].islower() or start[0].isdigit() else " " + start
                        cut = ""
                    if piece:
                        parts.append(piece)
                        if on_token:
                            loop.call_soon_threadsafe(on_token, piece)

            try:
                await self._first_to_start(names, work, writer)
            finally:
                writer.insert(0, "")    # whoever still writes must stop: time is up, or the visitor left
            return str(reason).upper()

        for attempt in range(MAX_RETRIES + 1):
            names = self._names(slot) or [self._chosen(slot)]
            try:
                reason = await request(names)
                if parts and not continued and attempt < MAX_RETRIES and reason not in ("", "STOP"):
                    log.warning("reply cut off (%s), asking for the rest", reason)
                    continued = True
                    continue
                self.stats.llm_calls += 1
                text = "".join(parts)
                self.stats.approx_tokens += (len(system) + len(user) + len(text)) // 4
                return text.strip()
            except Exception as error:  # noqa: BLE001 - classified below
                kind = _error_kind(error)
                if parts and (continued or attempt == MAX_RETRIES):  # it broke off twice: keep what there is
                    self.stats.llm_calls += 1
                    return "".join(parts).strip()
                if parts:
                    log.warning("reply broke off (%s), asking for the rest", type(error).__name__)
                    continued = True
                    await asyncio.sleep(BACKOFF_SECONDS)
                    continue
                if kind != "auth" and attempt < MAX_RETRIES and self._names(slot):
                    log.warning("%s: %s, now using %s", names[0], kind, self._names(slot)[0])
                    continue
                if kind in ("rate_limit", "timeout") and attempt < MAX_RETRIES:
                    await asyncio.sleep(BACKOFF_SECONDS * 2 ** attempt)
                    continue
                self._switch_to_demo(kind, f"{type(error).__name__}: {error}")
        text = _demo_reply(system, user)  # last retry failed: still give the UI something
        if on_token:
            on_token(text)
        return text

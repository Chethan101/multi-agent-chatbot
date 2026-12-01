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
import os
import random
import re
import time
from dataclasses import dataclass, field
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


PROVIDERS: dict[str, Provider] = {
    "google_genai": Provider("GOOGLE_API_KEY", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite",
                             "langchain_google_genai.ChatGoogleGenerativeAI",
                             "langchain_google_genai.GoogleGenerativeAIEmbeddings",
                             "models/gemini-embedding-001",
                             extra=(("thinking_level", "low"),)),   # less "thinking" = faster
    "groq": Provider("GROQ_API_KEY", "llama-3.1-8b-instant", "llama-3.3-70b-versatile",
                     "langchain_groq.ChatGroq"),
    "demo": Provider("", "demo-fast", "demo-smart", ""),
}

TIMEOUT_SECONDS = 45     # max time for one LLM call
MAX_RETRIES = 3          # retries on rate-limit / overload / timeout errors
BACKOFF_SECONDS = 1.5    # first wait; doubles each retry (1.5, 3, 6)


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


async def warm_up(config: LLMConfig) -> str:
    """Open connections before the first user arrives (tiny calls, both slots)."""
    client = LLMClient(config)
    if client.demo:
        return "demo"
    await asyncio.gather(*(client.ask(slot, "Reply with OK.", "OK?") for slot in ("fast", "smart")))
    return client.mode_label


class LLMClient:
    """Gives agents `await client.ask(...)` and `await client.stream(...)`."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.stats = Stats()
        self.warnings: list[str] = []   # details for the server log (never the key)
        self.demo = config.provider == "demo"
        self._models: dict[str, BaseChatModel] = {}
        if not self.demo and not config.api_key:
            self._switch_to_demo("auth")

    # ---- model creation -------------------------------------------------
    def _model(self, slot: str) -> BaseChatModel:
        """Return (and cache) the chat model for slot 'fast' or 'smart'."""
        if self.demo:
            return self._models.setdefault("demo", DemoChatModel())
        name = self.config.fast_model if slot == "fast" else self.config.smart_model
        return _shared_model(self.config.provider, name, self.config.api_key)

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

        Retries rate limits / overloads / timeouts with backoff, then falls back
        to demo mode. Never raises. Returns the full reply text.
        """
        system += (f"\n\nToday's date is {time.strftime('%Y-%m-%d')}. Your training data may be "
                   f"out of date: for recent events trust the provided context, or say you "
                   f"are not sure.")
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        loop = asyncio.get_running_loop()

        for attempt in range(MAX_RETRIES + 1):
            parts: list[str] = []
            stop = {"flag": False}  # tells a timed-out worker thread to stop sending

            def work(model: BaseChatModel) -> str:
                for chunk in model.stream(messages):
                    if stop["flag"]:
                        break
                    piece = _to_text(chunk.content)
                    if piece:
                        parts.append(piece)
                        if on_token:
                            loop.call_soon_threadsafe(on_token, piece)
                return "".join(parts)

            try:
                model = self._model(slot)
                text = await asyncio.wait_for(asyncio.to_thread(work, model), TIMEOUT_SECONDS + 5)
                self.stats.llm_calls += 1
                self.stats.approx_tokens += (len(system) + len(user) + len(text)) // 4
                return text.strip()
            except Exception as error:  # noqa: BLE001 - classified below
                stop["flag"] = True
                if parts:  # some text already streamed to the user: keep it
                    self.stats.llm_calls += 1
                    return "".join(parts).strip()
                kind = _error_kind(error)
                if kind in ("rate_limit", "timeout") and attempt < MAX_RETRIES:
                    await asyncio.sleep(BACKOFF_SECONDS * 2 ** attempt)
                    continue
                self._switch_to_demo(kind, f"{type(error).__name__}: {error}")
        text = _demo_reply(system, user)  # last retry failed: still give the UI something
        if on_token:
            on_token(text)
        return text

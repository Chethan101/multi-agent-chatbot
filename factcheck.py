"""Fact check: compares the facts in an answer with text from the web.

It runs after the answer is on the screen, so nobody waits for it, and it
also works in a plain chat without any uploaded file:

    answer -> single facts -> best passages for each -> small AI model -> verdict

1. The answer is split into single facts. Long sentences often hold three or
   four of them, and a page may confirm one and contradict another. One short
   AI call does this. Advice, greetings and code need no check and no call,
   and neither does today's date: it comes from the visitor's own clock.
2. The passages come from the pages the experts already read, the user's own
   documents, and Wikipedia articles opened for these facts.
3. A small language model (natural language inference) reads a passage and a
   fact together and says: supports it, contradicts it, or neither.
   It runs on this server (ONNX, 8-bit, no GPU) and uses no AI quota.
4. Only if a passage contradicts a fact and none supports it, the big model
   gets one call for a second opinion. Both must agree before a fact is shown
   as "disagrees with a source".

The answer itself is never changed. An earlier version corrected it, and in
tests that also changed right facts. AI answers contain few wrong facts, so
even rare false alarms would do more harm than good.

"Not found" never means "wrong": the right page may just not have been read.

Try it from the terminal:
    python factcheck.py "The Eiffel Tower was completed in 1899."
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from agents import no_op, parse_json
from agents.answer import LOWER
from agents.prompts import REFEREE_SYSTEM, SPLIT_SYSTEM
from tools import wiki_article

MODEL_DIR = Path(__file__).resolve().parent / "models" / "factcheck"
MAX_FACTS = 14             # per answer
MAX_STATEMENTS = 8         # without the AI call: whole sentences, the most checkable ones first
FIRST_LOOK = 1             # passages per fact on every new page
LAST_LOOK = 5              # the best passages of all pages, for facts that are still open
MAX_ARTICLES = 4           # Wikipedia articles opened per answer
MAX_SECONDS = 30           # after this, nothing more is read
MAX_TOKENS = 256           # passage + statement
MEMORY_NEEDED = 250        # MB that must be free on the server to load the model
SUPPORT = 0.90             # how sure the model must be (chosen on test answers, see README)
SUPPORT_NUMBERS = 0.60     # less is enough if the fact has numbers and all of them are in the passage
CONTRADICT = 0.70

log = logging.getLogger("nexus.facts")


# --------------------------------------------------------------------------
# 1. Statements
# --------------------------------------------------------------------------
@dataclass
class Statement:
    raw: str                 # exactly as written in the answer (needed to replace it)
    text: str                # one fact from it, without markdown: shown to the user
    claim: str               # what the model reads; names the topic if the sentence only says "it"
    names: list[str] = field(default_factory=list)


ABBREVIATION = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|vs|etc|approx|No|Inc|Ltd|Co|Corp|Gen|Lt|Col|Rs|"
                          r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$")
SENTENCE_GAP = re.compile(r"(?<=[.!?])(?:\s*\[\d{1,2}(?:\s*,\s*\d{1,2})*\])*[\"”’)*_]*\s+(?=[\"“‘(*_]*[A-Z0-9₹$€£])")


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences, keeping "Dr. Rao" and "J. K. Rowling" together."""
    parts, start = [], 0
    for gap in SENTENCE_GAP.finditer(text):
        piece = text[start:gap.end()].strip()
        before = text[start:gap.start()].rstrip("\"”’)*_ ")
        if ABBREVIATION.search(before):
            continue
        parts.append(piece)
        start = gap.end()
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def plain(text: str) -> str:
    """Remove markdown and [1] citations."""
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", text)
    text = re.sub(r"\s*\[\d{1,2}(?:\s*,\s*\d{1,2})*\]", "", text)
    text = re.sub(r"\*+|`+|(?<!\w)_+|_+(?!\w)", "", text)
    return " ".join(text.split())


NOT_A_NAME = set("""a an the in on at by of to it he she they this that these those as for from with after before
during when while where however according since until its his her their there most many some both each if but and or
yes no not also although though because then thus today currently overall another other all any every one two three
first second third last next recently finally additionally moreover instead under over between among about like unlike
who what which how why note key main total sources source we i you your our my around about approximately nearly almost
january february march april may june july august september october november december monday tuesday wednesday thursday
friday saturday sunday""".split())
NAME = re.compile(r"[A-Z][\w’'&.-]*(?:\s+(?:(?:of|the|a|an|to|for|de|da|van|von)\s+){0,2}[A-Z0-9][\w’'&.-]*)*")


def names_in(text: str) -> list[str]:
    """Runs of capitalised words: people, places, companies, titles."""
    found = []
    for match in NAME.finditer(text):
        words = match.group().split()
        while words and (words[0].lower().strip(",'’") in NOT_A_NAME or words[0][0].isdigit()):
            words.pop(0)
        name = re.sub(r"[’']s$", "", " ".join(words).strip(".,'’- "))
        if len(name) > 1 and name not in found:
            found.append(name)
    return found


def anchored(text: str, names: list[str]) -> bool:
    """A real name, not just the capital letter every sentence starts with."""
    return any(" " in n or n.isupper() or not text.startswith(n) for n in names)


ADVICE = re.compile(r"\b(you|your|yours|yourself|should|recommend\w*|suggest\w*|consider|let's|let me|please|ideally)\b"
                    r"|\bI\b|\?\s*$", re.IGNORECASE)
ABOUT_ITSELF = re.compile(r"out of date|outdated|sources? (?:do|does|did) ?n[o']t|not (?:mentioned|covered|specified|"
                          r"confirmed) (?:in|by)|as of my|my knowledge|search results|could not find|couldn't find", re.IGNORECASE)
STARTS_WITH_VERB = re.compile(r"^(?:start|use|keep|check|make|choose|pick|compare|ask|avoid|try|add|set|write|read|learn|"
                              r"build|practice|practise|review|plan|look|get|go|take|give|focus|spend|save|buy|rent|"
                              r"install|run|open|click|create|remember|think|decide|begin|aim|include|limit)\b", re.IGNORECASE)
DEFINITION = re.compile(r"^(?:An?\s+|The\s+)?[\w()’' -]{3,45}?\s(?:is|are|was|were|means|refers to)\s(?:an?|the|one|when|how)\b", re.IGNORECASE)
NUMBER = re.compile(r"\d|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|hundred|thousand|million|billion"
                    r"|lakh|crore|half|twice|first|second|third|only|largest|smallest|tallest|highest|oldest|longest|fastest)\b", re.IGNORECASE)
LABEL = re.compile(r"^([A-Z][\w ()/&-]{1,40}):\s+(?=\S)")
POINTS_BACK = re.compile(r"^(?:it|he|she|they|this|these|that|those|its|his|her|their|both|the\s+[a-z]+)\b", re.IGNORECASE)


# Today's date, the time and "4 days left" come from the visitor's clock. No web page can confirm them.
MONTHS = "january february march april may june july august september october november december".split()
CLOCK_WORDS = set("""a according am an and approximately are around as at be calendar clock current currently date day exactly
for gmt here hour i in india india's indian is ist it it's its local m month nd now o'clock of on p pm rd right so st standard
th that the this time timezone to today today's tomorrow tomorrow's utc was we week weekday will year yesterday yesterday's
your zone morning afternoon evening night monday tuesday wednesday thursday friday saturday sunday""".split()) | set(MONTHS)
CLOCK = re.compile(r"\b(?:today|tomorrow|yesterday|now|current(?:ly)?|it is|it's|this is|we are|utc[+-]\d{4})\b", re.IGNORECASE)
AN_EVENT = re.compile(r"\b(?:is|was|be|it's) (?:on|at|in)\b", re.IGNORECASE)             # "It is on 26 January."
TIME_NOW = re.compile(r"\b(?:it is|it's|(?:the|current|local) time (?:in (?:[\w.]+ ){1,3}|here |right now |now )?is) "
                      r"(?:(?:currently|now|right now|about|around|approximately|exactly|almost|nearly|just) )*"
                      r"\d{1,2}(?::\d\d(?!:)| ?[ap]\.?m\b)", re.IGNORECASE)
COUNTDOWN = re.compile(r"\b\d+ (?:more )?(?:days?|weeks?|months?|hours?) (?:left|remain|away|to go|(?:from|between) (?:now|today))"
                       r"|\bthere (?:are|is) (?:\w+ ){0,2}\d+ (?:more )?\w+ (?:until|till)\b", re.IGNORECASE)
AS_OF = re.compile(r",?\s*\bas of (?:today|now|[\w ,-]{0,25}?\d{4})\b,?\s*", re.IGNORECASE)


def names_today(text: str) -> bool:
    """Is the date in this text today's? "December 2026" counts as well."""
    words, now = flat(text).split(), datetime.now(timezone.utc)
    days = [now + timedelta(days=d) for d in (-1, 0, 1)]              # where the user is, it may be tomorrow already
    return any(str(d.year) in words and numbers(text) <= {str(d.day), str(d.year)}
               and {w for w in words if w in MONTHS} <= {MONTHS[d.month - 1]} for d in days)


def from_clock(sentence: str) -> bool:
    """Does this sentence say nothing but what the visitor's clock says?"""
    sentence = sentence.replace("’", "'")
    if TIME_NOW.search(sentence) or COUNTDOWN.search(sentence):
        return True
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", sentence.lower())
    return (all(w in CLOCK_WORDS for w in words) and not AN_EVENT.search(sentence)
            and bool(CLOCK.search(sentence) or names_today(sentence)))


def without_today(fact: str) -> str:
    """"As of December 2026, she is the president." The pages are read today as well, and do not say this."""
    short = AS_OF.sub(lambda m: " " if names_today(m.group()) or not numbers(m.group()) else m.group(), fact)
    return re.sub(r"\s+(?=[.,;])", "", " ".join(short.split()))


def sentences_in(answer: str) -> list[str]:
    """All sentences of an answer, without code, tables, headings, quotes and today's date."""
    found = []
    for line in re.sub(r"```.*?(?:```|$)", "", answer, flags=re.DOTALL).splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "|", ">")) and not re.match(r"^\W*confidence\b", line, re.IGNORECASE):
            found += split_sentences(re.sub(r"^(?:[-*+•]|\d+[.)])\s+", "", line))
    return [s for s in found if not from_clock(plain(s))]


def find_statements(answer: str, limit: int = MAX_STATEMENTS) -> list[Statement]:
    """The sentences that can be looked up, found with simple rules. Decides
    whether an answer needs a check at all, and stands in for split_facts()."""
    topic, found = "", []
    for raw in sentences_in(answer):
        sentence = plain(raw)
        label = LABEL.match(sentence)                                 # "Height: 330 metres"
        body = sentence[label.end():] if label else sentence
        names = names_in(body)
        topic = topic or (names[0] if names else "")
        if len(sentence.split()) < 4 or ADVICE.search(sentence) or ABOUT_ITSELF.search(sentence) or STARTS_WITH_VERB.match(body):
            continue
        digit, name = bool(re.search(r"\d", sentence)), anchored(body, names)
        if not (name or NUMBER.search(sentence) or DEFINITION.match(sentence)):
            continue
        claim, about = sentence, names
        if topic and topic not in sentence and (label or not name or POINTS_BACK.match(sentence)):
            claim, about = f"{topic}: {sentence}", [topic, *names]    # "It opened in 1889." -> what did?
        found.append((2 * digit + name, Statement(raw=raw, text=sentence, claim=claim, names=about)))
    best = sorted(range(len(found)), key=lambda i: -found[i][0])[:limit]
    return [found[i][1] for i in sorted(best)]


async def split_facts(client, answer: str) -> list[Statement] | None:
    """One AI call: long sentences become single facts that can be compared one by
    one. None if the reply cannot be read."""
    sentences = sentences_in(answer)
    reply = await client.ask("fast", SPLIT_SYSTEM, "\n".join(f"{n}. {plain(s)}" for n, s in enumerate(sentences, start=1)))
    facts = []
    try:
        for item in parse_json(reply)["facts"][:MAX_FACTS]:
            raw, fact = sentences[int(item["n"]) - 1], plain(str(item["fact"]))
            # a number that is not in the answer was made up or "corrected" while splitting
            if numbers(fact) <= numbers(answer) and len(fact.split()) >= 3 and not from_clock(fact):
                facts.append(Statement(raw=raw, text=fact, claim=without_today(fact), names=names_in(fact)))
    except (ValueError, KeyError, TypeError, IndexError):
        return None
    return facts


# --------------------------------------------------------------------------
# 2. Passages
# --------------------------------------------------------------------------
COMMON = set("""a an the of to in on at by for from with and or but as is are was were be been being it its this that
these those he she they his her their has have had do does did not no than then so such also into over under about
which who whom whose what when where while after before during between more most other some any all can could will
would may might one per""".split())


def flat(text: str) -> str:
    """Lower case, without punctuation: "1,083 ft tall." -> " 1083 ft tall"."""
    return " " + " ".join(re.findall(r"\w+", re.sub(r"(?<=\d),(?=\d)", "", text.lower())))


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+", flat(text)))


def keywords(text: str) -> set[str]:
    """Word beginnings without common words, so 'completed' and 'completion' meet at 'comple'."""
    return {" " + (w + " " if w[0].isdigit() else w[:6]) for w in flat(text).split() if w not in COMMON}


@dataclass
class Passage:
    text: str                # one sentence
    before: str              # the sentence before it
    premise: str             # what the model reads: page title, the sentence before, the sentence
    page: dict               # {"title", "location"}
    words: str               # flat premise, for the search
    own: str                 # the same without the sentence before


class Library:
    """Everything read for one answer, cut into short passages and searchable by words."""

    def __init__(self) -> None:
        self.passages: list[Passage] = []
        self.pages: set[str] = set()

    def add(self, title: str, location: str, text: str, known_as: str = "") -> list[Passage]:
        """Cut a page into passages. Returns only the new ones. known_as: the name this
        page was searched with, so the model sees that both names are the same person."""
        page = {"title": title, "location": location}
        name = re.sub(r" - Wikipedia$", "", title)
        words, others = set(flat(name).split()), set(flat(known_as).split())
        if not others <= words and any(len(w) > 2 for w in words & others):
            name = f"{name} ({known_as})"             # "C. V. Raman (Chandrasekhara Venkata Raman)"
        known = {p.premise for p in self.passages}
        new, before = [], ""
        for paragraph in text.splitlines():
            for sentence in split_sentences(paragraph):
                context = before if len(before) < 300 else ""
                premise = f"{name}: {context} {sentence}" if context else f"{name}: {sentence}"
                if len(sentence.split()) >= 4 and premise not in known:
                    known.add(premise)
                    new.append(Passage(sentence, context, premise, page, flat(premise) + " ", flat(f"{name} {sentence}") + " "))
                before = sentence
        if new:
            self.pages.add(location)
            self.passages += new
        return new


def best_passages(claim: str, passages: list[Passage], k: int = LAST_LOOK) -> list[Passage]:
    """The passages that share the most and the rarest words with the statement (BM25)."""
    wanted = keywords(claim)
    hits = [[w for w in wanted if w in p.words] for p in passages]
    seen_in = Counter(w for h in hits for w in h)
    n = len(passages)
    rarity = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in seen_in.items()}
    average = sum(len(p.own) for p in passages) / n if n else 1
    ranked = sorted(((sum(rarity[w] * (1 if w in p.own else 0.4) for w in h) * 2.2 / (1.6 + 0.6 * len(p.own) / average), -i)
                     for i, (h, p) in enumerate(zip(hits, passages)) if h), reverse=True)
    return [passages[-i] for _, i in ranked[:k]]


# --------------------------------------------------------------------------
# 3. The model
# --------------------------------------------------------------------------
class Judge:
    """Reads (passage, statement) pairs. Returns the chances of: supports, neutral, contradicts."""

    def __init__(self, folder: Path = MODEL_DIR, threads: int = 0) -> None:
        import onnxruntime as ort
        from tokenizers import Padding, Tokenizer, Truncation
        self.tokenizer = Tokenizer.from_file(folder / "tokenizer.json").compile()
        self.shape = {"padding": Padding(pad_id=self.tokenizer.token_to_id("[PAD]")),
                      "truncation": Truncation(MAX_TOKENS, strategy="only_first")}   # shorten the passage, never the statement
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or (1 if os.getenv("RENDER") else min(4, os.cpu_count() or 1))
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")    # do not burn power while waiting
        options.enable_cpu_mem_arena = False          # give memory back after each question
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self.lock = threading.Lock()                  # one question at a time: small server

    def read(self, pairs: list[tuple[str, str]], batch: int = 4) -> np.ndarray:
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        result = np.zeros((len(pairs), 3), dtype="float32")
        with self.lock:
            for start in range(0, len(order), batch):
                part = order[start:start + batch]
                encoded = self.tokenizer.encode_batch([pairs[i] for i in part], **self.shape)
                logits = self.session.run(None, {
                    "input_ids": np.array([e.ids for e in encoded], dtype="int64"),
                    "attention_mask": np.array([e.attention_mask for e in encoded], dtype="int64")})[0]
                exp = np.exp(logits - logits.max(axis=1, keepdims=True))
                result[part] = exp / exp.sum(axis=1, keepdims=True)
        return result


_loading = threading.Lock()


def spare_memory() -> float:
    """MB left in a container with a memory limit (free hosting), endless elsewhere."""
    try:
        limit, used = (int(Path("/sys/fs/cgroup", name).read_text()) for name in ("memory.max", "memory.current"))
        return (limit - used) / 2**20
    except (OSError, ValueError):                     # not a container, or no limit ("max")
        return math.inf


@lru_cache(maxsize=1)
def _load() -> Judge | None:
    if os.getenv("FACT_CHECK", "on").lower() == "off" or not (MODEL_DIR / "model.onnx").exists():
        return None
    if spare_memory() < MEMORY_NEEDED:
        log.warning("fact check off: only %.0f MB of memory left", spare_memory())
        return None
    started = time.time()
    try:
        judge = Judge()
    except Exception as error:  # noqa: BLE001 - a missing package must not stop the chat
        log.warning("fact check off: %s: %s", type(error).__name__, error)
        return None
    log.info("fact-check model ready in %.1f s", time.time() - started)
    return judge


def load_judge() -> Judge | None:
    """The model, loaded on first use. Without it Nexus answers as before, just without this step."""
    with _loading:
        return _load()


# --------------------------------------------------------------------------
# 4. Verdicts, and the second opinion
# --------------------------------------------------------------------------
@dataclass
class Verdict:
    statement: Statement
    result: str = "missing"            # found | missing | conflict
    passage: Passage | None = None
    doubt: float = 0.0                 # how sure the model is that this passage contradicts the fact
    read: set[str] = field(default_factory=set)        # passages the model has read for this fact

    def quote(self) -> str:
        """The model read two sentences: show the one that talks about the fact."""
        if self.passage is None:
            return ""
        wanted = keywords(self.statement.text) - keywords(self.passage.page["title"])
        number = 3 if self.result == "found" else -1   # a match has the same number, a contradiction another one
        return max((self.passage.text, self.passage.before),
                   key=lambda s: sum(number if w.strip().isdigit() else 1 for w in wanted if w in flat(s) + " "))

    def as_dict(self) -> dict:
        quote = self.quote()
        return {"text": self.statement.text, "verdict": self.result,
                "quote": quote if len(quote) <= 280 else quote[:277].rsplit(" ", 1)[0] + "…",
                "source": self.passage.page if self.passage else None}


def same_subject(statement: Statement, passage: Passage) -> bool:
    """A sentence about someone else cannot contradict this one."""
    words = [w for name in statement.names for w in flat(name).split() if len(w) > 2 and w not in COMMON]
    return not words or any(f" {w}" in passage.words for w in words)


def compare(verdicts: list[Verdict], passages: list[Passage], judge: Judge, until: float = math.inf, k: int = FIRST_LOOK) -> None:
    """Let the model read the k best passages for every fact that is not found yet.
    A contradiction is only noted: the next page may still support the fact."""
    waiting = [(v, [p for p in best_passages(v.statement.claim, passages, k) if p.premise not in v.read])
               for v in verdicts if v.result == "missing"]
    for rank in range(k):                             # the best one first: often one is enough
        turn = [(v, hits[rank]) for v, hits in waiting if v.result == "missing" and rank < len(hits)]
        if not turn or time.time() > until:
            break
        for (v, passage), (support, _, conflict) in zip(turn, judge.read([(p.premise, v.statement.claim) for v, p in turn])):
            v.read.add(passage.premise)
            figures = numbers(v.statement.claim)
            if support >= (SUPPORT_NUMBERS if figures else SUPPORT) and figures <= numbers(passage.premise):
                v.result, v.passage = "found", passage
            elif conflict >= CONTRADICT and conflict > v.doubt and same_subject(v.statement, passage):
                v.doubt, v.passage = float(conflict), passage


async def second_opinion(client, verdicts: list[Verdict], library: Library) -> None:
    """One AI call for all contradictions. Only those it confirms are kept."""
    doubts = [v for v in verdicts if v.result == "conflict"]
    pairs, shown = [], []
    for n, v in enumerate(doubts, start=1):
        shown.append([v.passage] + [p for p in best_passages(v.statement.claim, library.passages) if p is not v.passage][:3])
        pairs.append(f"PAIR {n}\nSENTENCE: {v.statement.raw}\nFACT: {v.statement.text}\n"
                     + "".join(f"SOURCE {k}: <data>{p.premise}</data>\n" for k, p in enumerate(shown[-1], start=1)))
    reply = await client.ask("smart", REFEREE_SYSTEM, "\n".join(pairs))
    try:
        opinions = {int(d["n"]): d for d in parse_json(reply)["pairs"]}
    except (ValueError, KeyError, TypeError):
        opinions = {}                                  # unreadable: then nothing is confirmed
    for n, (v, sources) in enumerate(zip(doubts, shown), start=1):
        decision = opinions.get(n, {}).get("decision")
        source = dict(enumerate(sources, start=1)).get(opinions.get(n, {}).get("source"))
        if decision == "wrong":
            v.passage = source or v.passage
        elif decision == "stated" and source and numbers(v.statement.claim) <= numbers(source.premise):
            v.result, v.passage = "found", source      # the evidence that will be shown
        else:
            v.result, v.passage = "missing", None


# --------------------------------------------------------------------------
# The whole check
# --------------------------------------------------------------------------
async def run_check(client, text: str, library: Library, judge: Judge, web: bool = True,
                    statements: list[Statement] | None = None) -> list[Verdict]:
    """Check the facts of an answer. Without a client there is no second opinion."""
    until = time.time() + MAX_SECONDS
    verdicts = [Verdict(s) for s in (statements if statements is not None else find_statements(text))]
    await asyncio.to_thread(compare, verdicts, library.passages, judge, until)

    # Not found yet? Open the Wikipedia articles these facts are about, one by one: first
    # what most of them are about, then the first two names of a fact together.
    tried: set[str] = set()
    while web and len(tried) < MAX_ARTICLES and time.time() < until:
        missing = [v.statement.names for v in verdicts if v.result == "missing" and v.statement.names]
        queries = [q for size in (1, 2) for q, _ in Counter(" ".join(names[:size]) for names in missing).most_common()]
        query = next((q for q in queries if q not in tried), None)
        if query is None:
            break
        tried.add(query)
        article = await asyncio.to_thread(wiki_article, query)
        if article:
            one_name = any(query == names[0] for names in missing)
            new = library.add(article["title"], article["href"], article["body"], known_as=query if one_name else "")
            await asyncio.to_thread(compare, verdicts, new, judge, until)
    await asyncio.to_thread(compare, verdicts, library.passages, judge, until, LAST_LOOK)

    for v in verdicts:
        if v.result == "missing" and v.doubt:          # contradicted, and no page supports it
            v.result = "conflict"
    if client is not None and any(v.result == "conflict" for v in verdicts):
        await second_opinion(client, verdicts, library)
    return verdicts


async def check_answer(client, answer, ctx, emit=no_op) -> None:
    """Called by the server when the answer is complete. Reports with facts_start and facts_done."""
    sentences = find_statements(answer.text)
    if not sentences:                                  # a greeting, advice or code: nothing to look up
        return
    judge = await asyncio.to_thread(load_judge)
    if judge is None:
        return
    started = time.time()
    emit("facts_start")
    statements = await split_facts(client, answer.text)
    if statements is None:
        statements = sentences                         # then whole sentences have to do
    library = Library()
    if ctx.web_task is not None:
        await ctx.web_task                             # quick answers do not wait for the web search
    for source, body in zip(ctx.book.sources, ctx.book.texts):
        library.add(source["title"], source["location"], body)
    if ctx.doc_index is not None:
        for chunk in ctx.doc_index.chunks:
            library.add(chunk["source"], f"chunk {chunk['chunk']}", chunk["text"])
    verdicts = await run_check(client, answer.text, library, judge, ctx.web_enabled, statements)
    results = Counter(v.result for v in verdicts)
    log.info("fact check %.1fs: %s", time.time() - started, dict(results))
    emit("facts_done", items=[v.as_dict() for v in verdicts], passages=len(library.passages), pages=len(library.pages),
         confidence=LOWER.get(answer.confidence, "") if results["conflict"] else "")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    text = " ".join(sys.argv[1:]) or "The Eiffel Tower was completed in 1899. It is 330 metres tall."
    judge = load_judge()
    if judge is None:
        raise SystemExit("The model is missing: see models/convert.py")
    verdicts = asyncio.run(run_check(None, text, Library(), judge))
    print("" if verdicts else "Nothing to look up: no sentence with a name, a number or a definition.")
    for v in verdicts:
        print(f"[{v.result}] {v.statement.text}")
        if v.passage:
            print(f"    {v.passage.page['title']}: {v.quote()}")


if __name__ == "__main__":
    main()

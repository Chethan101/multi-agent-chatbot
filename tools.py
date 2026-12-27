"""Tools the experts can use: web search and document search (RAG).

Web search is free, needs no key and has two steps:

1. Search: Google News headlines (dated, good for recent events), Wikipedia articles,
   and web pages from free search engines (the `ddgs` library), all at the same time.
   Each engine alone is flaky, so they race and the first result counts.
2. read_pages: opens the web pages and picks the parts of all pages that fit the
   question, tables included (see pages.py). A headline alone answers very little.

Tool results are wrapped in <data> tags so agents treat them as information
only (prompt-injection safety). A shared SourceBook gives every source one
global number like [1], so citations stay consistent across all experts.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from functools import lru_cache

from pages import extract, fetch, html_parts, keywords, wiki_parts

MAX_NEWS = 5
MAX_WEB_RESULTS = 4
ENOUGH_PAGES = 2             # web pages that were opened and read; then the experts can start
ARTICLE_CHARS = 3000         # of a Wikipedia article, for the experts
PAGE_CHARS = 1800            # of a web page, for the experts
FACT_CHARS = 20_000          # of every page, for the fact check
MAX_ARTICLE_CHARS = 60_000   # of an article that the fact check opens itself
MAX_WIKI_WAIT = 20           # seconds the fact check waits if Wikipedia asks for a pause
# The first two also answer cloud servers. The others are only asked if those find nothing.
ENGINES = (("yahoo", "startpage"), ("brave", "duckduckgo", "mojeek"))
CLOSED = ("linkedin.com", "facebook.com", "instagram.com", "twitter.com", "x.com", "youtube.com", "reddit.com", "quora.com")
# How many seconds we wait: as soon as there is something to work with, and at most.
SEARCH_SECONDS = 1.8, 3.5
READ_SECONDS = 1.0, 1.8
log = logging.getLogger("nexus.search")

# Words that people write to a chatbot and that no page about the topic contains.
FILLER = set("""a an the this that these those i me my we us our you your he she it its they them their is are was were
be been am do does did has have had can could will would shall should may might must who whom whose what which when where
why how of in on at to for from with by about into as and or but if so than then all any some please tell give show find
search check know want need explain describe say there here just also really exactly kindly now currently today latest
hey hi hello ok okay""".split())


@dataclass
class SourceBook:
    """Collects sources from all tools and numbers them [1], [2], ..."""
    sources: list[dict] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)      # what each source says, for the fact check

    def add(self, title: str, location: str, text: str = "") -> int:
        for i, s in enumerate(self.sources, start=1):  # reuse number if seen
            if (s["title"], s["location"]) == (title, location):
                return i
        self.sources.append({"title": title, "location": location})
        self.texts.append(text)
        return len(self.sources)

    def as_markdown(self) -> str:
        lines = [f"[{i}] {s['title']} - {s['location']}" for i, s in enumerate(self.sources, 1)]
        return "\n".join(f"- {line}" for line in lines)


def search_words(question: str) -> str:
    """The question without filler words. Wikipedia looks for every single word, and no article
    says "whom all the rcb team bought for"."""
    words = [w for w in question.replace("?", " ").split() if w.strip(".,:;!\"'()").lower() not in FILLER]
    return " ".join(words) if len(words) > 1 else question


@lru_cache(maxsize=None)
def _engine(name: str):
    """One client for each engine, for all questions: it keeps its connection, and the first
    one takes a while to build."""
    from ddgs import DDGS
    return DDGS(timeout=4)


def get_ready() -> None:
    """Build the search clients when the server starts, so that the first visitor need not wait."""
    try:
        for name in ENGINES[0]:
            _engine(name)._get_engines("text", name)
    except Exception as error:  # they are then built with the first search
        log.info("search clients not prepared: %s", type(error).__name__)


def _search_one(query: str, engine: str, region: str) -> list[dict]:
    return _engine(engine).text(query, max_results=MAX_WEB_RESULTS, backend=engine,
                                region="in-en" if region == "IN" else "us-en") or []


def _race(query: str, engines: tuple, region: str) -> list[dict]:
    """Ask several free engines at once; the first non-empty answer wins.

    Free engines are individually slow/flaky (bot checks, empty pages), so a
    race is both faster and far more reliable than trying them one by one.
    """
    pool = ThreadPoolExecutor(max_workers=len(engines))
    futures = [pool.submit(_search_one, query, e, region) for e in engines]
    try:
        for future in as_completed(futures, timeout=SEARCH_SECONDS[1]):
            try:
                results = future.result()
            except Exception:
                continue  # this engine failed; wait for the others
            if results:
                return results
    except FuturesTimeout:
        pass  # deadline reached: answer without web results
    finally:
        pool.shutdown(wait=False, cancel_futures=True)  # don't wait for slow engines
    return []


def _web_search(query: str, region: str) -> list[dict]:
    for engines in ENGINES:
        if results := _race(query, engines, region):
            return [{"kind": "web", "title": r.get("title", "web result"), "href": r.get("href", ""), "body": r.get("body", "")}
                    for r in results]
    return []


def _download(url: str, user_agent: str, timeout: float) -> bytes:
    """The answer of a news or Wikipedia address. It comes packed, which saves time."""
    request = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        data = reply.read()
        return gzip.decompress(data) if reply.headers.get("Content-Encoding") == "gzip" else data


def _fetch_news_xml(query: str, region: str) -> bytes:
    return _download("https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": query, "hl": f"en-{region}", "gl": region, "ceid": f"{region}:en"}), "Mozilla/5.0", 1.6)


def _news_search(query: str, region: str) -> list[dict]:
    """Google News RSS: free, no key, fast, and dated - great for recent events."""
    try:
        xml = _fetch_news_xml(query, region)
    except Exception:  # usually answers in <0.5 s; one quick retry on a hiccup
        xml = _fetch_news_xml(query, region)
    root = ET.fromstring(xml)
    results = []
    for item in root.findall("./channel/item")[:MAX_NEWS]:
        title = item.findtext("title", "")
        source = item.findtext("source", "") or "news"
        date = (item.findtext("pubDate", "") or "")[:16]
        results.append({"kind": "news", "title": title, "href": item.findtext("link", ""),
                        "body": f"(only a news headline, {source}, {date})", "text": f"News headline ({source}, {date}): {title}"})
    return results


_wiki_turn = threading.Lock()   # one request at a time: Wikipedia turns bursts away
_wiki_pause = 0.0               # Wikipedia said "too many requests": no more before this time


def _wiki_pages(query: str, timeout: float, **params) -> list[dict]:
    """Wikipedia API: free, no key, fast - great for people, companies, places
    and concepts. The limit is 10 requests a minute, or 200 for apps that name
    a contact (a web address) in WIKI_CONTACT. source: the article as its authors
    write it, with all tables."""
    global _wiki_pause
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "search", "gsrsearch": query, "inprop": "url", **params})
    contact = os.getenv("WIKI_CONTACT", "").strip() or "educational chatbot"
    with _wiki_turn:
        if time.time() < _wiki_pause:
            raise ConnectionError("Wikipedia asked for a pause")
        try:
            data = _download(url, f"NexusDemo/1.0 ({contact})", timeout)
        except urllib.error.HTTPError as error:
            if error.code in (429, 503):
                wait = error.headers.get("Retry-After", "")
                _wiki_pause = time.time() + (int(wait) if wait.isdigit() else 5)
            raise
    pages = sorted(json.loads(data).get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
    found = [{"kind": "wiki", "title": f"{p['title']} - Wikipedia", "href": p.get("fullurl", ""), "body": p.get("extract", ""),
              "source": p.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("*", "")} for p in pages]
    return [p for p in found if p["body"] or p["source"]]


def _wiki_search(query: str) -> list[dict]:
    """The two best matching articles."""
    return _wiki_pages(search_words(query), 2.5, gsrlimit=2, prop="info|revisions", rvprop="content", rvslots="main")


@lru_cache(maxsize=40)
def _wiki_text(query: str) -> dict | None:
    pages = _wiki_pages(query, 5, gsrlimit=1, prop="extracts|info", explaintext=1, exsectionformat="plain")
    return {**pages[0], "body": pages[0]["body"][:MAX_ARTICLE_CHARS]} if pages else None


def wiki_article(query: str) -> dict | None:
    """The text of the best matching article, or None. Used by the fact check.
    Articles are remembered, so follow-up questions need no new request."""
    for last_try in (False, True):
        try:
            return _wiki_text(query)
        except Exception as error:  # blocked, slow or offline: the check goes on without it
            pause = _wiki_pause - time.time()
            log.info("article for %r failed: %s", query[:60], error)
            if last_try or not 0 < pause <= MAX_WIKI_WAIT:
                return None
            log.info("Wikipedia asked for a pause of %.0f s", pause)
            time.sleep(pause + .1)  # the answer is already on the screen, so there is time


def _finished(jobs, started: float, seconds: tuple[float, float], enough) -> Iterator[Future]:
    """The jobs that finish in time: until the second limit, or only until the first one as soon
    as enough() says that there is something to work with."""
    waiting = set(jobs)
    while waiting:
        until = started + seconds[0 if enough() else 1]
        done, waiting = wait(waiting, timeout=max(0, until - time.time()), return_when=FIRST_COMPLETED)
        if not done:
            return
        yield from done


class Search:
    """Step 1: looks for news headlines, Wikipedia articles and web pages at the same time.
    region: "IN" or "US", so that people get the news and results of their own country."""

    def __init__(self, query: str, region: str = "US"):
        self.query = query
        self.started = time.time()
        pool = ThreadPoolExecutor(max_workers=3)
        self.jobs = {pool.submit(_news_search, query, region): "news", pool.submit(_wiki_search, query): "wiki",
                     pool.submit(_web_search, query, region): "web"}
        pool.shutdown(wait=False)

    def results(self) -> list[dict]:
        """What has been found. Waits until there is an article or a web page: headlines alone
        answer very little. Called when somebody needs the results, so a slow place has as
        much time as the Planner takes."""
        found: dict[str, list[dict]] = {}
        for job in _finished(self.jobs, self.started, SEARCH_SECONDS, lambda: found.get("wiki") or found.get("web")):
            if error := job.exception():        # answer with what the others found
                log.info("search %s failed: %s", self.jobs[job], type(error).__name__)
            else:
                found[self.jobs[job]] = job.result()
        news, wiki, web = (found.get(name, []) for name in ("news", "wiki", "web"))
        log.info("search %.1fs: %d news + %d wiki + %d web results", time.time() - self.started, len(news), len(wiki), len(web))
        return news + wiki + web                # dated news, encyclopedia, web pages


def _is_closed(url: str) -> bool:
    """Sites that only show their pages to people who are signed in, or not to programs."""
    host = "." + urllib.parse.urlsplit(url).netloc.lower()
    return any(host.endswith("." + site) for site in CLOSED)


def read_pages(found: list[dict], question: str) -> list[dict]:
    """Step 2: replace the previews by the parts of the pages that fit the question.

    Articles that only share common words with the question are left out: a search for
    "head of the NTT DATA innovation centre" also finds Edward VII.
    """
    started = time.time()
    web = [r for r in found if r["kind"] == "web" and not _is_closed(r["href"])]
    read: list[dict] = []
    turn = threading.Lock()

    def open_page(result: dict) -> None:
        data, charset = fetch(result["href"], READ_SECONDS[1])
        with turn:              # one after the other: the first pages that arrive are enough
            if len(read) >= ENOUGH_PAGES:
                return
            fitting, text = extract(html_parts(data, charset), question, PAGE_CHARS, FACT_CHARS)
            if fitting:
                result.update(body=f"{result['body']}\n{fitting}", text=text)
                read.append(result)

    pool = ThreadPoolExecutor(max_workers=MAX_WEB_RESULTS)
    jobs = [pool.submit(open_page, r) for r in web]
    pool.shutdown(wait=False)
    wanted = keywords(question)
    results = []
    for r in found:
        if r["kind"] == "wiki":
            if not wanted & keywords(r["title"].removesuffix(" - Wikipedia")):
                continue
            fitting, text = extract(wiki_parts(r["source"]), question, ARTICLE_CHARS, FACT_CHARS, lead=2)
            r = {**r, "body": fitting, "text": text}
        results.append(r)
    for _ in _finished(jobs, started, READ_SECONDS, lambda: read):
        if len(read) >= ENOUGH_PAGES:
            break
    log.info("read %.1fs: %d of %d web pages", time.time() - started, len(read), len(web))
    return [dict(r) for r in results]       # copies: a page that arrives late must not change them


def as_data(results: list[dict], book: SourceBook) -> str:
    """Number the pages as sources and wrap what they say in <data> blocks for the experts."""
    blocks = []
    for r in results:
        n = book.add(r["title"], r["href"], r.get("text") or r["body"])
        blocks.append(f'<data source="[{n}]">{r["title"]}\n{r["body"]}</data>')
    return "\n".join(blocks) or "(the web search found nothing)"


def web_search(query: str, book: SourceBook, region: str = "US") -> str:
    """Both steps at once. Returns <data> blocks numbered through the shared SourceBook."""
    return as_data(read_pages(Search(query, region).results(), query), book)


def doc_search(query: str, index, book: SourceBook) -> str:
    """Search the uploaded documents (index from rag.py). Returns <data> text."""
    if index is None:
        return "(no documents uploaded)"
    try:
        chunks = index.search(query)
    except Exception as error:  # e.g. embedding quota hit while searching
        return f"(document search unavailable: {type(error).__name__})"
    blocks = []
    for chunk in chunks:
        n = book.add(chunk["source"], f"chunk {chunk['chunk']}", chunk["text"])
        blocks.append(f'<data source="[{n}]">{chunk["text"]}</data>')
    return "\n".join(blocks) or "(nothing relevant in the documents)"

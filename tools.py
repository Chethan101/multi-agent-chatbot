"""Tools the experts can use: web search and document search (RAG).

Web search is free and needs no key: the `ddgs` library queries DuckDuckGo,
Brave, Yahoo, Bing and Mojeek. We RACE them in parallel and keep the first
non-empty result, with a hard deadline, because each one alone is flaky.
At the same time we read Google News RSS headlines (free, no key, dated),
which is fast and reliable for recent events, and Wikipedia (people,
companies, places, concepts), which also works from cloud servers.

Tool results are wrapped in <data> tags so agents treat them as information
only (prompt-injection safety). A shared SourceBook gives every source one
global number like [1], so citations stay consistent across all experts.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field

MAX_WEB_RESULTS = 3
MAX_SNIPPET_CHARS = 600
SEARCH_BACKENDS = ("duckduckgo", "brave", "yahoo", "startpage", "mojeek")  # raced in parallel
log = logging.getLogger("nexus.search")
SEARCH_DEADLINE = 3.5   # seconds; after this we answer with whatever arrived
SOFT_DEADLINE = 2.0     # if news headlines already arrived, stop waiting for web pages here


@dataclass
class SourceBook:
    """Collects sources from all tools and numbers them [1], [2], ..."""
    sources: list[dict] = field(default_factory=list)

    def add(self, title: str, location: str) -> int:
        for i, s in enumerate(self.sources, start=1):  # reuse number if seen
            if (s["title"], s["location"]) == (title, location):
                return i
        self.sources.append({"title": title, "location": location})
        return len(self.sources)

    def as_markdown(self) -> str:
        lines = [f"[{i}] {s['title']} - {s['location']}" for i, s in enumerate(self.sources, 1)]
        return "\n".join(f"- {line}" for line in lines)


def _search_one(query: str, backend: str) -> list[dict]:
    from ddgs import DDGS
    return DDGS(timeout=4).text(query, max_results=MAX_WEB_RESULTS, backend=backend) or []


def _race_search(query: str) -> list[dict]:
    """Ask several free engines at once; the first non-empty answer wins.

    Free engines are individually slow/flaky (bot checks, empty pages), so a
    race is both faster and far more reliable than trying them one by one.
    """
    pool = ThreadPoolExecutor(max_workers=len(SEARCH_BACKENDS))
    futures = [pool.submit(_search_one, query, b) for b in SEARCH_BACKENDS]
    try:
        for future in as_completed(futures, timeout=SEARCH_DEADLINE):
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


def _fetch_news_xml(query: str) -> bytes:
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(request, timeout=1.6).read()


def _news_search(query: str) -> list[dict]:
    """Google News RSS: free, no key, fast, and dated - great for recent events."""
    try:
        xml = _fetch_news_xml(query)
    except Exception:  # usually answers in <0.5 s; one quick retry on a hiccup
        xml = _fetch_news_xml(query)
    root = ET.fromstring(xml)
    results = []
    for item in root.findall("./channel/item")[:MAX_WEB_RESULTS]:
        title = item.findtext("title", "")
        source = item.findtext("source", "") or "news"
        date = (item.findtext("pubDate", "") or "")[:16]
        results.append({"title": title, "href": item.findtext("link", ""),
                        "body": f"News headline ({source}, {date}): {title}"})
    return results


def _wiki_search(query: str) -> list[dict]:
    """Wikipedia API: free, no key, fast, rarely blocks servers - great for
    people, companies, places and concepts. Returns article intros."""
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "search", "gsrsearch": query,
        "gsrlimit": 2, "prop": "extracts|info", "inprop": "url",
        "exintro": 1, "explaintext": 1, "exsentences": 6})
    request = urllib.request.Request(url, headers={"User-Agent": "NexusDemo/1.0 (educational chatbot)"})
    data = json.load(urllib.request.urlopen(request, timeout=2.5))
    pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
    return [{"title": f"{p['title']} - Wikipedia", "href": p.get("fullurl", ""),
             "body": p.get("extract", "")} for p in pages if p.get("extract")]


def web_search(query: str, book: SourceBook) -> str:
    """Free web search (no key): news headlines + Wikipedia + engine race, in parallel.

    Returns <data> blocks numbered through the shared SourceBook, or a note.
    """
    started = time.time()
    pool = ThreadPoolExecutor(max_workers=3)
    jobs = {"news": pool.submit(_news_search, query), "wiki": pool.submit(_wiki_search, query),
            "web": pool.submit(_race_search, query)}
    found: dict[str, list[dict]] = {}
    for name in ("news", "wiki", "web"):  # the fast ones first; then a short wait for the race
        deadline = SOFT_DEADLINE if (found.get("news") or found.get("wiki")) else SEARCH_DEADLINE + 0.3
        try:
            found[name] = jobs[name].result(timeout=max(0.05, deadline - (time.time() - started)))
        except Exception as error:  # failed or too slow: answer with what we have
            log.info("search %s failed: %s", name, type(error).__name__)
            found[name] = []
    pool.shutdown(wait=False, cancel_futures=True)

    results = found["news"] + found["wiki"] + found["web"]  # dated news, encyclopedia, web pages
    log.info("search %.1fs: %d news + %d wiki + %d web results", time.time() - started,
             len(found["news"]), len(found["wiki"]), len(found["web"]))
    if not results:
        return f"(web search found nothing within {time.time() - started:.0f}s)"
    blocks = []
    for r in results[: 3 * MAX_WEB_RESULTS]:
        n = book.add(r.get("title", "web result"), r.get("href", ""))
        body = r.get("body", "")[:MAX_SNIPPET_CHARS]
        blocks.append(f'<data source="[{n}]">{r.get("title", "")}: {body}</data>')
    return "\n".join(blocks)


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
        n = book.add(chunk["source"], f"chunk {chunk['chunk']}")
        blocks.append(f'<data source="[{n}]">{chunk["text"]}</data>')
    return "\n".join(blocks) or "(nothing relevant in the documents)"

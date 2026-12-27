"""Reads pages: keeps the text and the tables, drops menus and markup, and finds the
parts that fit a question.

Search results alone are not enough. A headline says that a team bought five
players; their names and prices are in a table further down the page.

Two kinds of pages are read:
- Wikipedia articles, from their source text. It comes with the search itself, so it
  needs no second request, and it is much smaller than the finished page.
- Web pages that a search engine found.

Everything here has to be light: the free server has about a tenth of a processor.
"""

from __future__ import annotations

import html
import ipaddress
import json
import math
import re
import socket
import urllib.parse
import urllib.request
import zlib
from collections import Counter
from dataclasses import dataclass
from itertools import groupby, zip_longest

import lxml.etree
import lxml.html

MAX_BYTES = 1_000_000     # of one web page
MAX_PART_CHARS = 500      # longer paragraphs are cut at the end of a sentence
WEAK_PART = 0.45          # parts that score less than this share of the best one are left out
OVERVIEW = "Overview"     # stands above the lines of an info box
EMPTY_CELL = {"", "-", "–", "—", "n/a", "tba"}
ROW_NUMBER = {"no", "no.", "#", "s.no", "s. no.", "sl no", "sl. no.", "ref", "ref.", "refs"}

# --------------------------------------------------------------------------
# Finding the right part (also used by the fact check)
# --------------------------------------------------------------------------
COMMON = set("""a an the of to in on at by for from with and or but as is are was were be been being it its this that
these those he she they his her their has have had do does did not no than then so such also into over under about
which who whom whose what when where while after before during between more most other some any all can could will
would may might one per""".split())


def flat(text: str) -> str:
    """Lower case, without punctuation: "1,083 ft tall." -> " 1083 ft tall"."""
    return " " + " ".join(re.findall(r"\w+", re.sub(r"(?<=\d),(?=\d)", "", text.lower())))


def keywords(text: str) -> set[str]:
    """Word beginnings without common words, so 'completed' and 'completion' meet at 'comple'."""
    return {" " + (w + " " if w[0].isdigit() else w[:6]) for w in flat(text).split() if w not in COMMON}


def rank(query: str, texts: list[tuple[str, str]]) -> list[tuple[float, int]]:
    """(score, number) of the texts that share the most and the rarest words with the query,
    best first (BM25). Each text comes twice and flat: on its own, and together with what
    stands around it, which counts less."""
    wanted = keywords(query)
    hits = [[w for w in wanted if w in full] for _, full in texts]
    seen_in = Counter(w for h in hits for w in h)
    n = len(texts)
    rarity = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in seen_in.items()}
    average = sum(len(own) for own, _ in texts) / n if n else 1
    ranked = sorted(((sum(rarity[w] * (1 if w in own else 0.4) for w in h) * 2.2 / (1.6 + 0.6 * len(own) / average), -i)
                     for i, (h, (own, _)) in enumerate(zip(hits, texts)) if h), reverse=True)
    return [(score, -i) for score, i in ranked]


@dataclass
class Part:
    text: str          # a paragraph, a list item, a table row or a line of an info box
    above: str = ""    # the headings above it, and the name of its table
    table: str = ""    # the name of its table: it says as much about a row as the row itself
    columns: str = ""  # the names of the columns

    @property
    def place(self) -> str:
        return " – ".join(x for x in (self.above, self.columns) if x)

    def line(self) -> str:
        """For the fact check. Its small model cannot count cells, so each row names them:
        "| Sold players – Set 1 – Player: Tom Curran; Price: ₹2 crore"."""
        if self.above == OVERVIEW:
            return f"| {self.text}"
        cells, names = self.text.split(" | "), self.columns.split(" | ")
        if len(cells) == 1:
            return self.text
        if len(cells) == len(names):
            row = "; ".join(f"{n}: {c}" for n, c in zip(names, cells) if n and c.lower() not in EMPTY_CELL and n.lower() not in ROW_NUMBER)
        else:
            row = ": ".join(cells) if len(cells) == 2 else ", ".join(cells)
        return "| " + " – ".join(x for x in (self.above, row) if x)


def choose(parts: list[Part], query: str, limit: int, lead: int = 0) -> tuple[set[int], list[int]]:
    """The numbers of the parts that fit the question best, and of all parts that share a word
    with it, best first. The info box and the first few parts (lead) are always chosen: in an
    encyclopedia they hold the main facts."""
    chosen: set[int] = set()
    room = limit

    def take(numbers: list[int], share: float = 1.0) -> bool:
        """Add these parts as long as there is room, or until they have used up their share."""
        nonlocal room
        until = room - limit * share
        for i in numbers:
            new_place = all(places[c] != places[i] for c in chosen)
            needed = len(parts[i].text) + (len(places[i]) if new_place else 0)
            if i in chosen:
                continue
            if needed > room or room <= until:
                return False
            chosen.add(i)
            room -= needed
        return True

    places = [p.place for p in parts]
    take([i for i, p in enumerate(parts) if p.above == OVERVIEW], 0.25)
    take([i for i, p in enumerate(parts) if p.above != OVERVIEW][:lead], 0.25)

    # Rows that only fit because of the name of their table belong together: all or none.
    wanted = keywords(query)
    words = {name: flat(name) for name in {*places, *(p.table for p in parts)}}     # many rows share them
    texts = [flat(p.text) + " " for p in parts]
    ranked = rank(query, [(words[p.table] + text, words[place] + text) for p, place, text in zip(parts, places, texts)])
    groups: dict[object, list[int]] = {}
    scores: dict[object, float] = {}
    for score, i in ranked:
        key = places[i] if parts[i].table and not any(w in texts[i] for w in wanted) else i
        groups.setdefault(key, []).append(i)
        scores.setdefault(key, score)
    for key, score in scores.items():
        if score < ranked[0][0] * WEAK_PART or not take(sorted(groups[key])):
            break
    return chosen, [i for _, i in ranked]


def extract(parts: list[Part], query: str, limit: int, limit_facts: int = 0, lead: int = 0) -> tuple[str, str]:
    """What the experts read of a page: the parts that fit the question, with what stands above
    them. And what the fact check gets: the same, and as much of the rest as there is room for."""
    chosen, fitting = choose(parts, query, limit, lead)
    shown = []
    for place, group in groupby((parts[i] for i in sorted(chosen)), key=lambda p: p.place):
        rows = list(group)
        if rows[0].columns and len(rows) < 3:         # safer to read than the 9th cell of one row
            shown += [p.line().removeprefix("| ") for p in rows]
        else:
            shown += [f"({place})" if place else "", *(p.text for p in rows)]
    lines = [p.line() for p in parts]
    room = limit_facts - sum(len(lines[i]) for i in chosen)
    for i in (*fitting, *range(len(parts))):
        if i not in chosen and len(lines[i]) <= room:
            chosen.add(i)
            room -= len(lines[i])
    return "\n".join(shown).strip(), "\n".join(lines[i] for i in sorted(chosen))


def share_of(query: str, text: str) -> float:
    """How many of the words in the query are in the text, from 0 to 1."""
    wanted, found = keywords(query), flat(text) + " "
    return sum(w in found for w in wanted) / len(wanted) if wanted else 0.0


def _chunks(text: str) -> list[str]:
    """Long paragraphs in pieces, cut between sentences."""
    chunks = [""]
    for sentence in re.split(r"(?<=[.!?])\s+(?=[\"“(]?[A-Z0-9])", text) if len(text) > MAX_PART_CHARS else [text]:
        if chunks[-1] and len(chunks[-1]) + len(sentence) > MAX_PART_CHARS:
            chunks.append("")
        chunks[-1] = f"{chunks[-1]} {sentence}".strip()
    return chunks


class Table:
    """Puts cells where they belong. They can reach over several columns or rows: a "Bought"
    above "Overseas" and "Total" gives the columns "Bought Overseas" and "Bought Total"."""

    def __init__(self, title: str = "") -> None:
        self.title = title
        self.section = ""                                # a line across the table: a title for the rows below
        self.names: list[str] = []                       # of the columns
        self.in_head = True
        self.hanging: dict[int, tuple[str, int]] = {}    # cells that reach down into the next rows

    def _fill(self, cells: list[tuple[str, int, int]], head: bool) -> list[str]:
        row: list[str] = []
        waiting = list(reversed(cells))
        while waiting or len(row) in self.hanging:
            if len(row) in self.hanging:
                text, rows = self.hanging.pop(len(row))
                wide = 1
            else:
                text, wide, rows = waiting.pop()
            for n in range(wide):
                if rows > 1:
                    self.hanging[len(row)] = (text, rows - 1)
                row.append(text if head or n == 0 else "")
        return row

    def add(self, cells: list[tuple[str, int, int]], head: bool, heading: str) -> Part | None:
        """cells: (text, columns, rows). Returns the row, or None if it is a part of the head."""
        row = self._fill(cells, head)
        filled = [text for text in row if text]
        if len(filled) < 2 or head and len(cells) == 1 and len(row) > 1:
            self.section = filled[0] if filled else self.section
        elif not head:
            self.in_head = False
            table = " – ".join(x for x in (self.title, self.section) if x)
            return Part(" | ".join(row)[:600], " – ".join(x for x in (heading, table) if x), table, " | ".join(self.names))
        elif self.in_head:
            self.names = [a if a == b or not b else f"{a} {b}".strip() for a, b in zip_longest(self.names, row, fillvalue="")]
        else:
            self.names, self.in_head = row, True
        return None


def _span(value: str | None) -> int:
    """How many columns or rows a cell takes."""
    return min(int(value), 60) if value and value.isdigit() and value != "0" else 1


# --------------------------------------------------------------------------
# Wikipedia: from the source text of an article
# --------------------------------------------------------------------------
NOT_TEXT = re.compile(r"<!--.*?-->|<ref\b[^>]*/>|<(ref|gallery|math|timeline|score|syntaxhighlight)\b.*?</\1>", re.DOTALL | re.IGNORECASE)
TEMPLATE = re.compile(r"\{\{([^{}]*)\}\}")
SILENT = re.compile(r"(?:cit[ea]|ref|efn|sfn|harv|note|use |short desc|pp-|main\b|see also|further|about\b|redirect|for\b|other uses|"
                    r"authority|default|clear|anchor|webarchive|dead|table align|good art|featured|coord|portal|commons|sister|"
                    r"wikt|subscription|better source|update|when\b|who\b|by whom|toc|navbox|image|css|multiple image|lang-|ipa)", re.IGNORECASE)
MONEY = {"c": "crore", "l": "lakh", "m": "million", "b": "billion"}
LINK = re.compile(r"\[\[(?!(?:File|Image|Category):)(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", re.IGNORECASE)
PICTURE = re.compile(r"\[\[(?:File|Image|Category):[^\[\]]*\]\]", re.IGNORECASE)
OUTSIDE_LINK = re.compile(r"\[(?:https?:)?//\S+\s*([^\]]*)\]")
SPAN = re.compile(r"\b(col|row)span\s*=\s*[\"']?\s*(\d+)", re.IGNORECASE)
CELL_STYLE = re.compile(r"^\s*(?:[\w-]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s|\"']+)\s*)+\|")
BOX_LOOKS = re.compile(r"image|logo|caption|alt\b|map|width|size|colou?r|style|module|url|align|float|border|lang\b|flag|insignia")
HEADING = re.compile(r"(={2,6})\s*(.+?)\s*\1$")
END_MATTER = {"references", "external links", "see also", "notes", "further reading", "bibliography", "citations", "sources"}


def _template(match: re.Match) -> str:
    """{{sortname|Tom|Curran}} -> Tom Curran. References are dropped, info boxes keep their lines."""
    name, _, rest = match[1].partition("|")
    name = name.strip().lower()
    if SILENT.match(name):
        return ""
    if "\n" in rest:
        return "\n|" + rest
    values = [v.strip() for v in rest.split("|") if not re.match(r"\s*[\w ]+=", v)]
    if name.startswith("inr"):                               # {{INRConvert|2|c}} -> ₹2 crore
        return f"₹{' '.join(MONEY.get(v, v) for v in values[:2])}"
    if name in ("convert", "cvt", "val", "sortname"):        # {{convert|828|m|ft|0}}
        return " ".join(values[:2])
    if name in ("nbsp", "snd", "spaced ndash", "ndash", "en dash", "em dash", "·"):
        return " "
    if name in ("abbr", "tooltip"):
        return values[0] if values else ""
    joint = "-" if "date" in name or name == "as of" else ", " if name == "ubl" or "list" in name else " "
    return joint.join(v for v in values if v) or ("" if rest or len(name) > 12 else name)     # long names: whole tables


def _clean(source: str) -> str:
    text = NOT_TEXT.sub("", source)
    for _ in range(6):                                       # templates inside templates: from the inside out
        text, found = TEMPLATE.subn(_template, text)
        if not found:
            break
    text = OUTSIDE_LINK.sub(r"\1", PICTURE.sub("", LINK.sub(r"\1", text)))
    text = re.sub(r"<br\s*/?>", ", ", re.sub(r"'{2,}", "", text), flags=re.IGNORECASE)
    return html.unescape(re.sub(r"</?[a-zA-Z][^<>]*>", "", text)).replace("\xa0", " ")


def _cell(source: str) -> tuple[str, int, int]:
    """'colspan="3" | Bought' -> ("Bought", 3, 1)"""
    style = CELL_STYLE.match(source)
    spans = dict(SPAN.findall(style[0].lower())) if style else {}
    return source[style.end() if style else 0:].strip(), _span(spans.get("col")), _span(spans.get("row"))


def wiki_parts(source: str) -> list[Part]:
    """The paragraphs, list items, table rows and info box lines of an article."""
    parts: list[Part] = []
    top = heading = ""
    table: Table | None = None       # the one we are in
    cells: list[tuple[str, int, int]] = []
    names_only = True                # the row has only column names so far

    def end_row() -> None:
        nonlocal cells, names_only
        if cells and (part := table.add(cells, names_only, heading)):
            parts.append(part)
        cells, names_only = [], True

    for line in _clean(source).splitlines():
        line = line.strip()
        if not line:
            continue
        if match := HEADING.match(line):
            if len(match[1]) == 2:
                top = match[2]
            heading = top if len(match[1]) == 2 else f"{top}, {match[2]}"
            table = None
        elif top.lower() in END_MATTER:
            continue
        elif line.startswith("{|"):
            table, cells, names_only = Table(), [], True
        elif table and line.startswith("|}"):
            end_row()
            table = None
        elif table and line.startswith("|+"):
            table.title = _cell(line[2:])[0]
        elif table and line.startswith("|-"):
            end_row()
        elif table and line[0] in "|!":
            names_only = names_only and line[0] == "!"
            cells += [_cell(cell) for cell in re.split(r"\|\||!!", line[1:])]
        elif table:
            if cells:
                text, *spans = cells[-1]
                cells[-1] = (f"{text} {line}".strip(), *spans)
        elif line[0] == "|":                                 # "| height = 828 m" in an info box
            name, _, value = line[1:].partition("=")
            if value.strip() and not BOX_LOOKS.search(name):
                parts.append(Part(f"{name.strip().replace('_', ' ')}: {value.strip('* ')}"[:300], heading or OVERVIEW))
        elif line[0] in "*#:;":
            text = line.lstrip("*#:; ")
            if parts and parts[-1].above == OVERVIEW:        # a list inside the info box
                parts[-1].text = f"{parts[-1].text}, {text}"[:300]
            elif len(line) > 12:
                parts.append(Part(text, heading))
        elif line[0] not in "{}[" and len(line) > 30:
            parts += [Part(chunk, heading) for chunk in _chunks(line)]
    return parts


# --------------------------------------------------------------------------
# Web pages
# --------------------------------------------------------------------------
JUNK = ("script", "style", "noscript", "svg", "form", "nav", "header", "footer", "aside", "iframe", "button", "template", "select")
FULL_TEXT = re.compile(rb'"articleBody"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _text(element) -> str:
    return " ".join(element.text_content().split())


def html_parts(data: bytes, charset: str | None = None) -> list[Part]:
    """The paragraphs, list items and table rows of a web page."""
    root = lxml.html.fromstring(data, parser=lxml.html.HTMLParser(encoding=charset))
    lxml.etree.strip_elements(root, *JUNK, with_tail=False)
    boxes = [(sum(len(p.text_content()) for p in box.iter("p")), i, box) for i, box in enumerate([*root.iter("article"), *root.iter("main")][:6])]
    if boxes and max(boxes)[0] > 400:
        root = max(boxes)[2]

    parts: list[Part] = []
    heading = ""
    element, table = None, Table()
    for el in root.iter("h1", "h2", "h3", "h4", "p", "li", "tr", "dd", "blockquote"):
        if el.tag[0] == "h":
            heading = _text(el)[:150]
        elif el.tag == "tr":
            if el.find(".//tr") is not None:                 # a table around other tables: only for the layout
                continue
            around = next(el.iterancestors("table"), None)
            if around is not element:
                caption = around.find("caption") if around is not None else None
                element, table = around, Table(_text(caption) if caption is not None else "")
            fields = [c for c in el if c.tag in ("td", "th")]
            cells = [(_text(c), _span(c.get("colspan")), _span(c.get("rowspan"))) for c in fields]
            if cells and (part := table.add(cells, all(c.tag == "th" for c in fields), heading)):
                parts.append(part)
        elif next(el.iterancestors("tr", "li", "dd", "blockquote"), None) is None:
            text = _text(el)
            words = len(text.split())
            linked = sum(len(_text(a)) for a in el.iter("a")) if words < 30 else 0
            if words >= 5 and linked <= 0.7 * len(text):       # not a menu or a list of other articles
                parts += [Part(chunk, heading) for chunk in _chunks(text)]

    # Pages that are put together in the browser often have the article as data as well.
    full = FULL_TEXT.search(data)
    if full and len(full[1]) > 2 * sum(len(p.text) for p in parts):
        body = html.unescape(json.loads(b'"' + full[1].replace(b"\t", b" ") + b'"', strict=False))
        parts = [Part(chunk) for line in body.splitlines() if len(line.split()) >= 5 for chunk in _chunks(" ".join(line.split()))]
    return parts


def _must_be_public(url: str) -> None:
    """Search results come from strangers. None of them may lead into the server's own network."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("not a web address")
    for *_, address in socket.getaddrinfo(parts.hostname, parts.port or 443, proto=socket.IPPROTO_TCP):
        if not ipaddress.ip_address(address[0]).is_global:
            raise ValueError("not a public address")


class _PublicOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _must_be_public(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_PublicOnly)


def fetch(url: str, seconds: float) -> tuple[bytes, str | None]:
    """Download a web page: its content and character set. Raises an error if that fails."""
    _must_be_public(url)
    request = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (compatible; NexusDemo/1.0)", "Accept": "text/html", "Accept-Language": "en",
        "Accept-Encoding": "gzip"})
    with _opener.open(request, timeout=seconds) as reply:
        if "html" not in reply.headers.get("Content-Type", "html"):
            raise ValueError("not a web page")
        data = reply.read(MAX_BYTES)
        if reply.headers.get("Content-Encoding") == "gzip":
            data = zlib.decompressobj(31).decompress(data, MAX_BYTES)
        return data, reply.headers.get_content_charset()

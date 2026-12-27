"""Tests for the web search and for the way of a question. No internet and no AI is needed.

Run:  python -m unittest discover tests
"""

import asyncio
import json
import re
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools  # noqa: E402
from agents import executor  # noqa: E402
from agents.executor import ToolContext  # noqa: E402
from agents.pipeline import run_multi_agent  # noqa: E402
from llm import Stats  # noqa: E402

NEWS = {"kind": "news", "title": "Reds bought five players", "href": "https://news.example/1", "body": "(only a news headline)"}
WIKI = {"kind": "wiki", "title": "2030 auction - Wikipedia", "href": "https://wiki.example/auction", "body": "",
        "source": "Tom Curran was bought by the Bangalore Reds at the 2030 auction for 2 crore."}


def web(n):
    return {"kind": "web", "title": f"Auction page {n}", "href": f"https://site{n}.example/", "body": f"Preview {n}"}


def after(seconds, result):
    """A search that takes a while. result: what it finds, or the error it ends with."""
    def search(*_):
        time.sleep(seconds)
        if isinstance(result, Exception):
            raise result
        return result
    return search


class Searching(unittest.TestCase):
    def search(self, news, wiki, web, seconds=(0.1, 0.6)):
        with patch.multiple(tools, _news_search=news, _wiki_search=wiki, _web_search=web, SEARCH_SECONDS=seconds):
            started = time.time()
            return [r["title"] for r in tools.Search("auction").results()], time.time() - started

    def test_headlines_alone_are_not_enough(self):
        found, _ = self.search(after(0, [NEWS]), after(0.3, [WIKI]), after(0, OSError("refused")))
        self.assertEqual(found, [NEWS["title"], WIKI["title"]])

    def test_a_slow_place_is_not_waited_for_if_there_is_something_to_read(self):
        found, seconds = self.search(after(0, [NEWS]), after(0, [WIKI]), after(0.6, [web(1)]))
        self.assertEqual(found, [NEWS["title"], WIKI["title"]])
        self.assertLess(seconds, 0.4)

    def test_nothing_is_found_and_nothing_breaks(self):
        found, seconds = self.search(after(0, OSError("offline")), after(0, []), after(2, []), seconds=(0.1, 0.2))
        self.assertEqual(found, [])
        self.assertLess(seconds, 0.6)


class Reading(unittest.TestCase):
    PAGE = b"<html><body><p>Tom Curran was bought by the Bangalore Reds for two crore at the auction.</p></body></html>"

    def read(self, found, fetch, question="Whom did the Reds buy at the auction"):
        self.opened = []

        def opening(url, seconds):
            self.opened.append(url)
            return fetch(url), None
        with patch.object(tools, "fetch", opening), patch.object(tools, "READ_SECONDS", (0.2, 0.5)):
            return tools.read_pages(found, question)

    def test_pages_and_articles_are_read(self):
        results = self.read([NEWS, WIKI, web(1)], lambda url: self.PAGE)
        self.assertIn("Tom Curran was bought by the Bangalore Reds at the 2030 auction", results[1]["body"])
        self.assertTrue(results[2]["body"].startswith("Preview 1\nTom Curran was bought by the Bangalore Reds"))

    def test_a_page_that_refuses_keeps_its_preview(self):
        def fetch(url):
            if "site1" in url:
                raise OSError("403")
            return self.PAGE
        results = self.read([web(1), web(2)], fetch)
        self.assertEqual(results[0]["body"], "Preview 1")
        self.assertIn("Tom Curran", results[1]["body"])

    def test_two_pages_are_enough(self):
        results = self.read([web(n) for n in range(4)], lambda url: self.PAGE)
        self.assertEqual(sum("Tom Curran" in r["body"] for r in results), tools.ENOUGH_PAGES)

    def test_articles_about_something_else_are_left_out(self):
        other = {**WIKI, "title": "Edward VII - Wikipedia"}
        self.assertEqual(self.read([other, NEWS], lambda url: self.PAGE), [NEWS])

    def test_pages_behind_a_sign_in_are_not_opened(self):
        closed = {**web(1), "href": "https://in.linkedin.com/in/someone"}
        self.read([closed, {**web(2), "href": "https://www.netflix.com/title"}], lambda url: self.PAGE)
        self.assertEqual(self.opened, ["https://www.netflix.com/title"])       # its address ends with "x.com" too


class PretendAI:
    """Answers like the real client, with a fixed plan. Remembers who was asked, and what."""
    demo, mode_label = False, "test"

    def __init__(self, plan):
        self.plan, self.asked, self.stats, self.warnings = plan, [], Stats(), []

    async def ask(self, slot, system, user):
        return await self.stream(slot, system, user)

    async def stream(self, slot, system, user, on_token=None):
        role = re.match(r"ROLE: (\w+)", system)[1]
        self.asked.append((role, user))
        text = {"PLANNER": self.plan, "CHECKER": '{"approved": true, "issues": []}'}.get(role, f"Reply of {role} [1].\nConfidence: High")
        for i in range(0, len(text), 20):
            if on_token:
                on_token(text[i:i + 20])
            await asyncio.sleep(0)
        return text


def plan(search, experts=1):
    return json.dumps({"mode": "team", "search": search,
                       "experts": [{"name": f"Expert {n}", "instruction": "Find it.", "tools": ["web"]} for n in range(experts)]})


class WayOfAQuestion(unittest.TestCase):
    CHAT = [{"role": "user", "content": "who won the cup"}, {"role": "assistant", "content": "The Reds."}]

    def ask(self, question, reply, history=(), finds=lambda query: [WIKI], **run):
        self.searched, self.events, self.read = [], [], threading.Event()

        class Search:
            def __init__(search, query, region="US"):
                search.query = query
                self.searched.append((query, region))

            def results(search):
                return finds(search.query)

        def read_pages(found, question):
            self.read.set()
            return [{**r, "body": r["body"] or r["source"]} for r in found]

        client = PretendAI(reply)
        with patch.object(executor, "Search", Search), patch.object(executor, "read_pages", read_pages):
            result = asyncio.run(run_multi_agent(client, question, list(history), ToolContext(web_enabled=True, region="IN"),
                                                 lambda event, **data: self.events.append(event), **run))
        return result, client

    def test_one_expert_answers_the_user_directly(self):
        result, client = self.ask("whom did the reds buy at the auction", plan("Bangalore Reds auction 2030 players"))
        self.assertEqual([role for role, _ in client.asked], ["PLANNER", "ANSWER"])
        self.assertIn("Tom Curran was bought by the Bangalore Reds", client.asked[1][1])
        self.assertEqual((result.answer.text, result.answer.confidence, result.answer.verified), ("Reply of ANSWER [1].", "High", None))
        self.assertEqual([s["title"] for s in result.answer.source_list], [WIKI["title"]])
        order = [e for e in dict.fromkeys(self.events) if e != "planner_token"]
        self.assertEqual(order, ["planner_start", "planner_done", "experts_start", "expert_tools", "answer_start", "answer_token",
                                 "expert_done", "answer_done"])

    def test_two_experts_still_have_a_checker(self):
        result, client = self.ask("compare the reds and the blues", plan("Reds Blues", experts=2))
        self.assertEqual(sorted(role for role, _ in client.asked), ["ANSWER", "CHECKER", "EXPERT", "EXPERT", "PLANNER"])
        self.assertTrue(result.answer.verified)

    def test_the_thorough_mode_always_checks(self):
        _, client = self.ask("whom did the reds buy at the auction", plan("Reds auction"), fast=False)
        self.assertEqual([role for role, _ in client.asked], ["PLANNER", "EXPERT", "CHECKER", "ANSWER"])

    def test_a_follow_up_is_searched_with_words_that_make_sense(self):
        self.ask("Check now", plan("Bangalore Reds auction 2030 players"), history=self.CHAT)
        self.assertEqual(self.searched, [("Bangalore Reds auction 2030 players", "IN")])

    def test_a_first_question_is_searched_at_once_and_again_if_that_finds_little(self):
        question, words = "whom all the rds bought", "Bangalore Reds auction 2030 players"
        self.ask(question, plan(words), finds=lambda query: [NEWS] if query == question else [WIKI])
        self.assertEqual([q for q, _ in self.searched], [question, words])
        self.ask("reds players auction 2030 bangalore", plan(words), finds=lambda query: [{**WIKI, "title": "Bangalore Reds 2030 auction players"}])
        self.assertEqual(len(self.searched), 1)

    def test_small_talk_opens_no_pages(self):
        result, client = self.ask("thank you so much my friend", "DIRECT\nYou are welcome! " + "Ask me anything you like. " * 5)
        self.assertEqual((result.mode, len(client.asked), self.read.is_set()), ("direct", 1, False))


class NewsOfTheCountry(unittest.TestCase):
    def test_edition(self):
        addresses = []

        def download(url, user_agent, timeout):
            addresses.append(url)
            return b"<rss><channel><item><title>Reds win</title><link>https://n.example</link><source>Daily</source></item></channel></rss>"
        with patch.object(tools, "_download", download):
            for region in ("IN", "US"):
                self.assertEqual(tools._news_search("reds", region)[0]["title"], "Reds win")
        self.assertIn("gl=IN&ceid=IN%3Aen", addresses[0])
        self.assertIn("gl=US&ceid=US%3Aen", addresses[1])


if __name__ == "__main__":
    unittest.main()

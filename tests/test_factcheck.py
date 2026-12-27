"""Tests for the fact check. No internet, no AI key and no model file needed.

Run:  python -m unittest discover tests
"""

import asyncio
import io
import json
import sys
import types
import unittest
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import factcheck as fc  # noqa: E402
import tools  # noqa: E402
from tools import SourceBook  # noqa: E402


class FakeJudge:
    """Says what a test wants: a list of (part of the passage, part of the statement, verdict)."""

    def __init__(self, *rules):
        self.rules, self.pairs = rules, []

    def read(self, pairs):
        self.pairs += pairs
        chances = {"found": (.9, .05, .05), "conflict": (.02, .03, .95), "missing": (.1, .8, .1)}
        return np.array([chances[next((r for p, s, r in self.rules if p in premise and s in claim), "missing")]
                         for premise, claim in pairs])


class FakeClient:
    def __init__(self, *pairs):
        self.reply, self.asked = json.dumps({"pairs": list(pairs)}), []

    async def ask(self, slot, system, user):
        self.asked.append(user)
        return self.reply


def check(text, judge, client=None, pages=(), articles=None):
    """Run the whole check with prepared pages instead of the internet."""
    library = fc.Library()
    for title, body in pages:
        library.add(title, "https://example.org/" + title, body)
    opened = []

    def article(query):
        opened.append(query)
        return next(({"title": t, "href": "https://example.org/" + t, "body": b}
                     for t, b in (articles or {}).items() if t in query), None)

    with patch.object(fc, "wiki_article", article):
        return asyncio.run(fc.run_check(client, text, library, judge)), opened


class Statements(unittest.TestCase):
    def claims(self, text):
        return [s.claim for s in fc.find_statements(text)]

    def test_advice_greetings_and_questions_are_skipped(self):
        for text in ("Hello! How can I help you today?", "You should compare the total cost over 10 years.",
                     "Renting is usually safer.", "Start with one server in Mumbai.", "Who built the Eiffel Tower?",
                     "I could not find Deepak in 2024.", "This part may be out of date since 2023."):
            self.assertEqual(self.claims(text), [], text)

    def test_names_numbers_and_definitions_are_kept(self):
        for text in ("Canberra is the capital of Australia.", "The bridge opened in 1932.",
                     "Photosynthesis is the process by which plants store energy.", "The tower is painted every seven years."):
            self.assertEqual(len(self.claims(text)), 1, text)

    def test_the_clock_is_not_looked_up(self):
        today = datetime.now(timezone.utc)
        for text in (f"Today is {today:%A, %B %d, %Y}.", f"**Date:** {today:%B %d, %Y}", "Tomorrow will be Monday, December 28, 2026.",
                     "It is currently Sunday, 27 December 2026, at 3:50 PM (UTC+0530).", "This is the year 2026.",
                     "It’s 5:20 AM in New York City.", "The current time in London is 10:20 AM on Sunday.",
                     "There are 4 days left until New Year's Day (January 1, 2027)."):
            self.assertEqual(self.claims(text), [], text)

    def test_other_dates_and_times_are_still_checked(self):
        for text in ("The date is 15 August 1947.", "**Date of the battle:** 23 June 1757", "It is on Sunday, 27 December 2026.",
                     "The museum is open until 9:30 PM.", "Mercury takes 88 days to orbit the Sun.",
                     "Today is Republic Day, which marks the constitution of 1950."):
            self.assertEqual(len(self.claims(text)), 1, text)

    def test_it_gets_its_topic_back(self):
        self.assertEqual(self.claims("The Eiffel Tower is in Paris. It opened in 1889.")[1], "Eiffel Tower: It opened in 1889.")
        self.assertEqual(self.claims("The Eiffel Tower is in Paris.\n- **Height:** 330 metres in total")[1],
                         "Eiffel Tower: Height: 330 metres in total")

    def test_markdown_is_removed_but_the_original_is_kept(self):
        s = fc.find_statements("- **Infosys** was founded in 1981 [1][2].")[0]
        self.assertEqual(s.text, "Infosys was founded in 1981.")
        self.assertEqual(s.raw, "**Infosys** was founded in 1981 [1][2].")

    def test_code_tables_and_headings_are_skipped(self):
        self.assertEqual(self.claims("## Facts from 1889\n| Paris | 330 m |\n```python\nParis = 1889 + 330 + 12\n```"), [])

    def test_abbreviations_do_not_end_a_sentence(self):
        self.assertEqual(fc.split_sentences("Dr. A. P. J. Abdul Kalam was born in 1931. He led ISRO projects."),
                         ["Dr. A. P. J. Abdul Kalam was born in 1931.", "He led ISRO projects."])

    def test_no_more_than_the_limit(self):
        self.assertEqual(len(fc.find_statements(" ".join(f"Bridge {i} opened in 19{i}." for i in range(10, 40)))), fc.MAX_STATEMENTS)


class Passages(unittest.TestCase):
    def test_the_right_sentence_comes_first(self):
        library = fc.Library()
        library.add("Eiffel Tower - Wikipedia", "u", "The tower has three levels for visitors. It is 330 metres (1,083 ft) tall. Paris lies on the Seine river.")
        self.assertIn("330", fc.best_passages("Eiffel Tower: Height: 330 metres tall", library.passages)[0].text)

    def test_the_searched_name_is_kept_with_the_page(self):
        library = fc.Library()
        library.add("C. V. Raman - Wikipedia", "u", "He won the Nobel Prize in 1930.", known_as="Sir Chandrasekhara Venkata Raman")
        library.add("Python (programming language)", "v", "Python was first released in 1991.", known_as="Python")
        library.add("Swimming pool", "w", "The pool is 50 metres long.", known_as="Olympic Games")        # nothing in common
        self.assertEqual([p.premise.split(":")[0] for p in library.passages],
                         ["C. V. Raman (Sir Chandrasekhara Venkata Raman)", "Python (programming language)", "Swimming pool"])

    def test_a_table_row_stands_on_its_own(self):
        library = fc.Library()
        library.add("Auction", "u", "The auction was held in Kochi.\n| Batters – Name: Tom Curran; Team: Reds\nIt lasted for two days in December.")
        self.assertEqual([p.premise for p in library.passages],
                         ["Auction: The auction was held in Kochi.", "Auction: Batters – Name Tom Curran, Team Reds", "Auction: It lasted for two days in December."])
        self.assertEqual([p.text for p in library.passages if p.row], ["Batters – Name: Tom Curran; Team: Reds"])

    def test_a_table_row_confirms_but_never_contradicts(self):
        page = [("Eiffel Tower", "| completed: 1889")]
        for claim, result in (("The Eiffel Tower was completed in 1889.", "found"), ("The Eiffel Tower was completed in 1899.", "missing")):
            verdicts, _ = check(claim, FakeJudge(("1889", "1889", "found"), ("1889", "1899", "conflict")), pages=page)
            self.assertEqual(verdicts[0].result, result, claim)

    def test_the_same_page_is_not_added_twice(self):
        library = fc.Library()
        self.assertEqual(len(library.add("A", "u", "Infosys was founded in 1981.")), 1)
        self.assertEqual(len(library.add("A", "u", "Infosys was founded in 1981.")), 0)


class Verdicts(unittest.TestCase):
    TEXT = "The Eiffel Tower was completed in 1899."
    PAGE = [("Eiffel Tower", "The Eiffel Tower was completed in 1889.")]

    def test_supported(self):
        verdicts, opened = check(self.TEXT, FakeJudge(("1899", "1899", "found")), pages=[("Eiffel Tower", "The tower was finished in 1899.")])
        self.assertEqual([v.result for v in verdicts], ["found"])
        self.assertEqual(opened, [], "no article is opened when the pages already answer it")

    def test_not_found_opens_the_article_and_is_never_called_wrong(self):
        verdicts, opened = check(self.TEXT, FakeJudge())
        self.assertEqual(verdicts[0].result, "missing")
        self.assertEqual(opened, ["Eiffel Tower"])
        self.assertIsNone(verdicts[0].as_dict()["source"])

    def test_the_quote_is_the_sentence_with_the_evidence(self):
        page = [("Eiffel Tower", "The Eiffel Tower was completed in 1889. A large crowd attended.")]
        only_second = FakeJudge(("A large crowd attended.", "1889", "found"))      # reads both sentences, matches there
        verdicts, _ = check("The Eiffel Tower was completed in 1889.", only_second, pages=page)
        self.assertEqual(verdicts[0].passage.text, "A large crowd attended.")
        self.assertEqual(verdicts[0].as_dict()["quote"], "The Eiffel Tower was completed in 1889.")

    def test_the_quote_for_a_contradiction_shows_the_other_number(self):
        page = [("Eiffel Tower", "The Eiffel Tower was completed in 1889. New lifts were fitted in 1899.")]
        verdicts, _ = check(self.TEXT, FakeJudge(("New lifts", "1899", "conflict")), pages=page)
        self.assertEqual(verdicts[0].as_dict()["quote"], "The Eiffel Tower was completed in 1889.")

    def test_an_opened_article_can_answer_it(self):
        verdicts, _ = check(self.TEXT, FakeJudge(("1899", "1899", "found")), articles={"Eiffel Tower": "The tower was completed in 1899."})
        self.assertEqual(verdicts[0].result, "found")

    def test_both_models_must_agree_on_a_contradiction(self):
        page = [("Eiffel Tower", "The Eiffel Tower was planned from 1884. The lifts of the Eiffel Tower were completed in 1899.")]
        judge, lifts = FakeJudge(("1884", "1899", "conflict")), "The lifts of the Eiffel Tower were completed in 1899."
        for opinion, result, quote in (({"decision": "wrong", "source": 1}, "conflict", lifts),
                                       ({"decision": "wrong"}, "conflict", lifts),
                                       ({"decision": "unrelated"}, "missing", ""),
                                       ({"decision": "stated", "source": 1}, "found", lifts),
                                       ({"decision": "stated", "source": 7}, "missing", ""),       # there is no source 7
                                       ({"decision": "stated"}, "missing", ""),
                                       ({}, "missing", "")):
            client = FakeClient({"n": 1, **opinion})
            verdicts, _ = check(self.TEXT, judge, client, page)
            self.assertEqual((verdicts[0].result, verdicts[0].as_dict()["quote"], len(client.asked)), (result, quote, 1), opinion)

    def test_an_unreadable_second_opinion_confirms_nothing(self):
        client = FakeClient()
        client.reply = "sorry, no JSON today"
        verdicts, _ = check(self.TEXT, FakeJudge(("1889", "1899", "conflict")), client, self.PAGE)
        self.assertEqual(verdicts[0].result, "missing")

    def test_a_source_with_another_number_is_never_shown_as_a_match(self):
        verdicts, _ = check(self.TEXT, FakeJudge(("1889", "1899", "conflict")), FakeClient({"n": 1, "decision": "stated", "source": 1}), self.PAGE)
        self.assertEqual((verdicts[0].result, verdicts[0].passage), ("missing", None))

    def test_no_passage_is_read_twice_for_a_fact(self):
        judge = FakeJudge()
        check(self.TEXT, judge, pages=self.PAGE, articles={"Eiffel Tower": "The tower was completed in 1889. It is 330 metres tall."})
        self.assertGreater(len(judge.pairs), 2)
        self.assertEqual(len(judge.pairs), len(set(judge.pairs)))

    def test_numbers_must_be_in_the_source(self):
        class Sure(FakeJudge):
            def read(self, pairs):
                return np.array([[self.rules[0], 1 - self.rules[0], 0]] * len(pairs))
        for certainty, page, result in ((.99, "completed in 1889", "missing"), (.65, "completed in 1899", "found"), (.55, "completed in 1899", "missing")):
            verdicts, _ = check(self.TEXT, Sure(certainty), pages=[("Eiffel Tower", f"The Eiffel Tower was {page}.")])
            self.assertEqual(verdicts[0].result, result, (certainty, page))
        verdicts, _ = check("The Eiffel Tower is in Paris.", Sure(.65), pages=[("Eiffel Tower", "The Eiffel Tower is in Paris.")])
        self.assertEqual(verdicts[0].result, "missing", "without numbers the model must be surer")

    def test_a_later_page_can_clear_a_contradiction(self):
        judge = FakeJudge(("half", "1899", "found"), ("1889", "1899", "conflict"))
        client = FakeClient()
        verdicts, opened = check(self.TEXT, judge, client, self.PAGE, {"Eiffel Tower": "The second half was completed in 1899."})
        self.assertEqual((verdicts[0].result, opened, client.asked), ("found", ["Eiffel Tower"], []))

    def test_a_page_about_someone_else_cannot_contradict(self):
        verdicts, _ = check("Virat Kohli was born in 1988.", FakeJudge(("1987", "1988", "conflict")),
                               pages=[("Rohit Sharma", "Rohit Sharma was born in 1987.")])
        self.assertEqual(verdicts[0].result, "missing")


class Server(unittest.TestCase):
    def run_check(self, text, **context):
        events, book = [], SourceBook()
        book.add("Eiffel Tower - Wikipedia", "https://en.wikipedia.org/wiki/Eiffel_Tower", "The Eiffel Tower was completed in 1889.")
        ctx = types.SimpleNamespace(**{"search": None, "book": book, "doc_index": None, "web_enabled": True, **context})
        answer = types.SimpleNamespace(text=text, confidence="High")
        with patch.object(fc, "load_judge", lambda: FakeJudge(("1889", "1889", "found"), ("1889", "1899", "conflict"))), \
                patch.object(fc, "wiki_article", lambda q: None):
            client = FakeClient({"n": 1, "decision": "wrong", "source": 1})      # for the splitter this is unreadable
            asyncio.run(fc.check_answer(client, answer, ctx, lambda event, **data: events.append((event, data))))
        return events

    def test_events_can_be_sent_to_the_browser(self):
        events = self.run_check("The Eiffel Tower was completed in 1889.")
        self.assertEqual([e for e, _ in events], ["facts_start", "facts_done"])
        self.assertEqual(json.loads(json.dumps(events[1][1]))["items"][0]["verdict"], "found")

    def test_a_contradiction_lowers_the_confidence_but_not_the_answer(self):
        done = self.run_check("The Eiffel Tower was completed in 1899.")[1][1]
        self.assertEqual((done["items"][0]["verdict"], done["confidence"]), ("conflict", "Medium"))
        self.assertNotIn("text", done)
        self.assertEqual(self.run_check("The Eiffel Tower was completed in 1889.")[1][1]["confidence"], "")

    def test_small_talk_is_not_checked(self):
        self.assertEqual(self.run_check("Hello! What would you like to know?"), [])

    def test_a_date_question_is_not_checked(self):
        self.assertEqual(self.run_check("Today is Sunday, December 27, 2026."), [])


class Today(unittest.TestCase):
    """Facts that mix today's date with something that can be looked up."""

    def test_the_date_is_left_out_of_a_mixed_answer(self):
        now = datetime.now(timezone.utc)
        answer = f"Today is {now:%d %B %Y}, and as of {now:%B %Y}, Droupadi Murmu is the President of India."
        client = FakeClient()
        client.reply = json.dumps({"facts": [{"n": 1, "fact": f"Today is {now:%d %B %Y}."},
                                             {"n": 1, "fact": f"As of {now:%B %Y}, Droupadi Murmu is the President of India."}]})
        facts = asyncio.run(fc.split_facts(client, answer))
        self.assertEqual([f.claim for f in facts], ["Droupadi Murmu is the President of India."])
        self.assertIn(f"{now:%B %Y}", facts[0].text)          # the user sees the fact as it was written

    def test_an_older_date_stays(self):
        self.assertEqual(fc.without_today("As of 2019, the city had 8 million people."), "As of 2019, the city had 8 million people.")
        self.assertEqual(fc.without_today("The tower, as of today, is 330 metres tall."), "The tower is 330 metres tall.")


class Splitting(unittest.TestCase):
    ANSWER = "**C. V. Raman** was a physicist born in 1888 in Trichy. You should read more about him."

    def split(self, *facts, reply=None):
        client = FakeClient()
        client.reply = reply or json.dumps({"facts": list(facts)})
        return asyncio.run(fc.split_facts(client, self.ANSWER))

    def test_facts_remember_their_sentence(self):
        facts = self.split({"n": 1, "fact": "C. V. Raman was born in 1888."}, {"n": 1, "fact": "C. V. Raman was born in Trichy."})
        self.assertEqual([f.raw for f in facts], ["**C. V. Raman** was a physicist born in 1888 in Trichy."] * 2)
        self.assertEqual(facts[0].names, ["C. V. Raman"])

    def test_a_number_that_is_not_in_the_answer_is_dropped(self):
        self.assertEqual(self.split({"n": 1, "fact": "C. V. Raman was born in 1889."}), [])

    def test_an_unreadable_reply_is_none(self):
        for reply in ("no JSON", '{"facts": [{"n": 9, "fact": "A fact about something."}]}', '{"other": 1}'):
            self.assertIsNone(self.split(reply=reply), reply)


class Wikipedia(unittest.TestCase):
    """The look-up must keep to Wikipedia's limits."""

    def setUp(self):
        tools._wiki_text.cache_clear()
        tools._wiki_pause = 0.0
        self.addCleanup(tools._wiki_text.cache_clear)

    def reply(self, body):
        page = {"index": 1, "title": "Eiffel Tower", "fullurl": "https://en.wikipedia.org/wiki/Eiffel_Tower", "extract": body}
        reply = io.BytesIO(json.dumps({"query": {"pages": {"1": page}}}).encode())
        reply.headers = {}
        return reply

    def test_an_article_is_asked_for_once(self):
        with patch("urllib.request.urlopen", side_effect=lambda *a, **k: self.reply("It opened in 1889.")) as web:
            self.assertEqual([tools.wiki_article("Eiffel Tower")["body"] for _ in range(3)], ["It opened in 1889."] * 3)
        self.assertEqual(web.call_count, 1)

    def refusal(self, seconds):
        return urllib.error.HTTPError("u", 429, "Too Many Requests", {"Retry-After": str(seconds)}, io.BytesIO())

    def test_a_long_pause_is_respected(self):
        with patch("urllib.request.urlopen", side_effect=self.refusal(60)) as web, patch("tools.time.sleep") as sleep:
            self.assertIsNone(tools.wiki_article("Eiffel Tower"))
            self.assertIsNone(tools.wiki_article("Taj Mahal"))
        self.assertEqual((web.call_count, sleep.call_count), (1, 0), "no second request during the pause, and no waiting")
        tools._wiki_pause = 0.0
        with patch("urllib.request.urlopen", side_effect=lambda *a, **k: self.reply("It opened in 1889.")):
            self.assertIsNotNone(tools.wiki_article("Eiffel Tower"), "a refusal is not remembered as 'no such article'")

    def test_a_short_pause_is_waited_for_once(self):
        def sleep(seconds):
            self.assertTrue(0 < seconds <= 8.2, seconds)
            tools._wiki_pause = 0.0
        with patch("urllib.request.urlopen", side_effect=[self.refusal(8), self.reply("It opened in 1889.")]) as web, patch("tools.time.sleep", sleep):
            self.assertEqual(tools.wiki_article("Eiffel Tower")["body"], "It opened in 1889.")
        self.assertEqual(web.call_count, 2)

    def test_no_contact_is_sent_unless_it_was_set(self):
        for contact, expected in (("", "educational chatbot"), ("https://example.org", "https://example.org")):
            tools._wiki_text.cache_clear()
            with patch.dict("os.environ", {"WIKI_CONTACT": contact}), patch("urllib.request.urlopen", side_effect=lambda *a, **k: self.reply("x")) as web:
                tools.wiki_article("Eiffel Tower")
            self.assertEqual(web.call_args.args[0].get_header("User-agent"), f"NexusDemo/1.0 ({expected})")


if __name__ == "__main__":
    unittest.main()

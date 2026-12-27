"""Tests for the AI client: a reply that breaks off must be finished, not shown as it is.

Run:  python -m unittest discover tests
"""

import asyncio
import sys
import time
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import llm  # noqa: E402


class FakeModel:
    """Each call plays the next script: pieces of text, an error to raise, or a finish reason."""

    def __init__(self, *scripts):
        self.scripts, self.asked = list(scripts), []

    def stream(self, messages):
        self.asked.append(messages)
        for step in self.scripts.pop(0):
            if isinstance(step, Exception):
                raise step
            reason = {"finish_reason": step[0]} if isinstance(step, tuple) else {}
            yield types.SimpleNamespace(content="" if reason else step, response_metadata=reason)


def ask(*scripts):
    model, seen = FakeModel(*scripts), []
    client = llm.LLMClient(llm.LLMConfig(provider="google_genai", api_key="test", fast_model="m", smart_model="m"))
    with patch.object(llm.LLMClient, "_model", lambda self, slot: model), patch.object(llm, "BACKOFF_SECONDS", 0):
        text = asyncio.run(client.stream("fast", "system", "user", seen.append))
    return text, "".join(seen), model, client


class Calendar(unittest.TestCase):
    def test_days_until_the_coming_months(self):
        text = llm.day_counts(datetime(2026, 12, 27, 0, 30))
        self.assertIn("5 until 1 January 2027, 36 until 1 February 2027", text)
        self.assertIn("339 until 1 December 2027", text)
        self.assertIn(": 1 until 1 March 2028", llm.day_counts(datetime(2028, 2, 29)))      # leap year

    def test_only_questions_about_days_get_the_numbers(self):
        for question, wanted in (("how many days left for new year?", True), ("who is the president of india?", False)):
            model = FakeModel(["ok"])
            client = llm.LLMClient(llm.LLMConfig(provider="google_genai", api_key="test", fast_model="m", smart_model="m"))
            with patch.object(llm.LLMClient, "_model", lambda self, slot: model):
                asyncio.run(client.ask("fast", "system", question))
            self.assertEqual("counted with a calendar" in model.asked[0][0].content, wanted, question)


class Backups(unittest.TestCase):
    """When the free limit of a model is used up, visitors must still get real answers."""
    DAILY = Exception("429 RESOURCE_EXHAUSTED. {'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'retryDelay': '7200s'}")
    BUSY = Exception("503 UNAVAILABLE. This model is currently experiencing high demand.")

    def setUp(self):
        llm._resting.clear()
        self.addCleanup(llm._resting.clear)

    def ask(self, **models):
        """One question. models: what each model does, e.g. main=[error]."""
        names = dict(zip(("main", "second", "third"), ("m", *llm.PROVIDERS["google_genai"].backups)))
        fakes = {names[k]: FakeModel(*scripts) for k, scripts in models.items()}
        client = llm.LLMClient(llm.LLMConfig(provider="google_genai", api_key="test", fast_model="m", smart_model="m"))
        with patch.object(llm, "_shared_model", lambda provider, name, key: fakes[name]), patch.object(llm, "BACKOFF_SECONDS", 0):
            text = asyncio.run(client.ask("fast", "system", "user"))
        return text, {k: len(fakes[names[k]].asked) for k in models}, client

    def test_a_backup_takes_over_at_the_daily_limit(self):
        text, asked, client = self.ask(main=[[self.DAILY]], second=[["Real answer"]])
        self.assertEqual((text, asked, client.demo), ("Real answer", {"main": 1, "second": 1}, False))
        text, asked, _ = self.ask(main=[], second=[["Next answer"]])         # the next question does not try again
        self.assertEqual((text, asked), ("Next answer", {"main": 0, "second": 1}))
        self.assertAlmostEqual(llm._resting["m"] - time.time(), 7200, delta=5)

    def test_the_main_model_comes_back(self):
        self.ask(main=[[self.BUSY]], second=[["ok"]])
        self.assertAlmostEqual(llm._resting["m"] - time.time(), 60, delta=5)
        llm._resting["m"] = time.time() - 1
        self.assertEqual(self.ask(main=[["Back again"]])[0], "Back again")

    def test_a_sample_reply_only_if_every_model_refuses(self):
        text, asked, client = self.ask(main=[[self.DAILY], [self.DAILY]], second=[[self.DAILY]], third=[[self.DAILY]])
        self.assertEqual((asked, client.demo, len(client.warnings)), ({"main": 2, "second": 1, "third": 1}, True, 1))


class CutOffReplies(unittest.TestCase):
    def setUp(self):
        quiet = patch.object(llm.log, "warning")
        quiet.start()
        self.addCleanup(quiet.stop)

    def test_a_complete_reply_is_one_call(self):
        text, seen, model, _ = ask(["Linux began ", "in 1991.", ("STOP",)])
        self.assertEqual((text, seen, len(model.asked)), ("Linux began in 1991.", "Linux began in 1991.", 1))

    def test_a_broken_stream_is_continued(self):
        text, seen, model, client = ask(["Linux began ", ConnectionError("lost")], ["in 1991.", ("STOP",)])
        self.assertEqual((text, seen), ("Linux began in 1991.", "Linux began in 1991."))
        self.assertEqual(model.asked[1][-2].content, "Linux began ")
        self.assertFalse(client.demo)

    def test_the_two_parts_fit_together(self):
        for cut, rest in ((["a student at the University of"], ["of", " Helsinki"]),       # after a word
                          (["a free operating sys"], ["s", "yst", "em kernel"]),           # inside a word
                          (["appeared in 19"], ["1991."]),
                          (["a perform"], ["ing arts centre"]),                            # it did not repeat the word
                          (["it had two parents"], ["Minix and Unix"])):
            text, seen, model, _ = ask([*cut, ConnectionError("lost")], [*rest, ("STOP",)])
            self.assertEqual(text, seen)
            self.assertIn(text, ("a student at the University of Helsinki", "a free operating system kernel",
                                 "appeared in 1991.", "a performing arts centre", "it had two parents Minix and Unix"))
            self.assertIn(cut[0].split()[-1], model.asked[1][-1].content)

    def test_a_reply_that_broke_off_after_one_word(self):
        text, _, model, _ = ask(["Linux", ConnectionError("lost")], ["Linux began in 1991.", ("STOP",)])
        self.assertEqual(text, "Linux began in 1991.")
        self.assertTrue(all(m.content for m in model.asked[1]), "the AI service refuses empty messages")

    def test_a_late_early_stop_keeps_the_text(self):
        busy = [RuntimeError("503 overloaded")]
        text, _, _, client = ask(busy, busy, busy, ["Linux began ", ("MAX_TOKENS",)])
        self.assertEqual((text, client.demo), ("Linux began", False))

    def test_an_early_stop_is_continued(self):
        text, _, _, _ = ask(["Linux began ", ("RECITATION",)], ["in 1991.", ("STOP",)])
        self.assertEqual(text, "Linux began in 1991.")

    def test_it_gives_up_after_the_second_time(self):
        text, _, model, client = ask(["Linux ", ConnectionError("lost")], ["began ", ConnectionError("lost")])
        self.assertEqual((text, len(model.asked), client.demo), ("Linux began", 2, False))


if __name__ == "__main__":
    unittest.main()

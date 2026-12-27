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
    """Each call plays the next script: pieces of text, seconds to wait, an error to raise, or a finish reason."""

    def __init__(self, *scripts):
        self.scripts, self.asked = list(scripts), []

    def stream(self, messages):
        self.asked.append(messages)
        for step in self.scripts.pop(0):
            if isinstance(step, Exception):
                raise step
            if isinstance(step, float):
                time.sleep(step)
                continue
            reason = {"finish_reason": step[0]} if isinstance(step, tuple) else {}
            yield types.SimpleNamespace(content="" if reason else step, response_metadata=reason)


def ask(*scripts):
    model, seen = FakeModel(*scripts), []
    client = llm.LLMClient(llm.LLMConfig(provider="google_genai", api_key="test", fast_model="m", smart_model="m"))
    with patch.object(llm.LLMClient, "_model", lambda self, name: model), patch.object(llm, "BACKOFF_SECONDS", 0):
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
            with patch.object(llm.LLMClient, "_model", lambda self, name: model):
                asyncio.run(client.ask("fast", "system", question))
            self.assertEqual("counted with a calendar" in model.asked[0][0].content, wanted, question)


class WithBackups(unittest.TestCase):
    DAILY = Exception("429 RESOURCE_EXHAUSTED. {'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'retryDelay': '7200s'}")
    BUSY = Exception("503 UNAVAILABLE. This model is currently experiencing high demand.")

    def setUp(self):
        for memory in (llm._resting, llm._slow, llm._slow_in_a_row):
            memory.clear()
            self.addCleanup(memory.clear)

    def ask(self, **models):
        """One question. models: what each model does, e.g. main=[error]."""
        names = dict(zip(("main", "second", "third"), ("m", *llm.PROVIDERS["google_genai"].backups)))
        fakes, self.seen = {names[k]: FakeModel(*scripts) for k, scripts in models.items()}, []
        client = llm.LLMClient(llm.LLMConfig(provider="google_genai", api_key="test", fast_model="m", smart_model="m"))
        with patch.object(llm, "_shared_model", lambda provider, name, key: fakes[name]), patch.object(llm, "BACKOFF_SECONDS", 0), \
                patch.object(llm, "FIRST_WORD_SECONDS", 0.05), self.assertLogs("nexus.llm") as self.log:
            llm.log.warning("start")                      # assertLogs wants at least one line
            text = asyncio.run(client.stream("fast", "system", "user", self.seen.append))
        self.assertEqual("".join(self.seen).strip(), text, "on the screen: exactly the reply, nothing from another model")
        return text, {k: len(fakes[names[k]].asked) for k in models}, client


class SlowModels(WithBackups):
    """Free models sometimes need 10 to 20 seconds to start. Nobody should have to wait for that."""

    def test_the_next_model_takes_over(self):
        text, asked, client = self.ask(main=[[0.4, "Late", " answer"]], second=[["Quick", " answer"]])
        self.assertEqual((text, asked, client.stats.llm_calls), ("Quick answer", {"main": 1, "second": 1}, 2))
        text, asked, _ = self.ask(main=[], second=[["Next answer"]])         # and is asked first for a while
        self.assertEqual((text, asked), ("Next answer", {"main": 0, "second": 1}))
        llm._slow["m"] = time.time() - 1
        self.assertEqual(self.ask(main=[["Fast again"]])[0], "Fast again")

    def test_a_model_that_is_often_slow_is_tried_less_often(self):
        for minutes in (2, 4, 8):
            self.ask(main=[[0.3, "Late"]], second=[["Quick"]])
            self.assertAlmostEqual(llm._slow["m"] - time.time(), minutes * 60, delta=5)
            llm._slow.clear()
        self.ask(main=[["Fast"]], second=[])                                 # one good start, and all is forgiven
        self.ask(main=[[0.3, "Late"]], second=[["Quick"]])
        self.assertAlmostEqual(llm._slow["m"] - time.time(), 120, delta=5)

    def test_whoever_starts_first_writes_the_reply(self):
        text, asked, _ = self.ask(main=[[0.15, "The first", " one"]], second=[[0.4, "Too late"]])
        self.assertEqual((text, asked), ("The first one", {"main": 1, "second": 1}))
        self.assertNotIn("m", llm._slow)

    def test_a_model_that_is_writing_is_left_alone(self):
        self.assertEqual(self.ask(main=[["One", 0.1, " two", 0.1, " three"]], second=[])[:2], ("One two three", {"main": 1, "second": 0}))

    def test_a_refusal_from_the_second_model_does_no_harm(self):
        text, asked, client = self.ask(main=[[0.3, "Slow but fine"]], second=[[self.DAILY]])
        self.assertEqual((text, asked, client.demo), ("Slow but fine", {"main": 1, "second": 1}, False))
        self.assertGreater(llm._resting[llm.PROVIDERS["google_genai"].backups[0]] - time.time(), 7000)

    def test_both_fail_then_the_third_answers(self):
        text, asked, _ = self.ask(main=[[0.2, self.BUSY]], second=[[0.05, self.BUSY]], third=[["Third"]])
        self.assertEqual((text, asked), ("Third", {"main": 1, "second": 1, "third": 1}))

    def test_an_answer_that_breaks_off_is_finished(self):
        text, _, _ = self.ask(main=[[0.4, "Late"]], second=[["Half of the ", Exception("connection lost")]], third=[["answer"]])
        self.assertEqual(text, "Half of the answer")


class Backups(WithBackups):
    """When the free limit of a model is used up, visitors must still get real answers."""

    def test_a_backup_takes_over_at_the_daily_limit(self):
        text, asked, client = self.ask(main=[[self.DAILY]], second=[["Real answer"]])
        self.assertEqual((text, asked, client.demo), ("Real answer", {"main": 1, "second": 1}, False))
        text, asked, _ = self.ask(main=[], second=[["Next answer"]])         # the next question does not try again
        self.assertEqual((text, asked), ("Next answer", {"main": 0, "second": 1}))
        self.assertAlmostEqual(llm._resting["m"] - time.time(), 7200, delta=5)

    def test_the_main_model_comes_back_by_itself(self):
        for refusal, seconds in ((self.BUSY, 60), (self.DAILY, 7200)):       # Google says when the daily limit is reset
            self.ask(main=[[refusal]], second=[["ok"]])
            self.assertAlmostEqual(llm._resting["m"] - time.time(), seconds, delta=5)
            llm._resting["m"] = time.time() - 1                              # this time is over
            self.assertEqual(self.ask(main=[["Back again"]], second=[])[:2], ("Back again", {"main": 1, "second": 0}))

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

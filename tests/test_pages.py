"""Tests for reading pages: the names and prices in a table must reach the experts.

Run:  python -m unittest discover tests
"""

import sys
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pages  # noqa: E402

ARTICLE = """{{Short description|Cricket auction}}
{{Infobox tournament
| name = 2030 auction
| image = Logo.svg
| host = {{flag|India}}
| fee = {{INRConvert|8|c}}
}}
The '''2030 auction''' was held on 15 December 2029 in [[Kochi, India|Kochi]].<ref>{{cite web|title=Secret}}</ref>

== Sold players ==
=== Batters ===
{| class="wikitable"
|+ Set 1
|-
! No. !! Name !! Team !! Price
|-
| 1 || {{sortname|Tom|Curran}} || Bangalore Reds || {{INRConvert|2|c}}
|-
| style="text-align:left" | 2
| [[Ravi Rao]]
| Delhi Blues
| {{INRConvert|30|l}}
|}
== Summary ==
{| class="wikitable"
! rowspan="2" | Team
! colspan="2" | Kept
! colspan="2" | Bought
|-
! Home !! Total !! Home !! Total
|-
| Bangalore Reds || 13 || 20 || 4 || 5
|-
| rowspan="2" | Delhi Blues || 12 || 16 || 6 || 9
|-
| 11 || 15 || 5 || 8
|-
| colspan="5" | Group B
|-
| Punjab Greens || 10 || 14 || 7 || 11
|}
== References ==
* A book about Bangalore Reds and all of its players
"""

PAGE = b"""<html><body><nav><ul><li>Home news of the day and more</li></ul></nav>
<article><h2>Full list</h2><p>The Reds bought two players at the auction in Kochi on Tuesday evening.</p>
<table><tr><th>Player</th><th>Price</th></tr><tr><td>Tom Curran</td><td>2 crore</td></tr></table>
<ul><li><a href="/a">Read this: ten other stories that you will like as well</a></li></ul>
<p>""" + b"The team now has twenty-five players and wants to win the cup once more. " * 8 + b"""</p></article>
<footer><p>All rights reserved by the publisher of this page.</p></footer></body></html>"""


class Wikipedia(unittest.TestCase):
    def setUp(self):
        self.parts = pages.wiki_parts(ARTICLE)

    def test_a_table_row_keeps_its_heading_and_columns(self):
        rows = {p.text: p.place for p in self.parts if p.table.startswith("Set")}
        self.assertEqual(rows, {"1 | Tom Curran | Bangalore Reds | ₹2 crore": "Sold players, Batters – Set 1 – No. | Name | Team | Price",
                                "2 | Ravi Rao | Delhi Blues | ₹30 lakh": "Sold players, Batters – Set 1 – No. | Name | Team | Price"})

    def test_text_and_info_box_without_markup(self):
        self.assertEqual([p.text for p in self.parts if not p.columns],
                         ["name: 2030 auction", "host: India", "fee: ₹8 crore", "The 2030 auction was held on 15 December 2029 in Kochi."])

    def test_only_the_rows_that_fit_the_question(self):
        text = pages.extract(self.parts, "players bought by Bangalore Reds", 2000)[0]
        self.assertIn("Sold players, Batters – Set 1 – Name: Tom Curran; Team: Bangalore Reds; Price: ₹2 crore", text)
        self.assertNotIn("Ravi Rao", text)

    def test_a_head_with_two_lines_and_cells_over_several_rows(self):
        lines = [p.line() for p in self.parts if p.above.startswith("Summary")]
        self.assertEqual(lines, ["| Summary – Team: Bangalore Reds; Kept Home: 13; Kept Total: 20; Bought Home: 4; Bought Total: 5",
                                 "| Summary – Team: Delhi Blues; Kept Home: 12; Kept Total: 16; Bought Home: 6; Bought Total: 9",
                                 "| Summary – Team: Delhi Blues; Kept Home: 11; Kept Total: 15; Bought Home: 5; Bought Total: 8",
                                 "| Summary – Group B – Team: Punjab Greens; Kept Home: 10; Kept Total: 14; Bought Home: 7; Bought Total: 11"])

    def test_many_rows_of_one_table_share_its_head(self):
        rows = [pages.Part(f"{i} | Player {i} | Reds", "Squad", "Squad", "No. | Name | Team") for i in range(5)]
        self.assertEqual(pages.extract(rows, "Reds squad", 500)[0].splitlines()[:2], ["(Squad – No. | Name | Team)", "0 | Player 0 | Reds"])

    def test_a_question_for_the_whole_table_gets_all_of_it(self):
        text = pages.extract(self.parts, "all sold batters", 2000)[0]
        self.assertIn("Tom Curran", text)
        self.assertIn("Ravi Rao", text)

    def test_rows_for_the_fact_check_name_their_cells(self):
        text = pages.extract(self.parts, "players bought by Bangalore Reds", 200, 2000)[1].splitlines()
        self.assertIn("| fee: ₹8 crore", text)
        self.assertIn("The 2030 auction was held on 15 December 2029 in Kochi.", text)
        self.assertIn("| Sold players, Batters – Set 1 – Name: Tom Curran; Team: Bangalore Reds; Price: ₹2 crore", text)

    def test_the_fact_check_always_gets_what_the_experts_read(self):
        many = [pages.Part(f"Blues sentence number {i} is not what we look for") for i in range(100)]
        many += [pages.Part("The Reds bought Tom Curran at the auction."), pages.Part("The Reds play in a stadium that was opened in 1974.")]
        shown, facts = pages.extract(many, "Reds bought", 60, 1000)
        self.assertEqual(shown, "The Reds bought Tom Curran at the auction.")
        self.assertIn(shown, facts)
        self.assertIn("The Reds play in a stadium that was opened in 1974.", facts)          # what fits next best, not the top of the page
        self.assertLessEqual(len(facts), 1050)

    def test_never_longer_than_allowed(self):
        many = [pages.Part(f"Reds player number {i} was bought", "Sold", "Sold") for i in range(300)]
        self.assertLessEqual(len(pages.extract(many, "Reds player bought", 500)[0]), 520)


class WebPages(unittest.TestCase):
    def test_text_and_tables_without_menus(self):
        parts = pages.html_parts(PAGE)
        self.assertEqual((parts[0].text, parts[0].place), ("The Reds bought two players at the auction in Kochi on Tuesday evening.", "Full list"))
        self.assertEqual((parts[1].text, parts[1].place), ("Tom Curran | 2 crore", "Full list – Player | Price"))
        text = " ".join(p.text for p in parts)
        for junk in ("Home news", "Read this", "All rights reserved"):
            self.assertNotIn(junk, text)

    def test_a_head_with_two_lines(self):
        parts = pages.html_parts(b"<table><caption>Teams</caption><tr><th rowspan=2>Team</th><th colspan=2>Bought</th></tr>"
                                 b"<tr><th>Home</th><th>Total</th></tr><tr><th>Reds</th><td>4</td><td>5</td></tr></table>")
        self.assertEqual([p.line() for p in parts], ["| Teams – Team: Reds; Bought Home: 4; Bought Total: 5"])

    def test_article_that_only_comes_as_data(self):
        body = "The Reds bought Tom Curran for two crore.\\nThey also bought \\u201cRavi\\u201d Rao for thirty lakh."
        page = f'<html><body><p>Loading</p><script type="application/ld+json">{{"articleBody": "{body}"}}</script></body></html>'
        self.assertEqual([p.text for p in pages.html_parts(page.encode())],
                         ["The Reds bought Tom Curran for two crore.", "They also bought “Ravi” Rao for thirty lakh."])

    def test_no_way_into_the_own_network(self):
        for url in ("http://127.0.0.1/", "http://localhost:5432/", "http://10.0.0.5/", "http://169.254.169.254/latest/meta-data/",
                    "http://[::1]/", "file:///etc/passwd", "https:///nothing"):
            with self.assertRaises(ValueError, msg=url):
                pages.fetch(url, 1)

    def test_no_way_in_through_a_redirect_either(self):
        request = urllib.request.Request("https://example.com/")
        with self.assertRaises(ValueError):
            pages._PublicOnly().redirect_request(request, None, 302, "Found", {}, "http://127.0.0.1/admin")
        with patch.object(pages.socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", ("93.184.215.14", 443))]):
            new = pages._PublicOnly().redirect_request(request, None, 302, "Found", {}, "https://example.com/new")
        self.assertEqual(new.full_url, "https://example.com/new")


if __name__ == "__main__":
    unittest.main()

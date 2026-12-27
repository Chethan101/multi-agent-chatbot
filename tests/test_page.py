"""Tests for how the page is delivered: after an update every phone must get the new version.

Run:  python -m unittest discover tests
"""

import re
import sys
import unittest
from pathlib import Path

from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

PAGE = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
WORKER = (ROOT / "web" / "sw.js").read_text(encoding="utf-8")


class Updates(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)          # not started: no AI and no model needed

    def test_browsers_must_ask_for_a_newer_version(self):
        for path in ("/", "/index.html", "/app.js?v=4", "/styles.css?v=3", "/sw.js", "/manifest.webmanifest"):
            reply = self.client.get(path)
            self.assertEqual((reply.status_code, reply.headers["cache-control"]), (200, "no-cache"), path)
            again = self.client.get(path, headers={"If-None-Match": reply.headers["etag"]})
            self.assertEqual((again.status_code, again.headers["cache-control"]), (304, "no-cache"), path)

    def test_fonts_are_kept(self):
        self.assertIn("max-age=31536000", self.client.get("/fonts/overpass-latin.woff2").headers["cache-control"])

    def test_the_offline_copy_has_the_files_the_page_uses(self):
        shell = re.findall(r'"(/[^"]*)"', re.search(r"const SHELL = \[(.*?)\]", WORKER, re.DOTALL).group(1))
        for path in re.findall(r'(?:href|src)="(/(?:styles|app|manifest)[^"]*)"', PAGE):
            self.assertIn(path, shell)
        for path in shell:
            self.assertEqual(self.client.get(path).status_code, 200, path)


if __name__ == "__main__":
    unittest.main()

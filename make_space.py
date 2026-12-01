"""Build a clean folder to upload to a free host (Render via GitHub, or HF Spaces).

Run:  python make_space.py      ->  creates  dist/deploy/

Only the files the web app needs are copied. Your .env / API key is NEVER
copied: on the host you add the key as a *Secret* / environment variable.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dist" / "deploy"
FILES = ["server.py", "llm.py", "rag.py", "tools.py", "requirements.txt", "Dockerfile",
         ".dockerignore", "render.yaml"]
FOLDERS = ["agents", "web"]
FORBIDDEN = {".env", "secrets.toml"}   # safety net

DEPLOY_README = """---
title: Nexus
emoji: ✨
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Multi-agent AI assistant - planner, parallel experts, checker
---

# Nexus: Multi-Agent Intelligence

A team of AI agents (Planner -> parallel Experts -> Checker -> Answer) with live
web search, document Q&A, sources and confidence. Install it on your phone:
Safari > Share > Add to Home Screen, or Chrome > Install app.

Settings are environment variables / secrets on the host (never in the code):
`LLM_PROVIDER`, `GOOGLE_API_KEY` (or `GROQ_API_KEY`), `APP_PASSWORD`.
On Render: New + > Blueprint > pick this repo (uses render.yaml).
"""


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(ROOT / name, OUT / name)
    for folder in FOLDERS:
        shutil.copytree(ROOT / folder, OUT / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (OUT / "README.md").write_text(DEPLOY_README, encoding="utf-8")
    (OUT / ".gitignore").write_text(".env\n__pycache__/\n", encoding="utf-8")
    leaked = [p for p in OUT.rglob("*") if p.name in FORBIDDEN]
    if leaked:
        raise SystemExit(f"Refusing: secret files found in the build: {leaked}")
    files = sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file())
    print(f"Built {OUT} ({len(files)} files, no secrets):")
    for f in files:
        print("  ", f)


if __name__ == "__main__":
    main()

"""One-command deploy to Hugging Face Spaces (always on, https).

NOTE (Dec 2026): Hugging Face now requires a PRO subscription for Docker
Spaces on cpu-basic, so this path is not free any more. The free option is
Render (see README, "Option C"). This script still works with a PRO account.

One-time setup (2 minutes):
  1. Create a free account: https://huggingface.co/join   (no credit card)
  2. Create a WRITE token:  https://huggingface.co/settings/tokens
  3. Log in on this laptop:  venv\\Scripts\\hf auth login    (paste the token)

Deploy (and re-deploy after changes):
  venv\\Scripts\\python deploy_space.py            # Space name "nexus"
  venv\\Scripts\\python deploy_space.py my-name    # custom name

What it does:
  - builds dist/hf-space/ with ONLY the app files (never .env)
  - creates the Space (Docker) under your account if it doesn't exist
  - uploads the files
  - copies LLM_PROVIDER, the API key, model names and APP_PASSWORD from your
    .env into the Space's encrypted *Secrets* (never into the code)
  - prints your permanent address
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi

import make_space

ROOT = Path(__file__).resolve().parent
SECRET_KEYS = ["LLM_PROVIDER", "GOOGLE_API_KEY", "GROQ_API_KEY", "FAST_MODEL", "SMART_MODEL", "APP_PASSWORD"]


def space_url(user: str, name: str) -> str:
    sub = re.sub(r"[^a-z0-9]+", "-", f"{user}-{name}".lower()).strip("-")
    return f"https://{sub}.hf.space"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    name = sys.argv[1] if len(sys.argv) > 1 else "nexus"
    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:
        sys.exit("Not logged in. Run:  venv\\Scripts\\hf auth login   (paste a WRITE token), then retry.")

    settings = {k: v for k, v in dotenv_values(ROOT / ".env").items() if k in SECRET_KEYS and v}
    if not settings.get("APP_PASSWORD"):
        sys.exit("Refusing to deploy publicly without APP_PASSWORD in .env (it protects your API key).")
    if settings.get("LLM_PROVIDER", "demo") != "demo" and not (settings.get("GOOGLE_API_KEY") or settings.get("GROQ_API_KEY")):
        sys.exit("No API key found in .env.")

    repo_id = f"{user}/{name}"
    url = space_url(user, name)
    print(f"Deploying to Space {repo_id} ...")
    make_space.main()
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    for key, value in settings.items():          # encrypted secrets, not files
        api.add_space_secret(repo_id, key, value)
    api.add_space_variable(repo_id, "PUBLIC_URL", url)
    print(f"Secrets set: {', '.join(settings)} (values not shown)")

    api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=str(make_space.OUT),
                      commit_message="Deploy Nexus")
    print("Uploaded. Building the app on Hugging Face (usually 3-6 minutes)...")

    for _ in range(80):                           # wait up to ~13 minutes
        stage = api.get_space_runtime(repo_id).stage
        print(f"  status: {stage}")
        if stage == "RUNNING":
            break
        if stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"):
            sys.exit(f"Build failed - open https://huggingface.co/spaces/{repo_id} and check the Logs tab.")
        time.sleep(10)

    print("\n" + "=" * 64)
    print(f"  Nexus is live 24/7:  {url}")
    print(f"  Space page:          https://huggingface.co/spaces/{repo_id}")
    print("  Open it on your phone (mobile data or Wi-Fi) and install it:")
    print("    iPhone : Safari  > Share > Add to Home Screen")
    print("    Android: Chrome  > menu (3 dots) > Install app")
    print("=" * 64)


if __name__ == "__main__":
    main()

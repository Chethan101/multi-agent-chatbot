# ✨ Nexus: Multi-Agent Intelligence

A chatbot where **a team of AI agents** works on every question. You can
watch them do it, live:

- a **Planner** reads the question. It answers simple ones itself, or plans a team.
- **1–3 Experts** are created on the fly and work **in parallel**, using live
  web search and your documents.
- a **Checker** verifies their claims.
- an **Answer** agent streams one reply with **citations**, **sources** and a
  **confidence** level.

It works for **any domain**, costs **nothing** to run (free tiers only), needs
under 500 MB, and runs on a laptop. You can install it on your phone like the
ChatGPT app.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Chethan101/multi-agent-chatbot)

- 🔗 **Live demo:** <https://nexus-zhdy.onrender.com> *(password-protected; free hosting sleeps when idle, so the first visit can take about a minute)*
- 🎬 **Demo video/GIF:** `docs/demo.gif` *(record one with ScreenToGif or OBS, both free)*

---

## What it looks like

- **ChatGPT-style app:** a dark "deep space" design with chat history, suggestion
  cards, markdown with tables and code, clickable citation chips, source cards,
  and copy buttons. It's responsive and installable as a phone app (PWA).
- **⚡ Fast by design:** greetings and simple facts come back in about **1 s**.
  Team answers start streaming within **1–2 s**, and finish in about **4–6 s**,
  verified and with sources.
- **🧬 Agent view** (a toggle): a live pipeline graph (Planner → Experts →
  Checker → Answer) with per-agent timings, the Planner's JSON plan streaming in,
  each expert "typing" in its own card, the Checker's verdict, and metrics
  (latency, LLM calls, tokens, throughput). Off by default, so normal users see
  a clean chat with a one-line "2 experts · verified by Checker · 4.2s" summary.
- **Two option chips** in the message box: 🧠 Deep check · 🧬 Agent view. The
  agent team and web search are always on. The Planner decides per question
  whether to use a team and the web.
- **＋ Attach PDF/TXT** in the message box, or drag & drop, to chat with your
  documents.
- **No keys or model names in the browser.** They stay in `.env` on the server.

## Architecture

```mermaid
flowchart TD
    U[Phone / browser PWA] -- "POST /api/chat (SSE stream)" --> S[FastAPI server.py]
    S --> P[Planner · streams]
    S -. speculative, starts at t=0 .-> W[(Web search race<br/>DDG · Brave · Yahoo · Bing · Mojeek<br/>+ Google News RSS)]
    P -->|"DIRECT: simple message"| A0[Planner's own reply<br/>1 LLM call, streamed]
    P -->|"team JSON (Pydantic)"| E[Executor · asyncio.gather]
    subgraph EX["Experts in parallel (each streams)"]
        E1[Expert 1]
        E2[Expert 2]
        E3[Expert 3]
    end
    E --> E1 & E2 & E3
    W -.-> E1 & E2 & E3
    D[(Docs · FAISS in memory)] -.-> E1 & E2 & E3
    E1 & E2 & E3 --> F{Fast or Deep?}
    F -->|"⚡ Fast (default)"| PAR[Answer streams ‖ Checker verifies in parallel]
    F -->|"🧠 Deep"| C[Checker] --> R[Flagged experts revise once] --> A[Answer streams]
    PAR --> OUT[Reply + sources + confidence + Verified badge / Checker notes]
    A --> OUT
    A0 --> OUT
```

### How it gets an answer in seconds

The old version waited for each agent in turn and showed nothing until the end,
which took 10–18 s. The new version:

1. **Streams every token** (Server-Sent Events) and shows the agents working
   from the first second.
2. **The Planner answers simple messages itself**: `DIRECT` on the first line,
   then the reply streams straight to the user. That's 1 LLM call, about 1 s.
3. **Starts the web search speculatively** while the Planner is still thinking.
4. **Races 5 free search engines plus Google News**: the first good result wins,
   with a hard 3.5 s deadline.
5. **⚡ Fast mode**: the Answer agent streams *while* the Checker verifies the
   same expert answers in parallel. The verdict appears as a **Verified** badge,
   or as **Checker notes** that also lower the confidence. **🧠 Deep mode** keeps
   the strict review → revise → answer loop.
6. **Keeps model connections warm**: model clients are shared and pre-warmed
   when the server starts, which saved about 3–5 s on the first call.
7. **Tight output budgets**: experts write about 120 words, and the final
   answer about 250 unless the user asks for more.

**Measured** with Gemini `gemini-3.5-flash-lite` on the free tier, over Wi-Fi.
These are single runs; free-tier latency varies:

| Question | Path | First words | Done |
|---|---|---|---|
| "hello" | Planner answers directly | 0.7 s | 0.8 s |
| "What is the capital of Japan?" | Planner answers directly | 0.9 s | 0.9 s |
| "Compare renting vs buying a home…" | 2 experts + web, Checker in parallel | experts 1.5 s, answer 3.6 s | 4.2 s (verified, 3 sources) |
| "Who was the first streamer to finish GTA 6?" | expert + live web/news | expert 2.9 s, answer 4.7 s | 5.3 s (verified, 3 sources) |

With a free **Groq** key (`LLM_PROVIDER=groq`) each call is usually several
times faster than Gemini's free tier.

## How the agents work

| Agent | File | What it does |
|---|---|---|
| Planner | `agents/planner.py` | Streams either `DIRECT\n<reply>` (simple messages: it answers itself) or `{"mode":"team","experts":[{name, instruction, tools}]}`, which is validated with Pydantic. Time-sensitive questions must go to an expert with `web`. If the JSON is invalid, it falls back to one **General Expert**. |
| Executor | `agents/executor.py` | Creates the experts on the fly (same LLM, different instructions), runs their tools (`web`, `docs`), and runs them in parallel with `asyncio.gather`. Each expert streams its tokens. |
| Checker | `agents/checker.py` | Checks for errors, gaps, contradictions and unsupported claims, against the same evidence the experts saw. Returns `{approved, issues}`. Fast mode: runs in parallel with the answer. Deep mode: flagged experts revise once. |
| Answer | `agents/answer.py` | Merges the expert answers and the evidence into one streamed reply, with `[n]` citations, a source list and **Confidence: High/Medium/Low**. |
| Orchestrator | `agents/pipeline.py` | Wires the steps together (fast/deep) and emits live events. You can run it from the terminal too. |

- **Prompt-injection safety:** web and document text is wrapped in `<data>` tags,
  and agents are told to treat it as information only.
- **Freshness:** every call includes today's date. Fetched evidence beats the
  model's possibly outdated memory.

## Project structure

```
server.py                  FastAPI backend: SSE agent streaming, uploads, QR, serves the app
web/                       the app (plain HTML/CSS/JS, no build step) - installable PWA
  index.html styles.css app.js manifest.webmanifest sw.js
  icons/  make_icons.py    app icons (generated with pure Python)
llm.py                     provider registry, streaming client, retries, demo model, warm-up
rag.py                     PDF/TXT -> chunks (800/100) -> embeddings -> FAISS (in memory)
tools.py                   web search race + Google News, doc search, numbered sources
agents/                    prompts, planner, executor, checker, answer, pipeline
eval/                      20 questions + single vs multi-agent evaluation (LLM-as-judge)
app.py                     optional Streamlit version (for Streamlit Community Cloud)
start-nexus.bat            double-click launcher (Windows, Wi-Fi)
start-public.bat public.py internet access via a free Cloudflare quick tunnel
Dockerfile render.yaml     container + Render blueprint (free hosting, key as a secret)
make_space.py              builds dist/deploy/: a clean upload folder with no secrets
deploy-online.bat deploy_space.py   one-command deploy to Hugging Face Spaces (needs HF PRO since 2026)
requirements.txt  .env.example  .streamlit/  .gitignore
```

## Setup

You need Python 3.12+. It was tested on Python 3.14 on Windows.

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # macOS/Linux: cp .env.example .env
```

Put **one** free key in `.env`. It stays on the server and is never sent to the
browser:

```ini
LLM_PROVIDER=google_genai        # or groq (faster), or demo (no key, offline)
GOOGLE_API_KEY=...               # https://aistudio.google.com/apikey
# GROQ_API_KEY=...               # https://console.groq.com/keys
```

## Run on your laptop and your phone

```bash
python server.py                 # or double-click start-nexus.bat
```

The server prints two addresses and a QR code:

```
On this laptop : http://127.0.0.1:8000
On your phone  : http://192.168.x.x:8000   (same Wi-Fi)
```

1. Connect your phone to the **same Wi-Fi** as the laptop.
2. Open the phone address, or scan the QR code (also under **Open on your phone**
   in the sidebar).
3. Install it as an app:
   - **iPhone (Safari):** Share → **Add to Home Screen**. It opens full-screen
     like a native app.
   - **Android (Chrome):** ⋮ → **Add to Home screen**. Chrome only allows a
     full "install" over https; for that, use a tunnel (see Future improvements).

If the phone can't connect:
- Check that Windows Firewall allows **Python** (an "Allow access" popup appears
  the first time).
- Or set the Wi-Fi network to **Private** (Settings → Network → Wi-Fi → your
  network → *Private*).

**Anyone on the same Wi-Fi can use the app.** Set `APP_PASSWORD` in `.env` to
make it private.

Other ways to run it:

```bash
python -m agents.pipeline "Compare solar vs wind for a village" --web   # terminal, fast mode
python -m agents.pipeline "..." --deep                                  # deep mode
python eval/run_eval.py --limit 5 --delay 4 --web                       # evaluation
streamlit run app.py                                                    # Streamlit version
```

## Evaluation

`eval/run_eval.py` runs the 20 questions in both modes (single agent vs the
multi-agent team; add `--deep` or `--web`) and asks an LLM judge for a 1–5
score. It saves `eval/results.csv` and prints this table:

| Mode | Questions | Avg score (1-5) | Avg LLM calls | Avg time (s) | Avg tokens |
|---|---|---|---|---|---|
| single | 20 | _tbd_ | _tbd_ | _tbd_ | _tbd_ |
| multi | 20 | _tbd_ | _tbd_ | _tbd_ | _tbd_ |

*Run it with your key and paste the real numbers here. Demo-mode scores are
placeholders.*

## Use it from anywhere (mobile data or any Wi-Fi)

All three options below are free. **Set `APP_PASSWORD` in `.env` (or in Secrets)
first**: a public link plus your API key without a password means strangers
can use up your quota.

| Option | Works when | Address | How |
|---|---|---|---|
| **A. Laptop + Wi-Fi** | phone on the same Wi-Fi | `http://192.168.x.x:8000` | `start-nexus.bat` |
| **B. Laptop + tunnel** | anywhere, while the laptop is on | `https://<random>.trycloudflare.com` (new each start) | install `cloudflared` once (`winget install --id Cloudflare.cloudflared`), then run `start-public.bat` |
| **C. Render (free web service)** | anywhere, laptop off | `https://nexus-xxxx.onrender.com` (permanent) | see below |

### Option C: host it for free on Render (laptop can be off)

Render's free plan (750 hours a month) is enough for one app running all
month. Most 2026 sources say it needs no credit card, but check when you sign
up. Deployment goes through a GitHub repository, and you can upload files on
the website, with no git commands.

1. On your laptop, run `python make_space.py`. It builds `dist/deploy/` with
   only the app files and `render.yaml`: **no `.env`, no key**.
2. On GitHub (free account), click **New repository** → name it `nexus` →
   **Public** → **Create**. Then click **uploading an existing file**, drag in
   *everything inside* `dist/deploy/`, and click **Commit changes**.
3. On <https://render.com>, sign up with GitHub. Then **New +** → **Blueprint**
   → select the `nexus` repo. When asked, enter `GOOGLE_API_KEY` (your key)
   and `APP_PASSWORD` (a password) → **Deploy Blueprint**.
4. The first build takes about 5–8 min. Your app is at the
   `https://nexus-xxxx.onrender.com` address shown on the Render dashboard.

**Sleeping:** free Render services sleep after 15 minutes without visitors, and
the next visit takes up to about a minute to wake. To keep it awake, a free
monitor such as <https://cron-job.org> can open `https://<your-app>/api/info`
every 10 minutes. 750 free hours covers one app running all month.

To update the online app, upload the changed files to the GitHub repo again.
Render redeploys automatically.

*Hugging Face Spaces (`deploy-online.bat`, `deploy_space.py`) also works, but
since 2026 Docker Spaces need a **PRO** subscription. Only static Spaces are free.*

### Install it on your phone (like the ChatGPT app)

Open the **https** address (option B or C) on your phone. You'll see the lock
screen; enter the password. Then:
- **iPhone (Safari):** Share → **Add to Home Screen** → Add.
- **Android (Chrome):** ⋮ → **Install app** (or **Add to Home screen**) → Install.

It opens full-screen with the Nexus icon, and remembers the password and your chats.

### Streamlit Community Cloud (alternative)

Push to GitHub (no secrets), deploy `app.py` on <https://share.streamlit.io>,
and add the key under Secrets. This is the simpler Streamlit UI, not the PWA.

## Limitations

- **Free-tier speed varies.** Gemini's free tier sometimes returns "busy" (503).
  The app retries with backoff, then falls back to a clearly labeled sample reply.
- **Free web search is best-effort.** The engine race and the news feed can
  both come back empty. Experts then say they can't confirm, instead of guessing.
- **Experts get one round of tools** (assigned by the Planner). They don't run
  an open-ended tool loop.
- **Groq has no embedding API.** With Groq (and in demo mode), document search
  uses keyword-style hashing embeddings.
- **Chats are saved in the browser** (localStorage). Uploaded documents live
  in server memory and are lost on restart.
- **Token counts are approximate.** The LLM judge shares a model family with
  what it judges, so its scores are biased.
- **The server shares one free quota.** Everyone on the Wi-Fi uses the owner's key.

## Future improvements

- An https tunnel or hosting for full PWA install on Android and offline caching.
- A real tool-calling loop per expert (search → read page → search again).
- A per-user chat history store, and persistent document indexes.
- More providers (OpenAI, Anthropic: one line each in `PROVIDERS`).
- Answer caching for repeated questions, and a different-family LLM judge.

## Decisions

These are choices I made where the spec left room, or where the plan changed
on request.

1. **Tools are assigned by the Planner, not chosen by a tool-calling loop.**
   This keeps the number of LLM calls predictable on free tiers, and it works
   with every provider and with demo mode.
2. **Groq and demo mode use local hashing embeddings** (numpy, no download),
   because Groq has no free embedding API. Gemini uses `gemini-embedding-001`.
3. **Keys and models are backend-only.** The browser never sees or edits them.
   Error details go to the server log, and users see a friendly message.
   `APP_PASSWORD` optionally locks the app (header `X-App-Password`).
4. **Provider classes are loaded from a dotted path**, so adding a provider is
   one line.
5. **Blocking SDK calls run in threads** (`asyncio.to_thread`). Their tokens are
   handed to the event loop with `call_soon_threadsafe`, which gives true
   parallel streaming.
6. **Non-recoverable provider errors switch to demo mode**, with the API key
   redacted from the logged reason. Rate limits, 503 overloads and timeouts are
   retried 3 times first, waiting 1.5 s, 3 s, then 6 s.
7. **If the Checker's JSON is invalid, the answers are approved** (fail open),
   so a formatting slip never blocks a reply.
8. **The single-agent baseline gets the same tools** (docs and web), so the
   comparison with the team is fair. It's available in the evaluation, the
   terminal (`--single`) and the API (`"team": false`), but not as a button in
   the app: the team and web search are always on there, and the Planner
   decides when to use them (removed on request).
9. **Web search is off in demo mode**, to keep demo mode fully offline.
10. **Rebuilt as FastAPI plus a plain-JS PWA instead of Streamlit** (on request).
    This was needed for token streaming, a native-app feel and phone install.
    There's no npm or build step, and Markdown is rendered by a small built-in,
    HTML-escaping renderer. The Streamlit `app.py` is kept for Streamlit Cloud.
11. **Confidence**: the Answer agent writes a `Confidence:` line, which the app
    parses out. In fast mode, Checker issues lower it by one level.
12. **Default model**: `gemini-3.5-flash-lite` for both slots, with
    `thinking_level=low`. `gemini-3.5-flash` was often overloaded on the free
    tier, and the 2.5 models are retired. Override with `FAST_MODEL` and
    `SMART_MODEL`.
13. **The Planner's `DIRECT` protocol**: plain text for simple replies, so they
    can stream instantly; JSON (Pydantic) for team plans. Routing examples in
    the prompt keep comparisons and plans on the team path.
14. **Freshness over memory.** Every call includes the date. Time-sensitive
    questions must use web search. The Checker and Answer agents see the same
    fetched evidence, and are told it beats their memory.
15. **⚡ Fast mode is the default** (Checker in parallel with the Answer agent).
    The original spec's strict "revise before answering" loop is **🧠 Deep mode**.
16. **The search strategy is a race**: the `ddgs` engines in parallel, plus
    Google News RSS (dated headlines) for recent events. Individually the free
    engines were too flaky from one IP.
17. **Chats live in the browser** (localStorage, last 30). The server is
    stateless apart from uploaded documents, kept per conversation in memory.
18. **Documents reach every path.** When a chat has files, the best excerpts are
    searched *before* the Planner runs (no LLM call), so even a one-call direct
    answer can use and cite them. In team mode, every expert gets the `docs`
    tool if the Planner forgot to assign it.

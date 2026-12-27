"""Nexus backend: FastAPI + live agent streaming (Server-Sent Events) + PWA frontend.

Run:   python server.py            (then open the printed URL on your phone)
       python server.py --port 9000

- The LLM provider, API key and model names stay on this machine (.env).
  The browser never receives them.
- /api/chat streams every agent event live: planner tokens, each expert's
  tokens, checker verdict, answer tokens, timings, then a final summary.
- The frontend in web/ is a Progressive Web App: on a phone you can
  "Add to Home Screen" and it opens full-screen like a native chat app.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import mimetypes
import os
import socket
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents.executor import ToolContext
from agents.pipeline import run_multi_agent, run_single_agent
from factcheck import check_answer, load_judge
from llm import LLMClient, get_setting, load_config, warm_up
from rag import build_index
from tools import get_ready

APP_NAME = "Nexus"
APP_VERSION = "1.5.0"               # shown by /api/info, to check which build is live
INDIA = 330                       # its clock, in minutes ahead of UTC
WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_SESSIONS = 50                 # in-memory document sessions (oldest dropped)
MAX_FILE_BYTES = 10 * 1024 * 1024 # 10 MB per uploaded file
HISTORY_LIMIT = 6                 # messages of memory passed to the agents

log = logging.getLogger("nexus")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Windows sometimes maps .js to text/plain; make the types explicit.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("image/svg+xml", ".svg")
mimetypes.add_type("font/woff2", ".woff2")

SESSIONS: "OrderedDict[str, dict]" = OrderedDict()   # session_id -> {"docs": {}, "index": ...}


# ------------------------------------------------------------------ helpers --
def lan_ip() -> str:
    """This laptop's address on the Wi-Fi (no packets are actually sent)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def port() -> int:
    if "--port" in sys.argv:
        return int(sys.argv[sys.argv.index("--port") + 1])
    return int(os.getenv("PORT", "8000"))


def lan_url() -> str:
    return f"http://{lan_ip()}:{port()}"


def check_password(request: Request) -> None:
    """Optional APP_PASSWORD: anyone on the Wi-Fi could otherwise use the key."""
    password = get_setting("APP_PASSWORD")
    if password and not hmac.compare_digest(request.headers.get("x-app-password", ""), password):
        raise HTTPException(status_code=401, detail="password required")


def session(session_id: str) -> dict:
    """Get (or create) the document session for one conversation."""
    sid = (session_id or "default")[:64]
    if sid not in SESSIONS:
        SESSIONS[sid] = {"docs": {}, "index": None}
        while len(SESSIONS) > MAX_SESSIONS:
            SESSIONS.popitem(last=False)
    SESSIONS.move_to_end(sid)
    return SESSIONS[sid]


def serialize(event: str, data: dict, started: float) -> dict:
    """Turn a pipeline event into small JSON for the browser."""
    out: dict = {"type": event, "t": round((time.time() - started) * 1000)}
    if "plan" in data:
        plan = data["plan"]
        out.update(mode=plan.mode, fallback=data.get("fallback", False),
                   experts=[e.model_dump() for e in plan.experts])
    elif "result" in data:
        out.update(name=data["result"].spec.name, text=data["result"].answer)
    elif "review" in data:
        review = data["review"]
        out.update(approved=review.approved, issues=[i.model_dump() for i in review.issues])
    elif "experts" in data:
        out["experts"] = [e.model_dump() for e in data["experts"]]
    elif "answer" in data:
        pass  # the full answer is sent once, in the "final" event
    else:
        out.update({k: v for k, v in data.items() if isinstance(v, (str, int, float, bool, list))})
    return out


# ---------------------------------------------------------------------- app --
@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Enough threads: a slow AI model can block one for many seconds after another has taken over.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=40))

    async def warm():
        try:
            label = await warm_up(load_config())
            log.info("LLM ready (%s)", "demo mode" if label == "demo" else "connected")
            if label != "demo":
                await asyncio.to_thread(get_ready)      # the search clients
                await asyncio.to_thread(load_judge)     # the fact-check model, ready before the first question
        except Exception as error:  # never block startup
            log.warning("warm-up failed: %s", type(error).__name__)
    asyncio.create_task(warm())
    yield


app = FastAPI(title=APP_NAME, docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict] = []
    session_id: str = ""
    web: bool = True
    team: bool = True
    deep: bool = False
    utc_offset: int = Field(default=INDIA, ge=-840, le=840)  # user's clock: minutes ahead of UTC


def public_url() -> str:
    """Internet address: PUBLIC_URL from .env/secrets, or the one Render provides."""
    return (get_setting("PUBLIC_URL") or os.getenv("RENDER_EXTERNAL_URL", "")).rstrip("/")


@app.get("/api/info")
async def info() -> dict:
    """Public info for the UI. Deliberately no provider, model or key details."""
    config = load_config()
    return {"name": APP_NAME, "version": APP_VERSION, "demo": LLMClient(config).demo,
            "password": bool(get_setting("APP_PASSWORD")),
            "lan_url": lan_url(), "public_url": public_url()}


@app.get("/api/check")
async def check(request: Request) -> dict:
    """Lets the lock screen verify a password before saving it."""
    check_password(request)
    return {"ok": True}


@app.get("/api/qr.svg")
async def qr_svg(url: str = "") -> Response:
    """QR code of the app's address, so a phone can open it by scanning."""
    import qrcode
    import qrcode.image.svg
    if not (url.startswith(("http://", "https://")) and len(url) < 200):
        url = public_url() or lan_url()
    img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, box_size=12, border=2)
    return Response(img.to_string(encoding="unicode"), media_type="image/svg+xml")


@app.post("/api/upload")
async def upload(request: Request, session_id: str = Form(""),
                 files: list[UploadFile] = File(...)) -> dict:
    check_password(request)
    sess = session(session_id)
    added = []
    for f in files:
        name = Path(f.filename or "file.txt").name
        data = await f.read()
        if not name.lower().endswith((".pdf", ".txt")) or len(data) > MAX_FILE_BYTES:
            continue
        sess["docs"][name] = data
        added.append(name)
    if not added:
        raise HTTPException(status_code=400, detail="Only PDF/TXT files up to 10 MB.")
    index, note = await asyncio.to_thread(build_index, list(sess["docs"].items()),
                                          LLMClient(load_config()).embeddings())
    sess["index"] = index
    return {"ok": index is not None, "files": list(sess["docs"]), "added": added,
            "note": note if index is None else ""}


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request) -> StreamingResponse:
    """Run the agents and stream their events as Server-Sent Events."""
    check_password(request)
    started = time.time()
    queue: asyncio.Queue = asyncio.Queue()
    history = [{"role": m.get("role") if m.get("role") in ("user", "assistant") else "user",
                "content": str(m.get("content", ""))[:2000]} for m in req.history[-HISTORY_LIMIT:]]

    first_words = 0.0

    def emit(event: str, **data) -> None:
        nonlocal first_words
        if event == "answer_token" and not first_words:
            first_words = time.time() - started
        queue.put_nowait(serialize(event, data, started))

    async def run() -> None:
        try:
            client = LLMClient(load_config(), utc_offset=req.utc_offset)
            ctx = ToolContext(doc_index=session(req.session_id)["index"],
                              web_enabled=req.web and not client.demo,
                              region="IN" if req.utc_offset == INDIA else "US")
            runner = run_multi_agent if req.team else run_single_agent
            result = await runner(client, req.message.strip(), history, ctx, emit, fast=not req.deep)
            for warning in result.warnings:
                log.warning(warning)  # already key-redacted; server log only
            a = result.answer
            log.info("answer (%s): first words %.1fs, complete %.1fs, %d AI calls", result.mode, first_words,
                     time.time() - started, result.stats.llm_calls)
            queue.put_nowait({
                "type": "final", "t": round((time.time() - started) * 1000),
                "text": a.text, "confidence": a.confidence, "sources": a.source_list,
                "verified": a.verified, "notes": a.notes, "mode": result.mode,
                "calls": result.stats.llm_calls, "tokens": result.stats.approx_tokens,
                "busy": bool(result.warnings), "demo": client.demo})
            if not client.demo and not result.warnings:   # the answer is on screen: now check its facts
                await check_answer(client, a, ctx, emit)
        except Exception:  # noqa: BLE001
            log.exception("chat failed")
            queue.put_nowait({"type": "error", "message": "Something went wrong. Please try again."})
        finally:
            queue.put_nowait(None)

    task = asyncio.create_task(run())

    async def stream():
        try:
            while (item := await queue.get()) is not None:
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        finally:
            if not task.done():
                task.cancel()  # browser pressed "stop" or went away

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.exception_handler(HTTPException)
async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


class WebFiles(StaticFiles):
    """The page and its files. Browsers have to ask whether a file has changed:
    without this header, phones showed the old page for days after an update."""

    def file_response(self, full_path, *args, **kwargs) -> Response:
        response = super().file_response(full_path, *args, **kwargs)
        is_font = str(full_path).endswith(".woff2")      # fonts never change, so they need no question
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable" if is_font else "no-cache"
        return response


app.mount("/", WebFiles(directory=WEB_DIR, html=True), name="web")


# ---------------------------------------------------------------- entry ---
def banner() -> None:
    url = lan_url()
    print("\n" + "=" * 60)
    print(f"  {APP_NAME} is running")
    print(f"  On this laptop : http://127.0.0.1:{port()}")
    print(f"  On your phone  : {url}   (same Wi-Fi)")
    if public_url():
        print(f"  On the internet: {public_url()}")
    print("=" * 60)
    if public_url():
        return  # public.py prints the QR code for the internet address
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.print_ascii(invert=True)
    except Exception:
        pass
    print("Scan the QR code with your phone camera, then 'Add to Home Screen'.\n")


if __name__ == "__main__":
    import uvicorn
    sys.stdout.reconfigure(encoding="utf-8")
    banner()
    uvicorn.run(app, host="0.0.0.0", port=port(), log_level="warning")

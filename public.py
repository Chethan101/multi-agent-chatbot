"""Open Nexus to the internet with a free Cloudflare quick tunnel.

Run via start-public.bat (or:  python public.py [path-to-cloudflared]).
1. starts `cloudflared tunnel --url http://127.0.0.1:8000`
2. reads the public https://....trycloudflare.com address it prints
3. starts server.py with PUBLIC_URL set, and prints a QR code for your phone
Close the window (or Ctrl+C) to take the app offline again.

Note: the quick-tunnel address changes every time you start it. For a
permanent address that works even when the laptop is off, see
"Host it for free (always on)" in the README.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time

PORT = 8000
URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def start_tunnel(cloudflared: str) -> tuple[subprocess.Popen, str]:
    proc = subprocess.Popen([cloudflared, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    deadline = time.time() + 40
    for line in proc.stdout:  # cloudflared prints the address in its log
        match = URL_RE.search(line)
        if match:
            # keep draining the log in the background so the pipe never fills up
            threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()
            return proc, match.group(0)
        if time.time() > deadline:
            break
    proc.kill()
    sys.exit("Could not open a tunnel (no internet, or Cloudflare is busy). Try again.")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cloudflared = sys.argv[1] if len(sys.argv) > 1 else "cloudflared"
    print("Opening a secure tunnel...")
    tunnel, url = start_tunnel(cloudflared)
    server = subprocess.Popen([sys.executable, "server.py", "--port", str(PORT)],
                              env={**os.environ, "PUBLIC_URL": url})
    time.sleep(3)
    print("\n" + "=" * 64)
    print("  Nexus is ONLINE - works on mobile data and any Wi-Fi:")
    print(f"     {url}")
    print("  Password protected (APP_PASSWORD in .env).")
    print("  The address changes each time you start this. Keep this window open.")
    print("=" * 64)
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.print_ascii(invert=True)
    except Exception:
        pass
    print("Scan with your phone camera, then install: Safari > Share > Add to Home Screen,")
    print("or Chrome > menu > Install app.\n")
    try:
        server.wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.terminate()
        tunnel.terminate()


if __name__ == "__main__":
    main()

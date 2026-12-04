"""
One-command launcher for the LLM PTQ Studio Web Frontend.

Usage:
    python launch_ui.py
    python launch_ui.py --port 8080 --no-browser
"""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="Launch LLM PTQ Studio Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"\n  LLM PTQ Studio running at: {url}\n")

    if not args.no_browser:
        def _open():
            time.sleep(1.2)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run("llm_ptq.web.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()

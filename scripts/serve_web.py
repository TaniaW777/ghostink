"""Local preview of the Ghostink browser demo.

Usage (from the repository root):
    python scripts/serve_web.py
    python scripts/serve_web.py --port 8001

The script copies ``assets/`` (logos, icons, illustrations) into ``web/assets/``, replacing the
previous copy (``web/assets/`` is ignored by Git, GitHub Pages gets the same copy from its
workflow), then serves ``web/`` on http://127.0.0.1:8000 with the standard library only. The server
listens on 127.0.0.1 alone, sends no-store caching headers so a reload always shows the current
files, and stops on Ctrl+C or when its process is terminated.
"""

from __future__ import annotations

import argparse
import functools
import shutil
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets"
WEB_DIR = ROOT / "web"
WEB_ASSETS_DIR = WEB_DIR / "assets"
HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MIME_TYPES = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".css": "text/css",
    ".html": "text/html",
}


def copy_assets() -> None:
    """Replace ``web/assets/`` with a fresh copy of ``assets/``."""
    if not ASSETS_DIR.is_dir():
        raise FileNotFoundError(f"No assets folder at {ASSETS_DIR}.")
    if WEB_ASSETS_DIR.exists():
        # Only the generated copy inside web/ is ever removed.
        if WEB_ASSETS_DIR.resolve().parent != WEB_DIR.resolve():
            raise RuntimeError(f"Refusing to remove {WEB_ASSETS_DIR}: not inside {WEB_DIR}.")
        shutil.rmtree(WEB_ASSETS_DIR)
    shutil.copytree(ASSETS_DIR, WEB_ASSETS_DIR)


class Handler(SimpleHTTPRequestHandler):
    """Static files of ``web/`` with explicit media types and no caching."""

    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, **MIME_TYPES}

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the Ghostink browser demo on 127.0.0.1.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})")
    args = parser.parse_args(argv)

    copy_assets()
    handler = functools.partial(Handler, directory=str(WEB_DIR))
    with ThreadingHTTPServer((HOST, args.port), handler) as server:
        print(f"Serving {WEB_DIR} on http://{HOST}:{args.port}/ (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    print("Server stopped.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

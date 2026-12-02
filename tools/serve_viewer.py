"""Serve the interactive viewer over HTTP and open it in a browser.

The viewer uses ES modules and ``fetch`` for the generated JSON, so it cannot
be opened directly from ``file://``.  This tiny static server fixes that.

Usage
-----
    python tools/serve_viewer.py
    python tools/serve_viewer.py --port 8001 --no-open
    python tools/serve_viewer.py --root docs --port 8001   # test a Pages export
"""

from __future__ import annotations

import argparse
import functools
import http.server
import threading
import webbrowser
from pathlib import Path


VIEWER_DIR = Path(__file__).resolve().parents[1] / "viewer"
ROOT_DIR = Path(__file__).resolve().parents[1]


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:  # noqa: D401
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def log_message(self, fmt: str, *args) -> None:  # quiet-ish
        print(f"[viewer] {self.address_string()} {fmt % args}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument(
        "--root",
        default=None,
        help="folder to serve (default: viewer/); relative paths resolve from the repo root",
    )
    args = ap.parse_args()

    serve_dir = Path(args.root) if args.root else VIEWER_DIR
    if not serve_dir.is_absolute():
        serve_dir = (ROOT_DIR / serve_dir).resolve()

    if not (serve_dir / "data" / "index.json").exists():
        if args.root:
            print(
                f"Warning: {serve_dir / 'data' / 'index.json'} not found. "
                "Open the folder that contains the viewer (or a subpath of it)."
            )
        else:
            print(
                "Viewer data not found. Run `python tools/build_viewer.py` first "
                f"(expected {serve_dir / 'data' / 'index.json'})."
            )
            return 1

    handler = functools.partial(Handler, directory=str(serve_dir))
    httpd = http.server.ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Serving {serve_dir} at {url}  (Ctrl+C to stop)")

    if not args.no_open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

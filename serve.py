#!/usr/bin/env python3
"""Serve CNN lab (TensorFlow.js in browser — use http:// not file://)."""

from __future__ import annotations

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"
HOST = "127.0.0.1"
PORT = 8792


class QuietHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        print(fmt % args)


def main() -> None:
    srv = ThreadingHTTPServer((HOST, PORT), QuietHandler)
    print(f"CNN convolution lab — http://{HOST}:{PORT}/")
    print("Loads TensorFlow.js from CDN.")
    print("Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
        srv.server_close()


if __name__ == "__main__":
    main()

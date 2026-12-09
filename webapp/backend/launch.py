"""Run a single Explorer server with optional safe in-place restart."""

import argparse
import os
import sys

import uvicorn

from .app.main import app, server_control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = uvicorn.Server(uvicorn.Config(
        app, host=args.host, port=args.port, workers=1, proxy_headers=False,
    ))
    if args.host == "127.0.0.1" and 0 < args.port <= 65535:
        def request_shutdown():
            server.should_exit = True
        server_control.request_shutdown = request_shutdown
    server.run()
    if server_control.restarting:
        # Only the original trusted command is reused, never data from the web request.
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


if __name__ == "__main__":
    main()

"""Local-only, single-process Explorer server controls."""

import secrets
import threading
import time

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.background import BackgroundTask


class ServerControl:
    def __init__(self):
        self.started = time.monotonic()
        self.server_id = secrets.token_hex(12)
        self.token = secrets.token_urlsafe(32)
        self.request_shutdown = None
        self.restarting = False
        self.cleaning = False
        self.in_flight = 0
        self.lock = threading.Lock()

    def authorize(self, request: Request, *, write=False):
        peer = request.client
        bound = request.scope.get("server")
        host = request.headers.get("host", "").lower()
        port = bound[1] if bound else None
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            allowed.update({"127.0.0.1", "localhost"})
        origin = request.headers.get("origin")
        if (not peer or peer.host != "127.0.0.1" or host not in allowed
                or request.headers.get("sec-fetch-site") not in (None, "none", "same-origin")
                or ((write or origin is not None) and origin != f"http://{host}")):
            raise HTTPException(403, "Open Server from the local Explorer.")
        if write and request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            raise HTTPException(415, "Server actions require a JSON request.")

    def blocker(self, active, *, restart=False):
        if restart and not self.request_shutdown:
            return "Start Explorer with the local launcher to enable restart."
        if self.restarting:
            return "Server is restarting."
        if self.cleaning:
            return "Explorer is clearing its cache."
        if active:
            return "Wait for active jobs to finish, or stop them with × in the progress controls."
        if self.in_flight:
            return "The server is saving work or handling a request. Try again in a moment."
        return None

    def status(self, request, summary):
        self.authorize(request)
        with self.lock:
            stats = summary()
            blocker = self.blocker(stats["active_jobs"], restart=True)
            cleanup_blocker = self.blocker(stats["active_jobs"])
            payload = {
                **stats, "server_id": self.server_id,
                "uptime_seconds": int(time.monotonic() - self.started),
                "restart_allowed": blocker is None, "restart_blocker": blocker,
                "restart_token": self.token if blocker is None else None,
                "cleanup_allowed": cleanup_blocker is None, "cleanup_blocker": cleanup_blocker,
                "cleanup_token": self.token if cleanup_blocker is None else None,
            }
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    def require_token(self, token):
        if (not isinstance(token, str)
                or not token.isascii() or not secrets.compare_digest(token, self.token)):
            raise HTTPException(403, "Refresh the Server card and try again.")

    def restart(self, request, body, summary):
        self.authorize(request, write=True)
        self.require_token(body.get("token") if set(body) == {"token"} else None)
        with self.lock:
            blocker = self.blocker(summary()["active_jobs"], restart=True)
            if blocker:
                raise HTTPException(409, blocker)
            self.restarting = True
        return JSONResponse({"restarting": True}, status_code=202,
                            headers={"Cache-Control": "no-store"},
                            background=BackgroundTask(self.request_shutdown))

    def cleanup(self, request, body, summary, run_cleanup):
        self.authorize(request, write=True)
        self.require_token(body.get("token"))
        if set(body) != {"token", "remove_embeddings"} or type(body["remove_embeddings"]) is not bool:
            raise HTTPException(400, "Choose whether to remove saved embeddings.")
        with self.lock:
            stats = summary()
            blocker = self.blocker(stats["active_jobs"])
            if blocker:
                raise HTTPException(409, blocker)
            self.cleaning = True
        try:
            return JSONResponse(run_cleanup(body["remove_embeddings"]),
                                headers={"Cache-Control": "no-store"})
        finally:
            with self.lock:
                self.cleaning = False


class RestartGuard:
    """Block competing API requests during local server maintenance."""

    def __init__(self, app, *, control):
        self.app = app
        self.control = control

    async def __call__(self, scope, receive, send):
        method, path = scope.get("method"), scope.get("path", "")
        if (scope["type"] != "http" or method == "OPTIONS" or not path.startswith("/api/")
                or path.rstrip("/") in {"/api/server/restart", "/api/server/status", "/api/server/cache"}):
            await self.app(scope, receive, send)
            return
        with self.control.lock:
            busy = ("Server is restarting." if self.control.restarting else
                    "Explorer is clearing its cache." if self.control.cleaning else None)
            if not busy:
                self.control.in_flight += 1
        if busy:
            await JSONResponse({"detail": busy}, status_code=503)(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            with self.control.lock:
                self.control.in_flight -= 1

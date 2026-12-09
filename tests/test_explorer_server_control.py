"""Regression tests for the Explorer's local restart controls."""

import asyncio
import json
import unittest

from fastapi import HTTPException, Request

from webapp.backend.app.server_control import RestartGuard, ServerControl


def request(*, origin=None, method="GET", path="/api/server/status"):
    headers = [(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")]
    if origin is not None:
        headers.append((b"origin", origin.encode()))
    return Request({"type": "http", "method": method, "path": path, "headers": headers,
                    "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8000)})


class ServerControlTests(unittest.TestCase):
    def setUp(self):
        self.control = ServerControl()
        self.shutdown_calls = []
        self.control.request_shutdown = lambda: self.shutdown_calls.append(True)
        self.restart = request(origin="http://127.0.0.1:8000", method="POST", path="/api/server/restart")
        self.payload = {"token": self.control.token}

    def test_busy_server_refuses_restart(self):
        summary = lambda: {"active_jobs": 1}
        status = json.loads(self.control.status(request(), summary).body)
        self.assertFalse(status["restart_allowed"])
        self.assertIsNone(status["restart_token"])
        with self.assertRaises(HTTPException) as error:
            self.control.restart(self.restart, self.payload, summary)
        self.assertEqual(error.exception.status_code, 409)
        self.assertFalse(self.control.restarting)
        self.assertEqual(self.shutdown_calls, [])

    def test_restart_requires_same_origin_and_current_token(self):
        summary = lambda: {"active_jobs": 0}
        with self.assertRaises(HTTPException) as missing_origin:
            self.control.restart(request(method="POST"), self.payload, summary)
        self.assertEqual(missing_origin.exception.status_code, 403)
        with self.assertRaises(HTTPException) as stale_token:
            self.control.restart(self.restart, {"token": "stale"}, summary)
        self.assertEqual(stale_token.exception.status_code, 403)

    def test_restart_drains_without_accepting_new_work(self):
        summary = lambda: {"active_jobs": 0}
        self.control.in_flight = 1
        with self.assertRaises(HTTPException) as busy:
            self.control.restart(self.restart, self.payload, summary)
        self.assertEqual(busy.exception.status_code, 409)
        self.control.in_flight = 0
        response = self.control.restart(self.restart, self.payload, summary)
        self.assertEqual(response.status_code, 202)
        self.assertTrue(self.control.restarting)

        async def test_guard():
            async def app(*args):
                self.fail("A new write entered while restarting.")
            messages = []

            async def send(message):
                messages.append(message)

            guard = RestartGuard(app, control=self.control)
            await guard({"type": "http", "method": "POST", "path": "/api/datasets"}, None, send)
            self.assertEqual(messages[0]["status"], 503)
            await response.background()

        asyncio.run(test_guard())
        self.assertEqual(self.shutdown_calls, [True])


if __name__ == "__main__":
    unittest.main()

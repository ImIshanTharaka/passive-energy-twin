"""limits.py - keeps one user from sending too much: the size of a question and the number of questions per minute."""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque

from fastapi import Request


class TooMany(RuntimeError):
    def __init__(self, seconds: int):
        super().__init__(seconds)
        self.seconds = seconds


class RateLimit:
    """At most `per_minute` questions of one user in any 60 seconds. Kept in memory only; 0 = no limit."""

    def __init__(self, per_minute: int, behind_proxy: bool, clock=time.monotonic):
        self.per_minute, self.behind_proxy, self.clock = per_minute, behind_proxy, clock
        self._seen: dict[str, deque] = defaultdict(deque)

    def user(self, request: Request) -> str:
        """The address of the user. Behind a proxy only the last address of the list was written by the proxy; a user can invent the others."""
        listed = request.headers.getlist("x-forwarded-for") if self.behind_proxy else []
        if listed:
            return listed[-1].split(",")[-1].strip()
        return request.client.host if request.client else "unknown"

    async def __call__(self, request: Request) -> None:
        if not self.per_minute:
            return
        now = self.clock()
        if len(self._seen) > 5000:                                       # forget users who have gone
            for k in [k for k, t in self._seen.items() if now - t[-1] > 60]:
                del self._seen[k]
        times = self._seen[self.user(request)]
        while times and now - times[0] >= 60:
            times.popleft()
        if len(times) >= self.per_minute:
            raise TooMany(int(60 - (now - times[0])) + 1)
        times.append(now)


class BodyLimit:
    """Refuses a body above the limit with 413, also when the sender does not announce its size."""

    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD"):
            return await self.app(scope, receive, send)
        body, more = b"", True
        while more:
            m = await receive()
            if m["type"] == "http.disconnect":
                return None
            body, more = body + m.get("body", b""), m.get("more_body", False)
            if len(body) > self.max_bytes:
                text = json.dumps({"errors": [{"field": None, "message": "This is too large to read."}]}).encode()
                await send({"type": "http.response.start", "status": 413, "headers": [(b"content-type", b"application/json"), (b"connection", b"close")]})
                return await send({"type": "http.response.body", "body": text})
        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await self.app(scope, replay, send)

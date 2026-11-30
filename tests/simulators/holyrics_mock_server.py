# tests/simulators/holyrics_mock_server.py
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any, Self
from urllib.parse import parse_qs, urlsplit

SUPPORTED_ACTIONS = frozenset(
    {
        "ShowVerse",
        "ActionNext",
        "ActionPrevious",
        "CloseCurrentPresentation",
        "GetCurrentPresentation",
    }
)


@dataclass(frozen=True, slots=True)
class RecordedHolyricsCall:
    action: str
    token: str | None
    payload: dict[str, Any]
    status_code: int
    received_at: float


@dataclass(slots=True)
class _InjectedFailure:
    http_status: int = 200
    holyrics_error: str | None = None


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class HolyricsMockServer:
    """Simulador HTTP local da API Server do Holyrics restrito a loopback (127.0.0.1)."""

    def __init__(
        self,
        expected_token: str = "test-holyrics-token",
        host: str = "127.0.0.1",
        port: int = 0,
        auth_error_as_http_401: bool = False,
        max_verses_per_request: int = 100,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError(
                "HolyricsMockServer e restrito ao ambiente local de teste (127.0.0.1)."
            )

        self._expected_token = expected_token
        self._host = host
        self._requested_port = port
        self._auth_error_as_http_401 = auth_error_as_http_401
        self._max_verses = max_verses_per_request

        self._lock = threading.Lock()
        self._calls: list[RecordedHolyricsCall] = []
        self._displayed_ids: list[str] = []
        self._current_slide_idx: int = 0
        self._is_displaying: bool = False
        self._response_delay_s: float = 0.0
        self._next_failure: _InjectedFailure | None = None

        self._httpd: _QuietThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("HolyricsMockServer ainda nao foi iniciado.")
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self.port}"

    @property
    def is_displaying(self) -> bool:
        with self._lock:
            return self._is_displaying

    @property
    def displayed_verse_ids(self) -> list[str]:
        with self._lock:
            return list(self._displayed_ids)

    @property
    def current_slide_index(self) -> int:
        with self._lock:
            return self._current_slide_idx

    def set_expected_token(self, token: str, *, as_http_401: bool = False) -> None:
        with self._lock:
            self._expected_token = token
            self._auth_error_as_http_401 = as_http_401

    def set_response_delay(self, delay_seconds: float) -> None:
        with self._lock:
            self._response_delay_s = max(0.0, delay_seconds)

    def inject_next_failure(
        self,
        *,
        http_status: int = 500,
        holyrics_error: str | None = None,
    ) -> None:
        with self._lock:
            self._next_failure = _InjectedFailure(
                http_status=http_status,
                holyrics_error=holyrics_error,
            )

    def get_calls(self, action: str | None = None) -> list[RecordedHolyricsCall]:
        with self._lock:
            if action is None:
                return list(self._calls)
            return [c for c in self._calls if c.action == action]

    def clear_calls(self) -> None:
        with self._lock:
            self._calls.clear()

    def start(self) -> None:
        if self._httpd is not None:
            return

        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                owner._handle_post(self)

            def log_message(self, format: str, *args: Any) -> None:
                del format, args

        self._httpd = _QuietThreadingHTTPServer((self._host, self._requested_port), _Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.02},
            name="holyrics-mock-httpd",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None

        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.stop()

    async def __aenter__(self) -> Self:
        self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.stop()

    def _handle_post(self, handler: BaseHTTPRequestHandler) -> None:
        parsed_url = urlsplit(handler.path)
        query = parse_qs(parsed_url.query)
        token_list = query.get("token")
        token = token_list[0] if token_list else None

        content_len = int(handler.headers.get("Content-Length", "0"))
        raw_body = handler.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            payload_any = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            payload: dict[str, Any] = payload_any if isinstance(payload_any, dict) else {}
        except json.JSONDecodeError:
            self._write_json(handler, 400, {"status": "error", "error": "invalid json"})
            return

        if not parsed_url.path.startswith("/api/"):
            self._write_json(handler, 404, {"status": "error", "error": "not found"})
            return

        action = parsed_url.path.removeprefix("/api/").strip("/")
        if action not in SUPPORTED_ACTIONS:
            self._record(action, token, payload, 404)
            self._write_json(handler, 404, {"status": "error", "error": f"unknown action {action}"})
            return

        with self._lock:
            delay_s = self._response_delay_s
            injected = self._next_failure
            self._next_failure = None
            expected_token = self._expected_token
            auth_as_401 = self._auth_error_as_http_401

        if delay_s > 0:
            time.sleep(delay_s)

        if injected is not None:
            err_body: dict[str, Any] = {
                "status": "error",
                "error": injected.holyrics_error or "simulated failure",
            }
            self._record(action, token, payload, injected.http_status)
            self._write_json(handler, injected.http_status, err_body)
            return

        if token != expected_token:
            status_code = 401 if auth_as_401 else 200
            self._record(action, token, payload, status_code)
            self._write_json(
                handler,
                status_code,
                {"status": "error", "error": "invalid token permission denied"},
            )
            return

        status_code, resp_body = self._apply_action(action, payload)
        self._record(action, token, payload, status_code)
        self._write_json(handler, status_code, resp_body)

    def _apply_action(self, action: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if action == "ShowVerse":
                ids = payload.get("ids")
                if not isinstance(ids, list) or not ids:
                    return 400, {"status": "error", "error": "ids list required"}
                if len(ids) > self._max_verses:
                    return 400, {"status": "error", "error": "max 100 verses exceeded"}
                for vid in ids:
                    if not isinstance(vid, str) or len(vid) != 8 or not vid.isdigit():
                        return 400, {"status": "error", "error": f"invalid BBCCCVVV id: {vid}"}

                self._displayed_ids = list(ids)
                self._current_slide_idx = 0
                self._is_displaying = True
                return 200, {"status": "ok", "data": {"count": len(ids)}}

            if action == "ActionNext":
                if self._is_displaying and self._current_slide_idx < len(self._displayed_ids) - 1:
                    self._current_slide_idx += 1
                return 200, {"status": "ok", "data": {"slide_index": self._current_slide_idx}}

            if action == "ActionPrevious":
                if self._is_displaying and self._current_slide_idx > 0:
                    self._current_slide_idx -= 1
                return 200, {"status": "ok", "data": {"slide_index": self._current_slide_idx}}

            if action == "CloseCurrentPresentation":
                self._displayed_ids = []
                self._current_slide_idx = 0
                self._is_displaying = False
                return 200, {"status": "ok"}

            # GetCurrentPresentation
            return 200, {
                "status": "ok",
                "data": {
                    "is_displaying": self._is_displaying,
                    "ids": list(self._displayed_ids),
                    "slide_index": self._current_slide_idx,
                },
            }

    def _record(
        self,
        action: str,
        token: str | None,
        payload: dict[str, Any],
        status_code: int,
    ) -> None:
        with self._lock:
            self._calls.append(
                RecordedHolyricsCall(
                    action=action,
                    token=token,
                    payload=payload,
                    status_code=status_code,
                    received_at=time.time(),
                )
            )

    @staticmethod
    def _write_json(
        handler: BaseHTTPRequestHandler,
        status_code: int,
        body: dict[str, Any],
    ) -> None:
        encoded = json.dumps(body).encode("utf-8")
        handler.send_response(status_code)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(encoded)))
        handler.end_headers()
        handler.wfile.write(encoded)

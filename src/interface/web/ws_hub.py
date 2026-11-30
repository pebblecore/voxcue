from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import WebSocket
from pydantic import BaseModel

from src.interface.web.schemas import SessionSnapshotDTO, WsEventDTO, WsEventType

logger = logging.getLogger(__name__)


class WebSocketHub:
    """Gerencia conexoes WebSocket locais com envio concorrente e remocao de clientes lentos."""

    def __init__(self, send_timeout_seconds: float = 1.5) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._send_timeout = send_timeout_seconds

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def connect(self, websocket: WebSocket, snapshot: SessionSnapshotDTO) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients.add(websocket)

        envelope = WsEventDTO(
            type="session_snapshot",
            timestamp=time.time(),
            payload=snapshot.model_dump(mode="json"),
        )
        try:
            await asyncio.wait_for(
                websocket.send_text(envelope.model_dump_json()),
                timeout=self._send_timeout,
            )
        except Exception:
            logger.warning("Falha ao enviar snapshot inicial ao cliente WebSocket.")
            await self.disconnect(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)

    async def broadcast(
        self,
        event_type: WsEventType,
        payload: BaseModel | dict[str, Any],
    ) -> None:
        async with self._lock:
            if not self._clients:
                return
            targets = list(self._clients)

        body = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
        envelope = WsEventDTO(
            type=event_type,
            timestamp=time.time(),
            payload=body,
        )
        serialized = envelope.model_dump_json()

        results = await asyncio.gather(
            *(self._send_safe(ws, serialized) for ws in targets),
            return_exceptions=True,
        )

        dead: list[WebSocket] = [
            ws for ws, ok in zip(targets, results, strict=True) if ok is not True
        ]
        if dead:
            async with self._lock:
                for ws in dead:
                    self._clients.discard(ws)

    async def _send_safe(self, websocket: WebSocket, message: str) -> bool:
        try:
            await asyncio.wait_for(
                websocket.send_text(message),
                timeout=self._send_timeout,
            )
            return True
        except Exception:
            return False
